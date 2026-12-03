"""Rank compatible real candidates with the local model or labeled rule fallback and preserve evidence."""
import asyncio
import json
from time import monotonic
from uuid import uuid4

import httpx
from pydantic import BaseModel, Field

from ..agents.base import AgentName
from ..dataset_engine.discovery import assess, queries, words
from ..dataset_engine.engine import DatasetEngine
from ..dataset_engine.providers import OpenML, ProviderError
from ..dataset_engine.schemas import Metadata, Requirements, SearchRequest
from ..ml_engine.config import Limits
from ..ml_engine.engine import write_json
from ..ml_engine.jobs import run_directory
from ..tracing.writer import TraceEvent, TraceWriter
from .collection import record as catalog_record
from .embeddings import Embeddings, embedding_text
from .features import baseline, calculate
from .model_data import DataError
from .model_explain import compare, explain, sensitivity
from .model_registry import directory, load_model
from .schemas import Problem, utc
from .workflow import read_jsonl


class RankingRequest(Requirements):
    model_id: str | None = Field(None, max_length=36)
    allow_experimental: bool = False
    limit: int = Field(6, ge=1, le=6)
    cached_only: bool = False


def catalog_candidates(root, req):
    path = root / "raw/dataset_metadata.jsonl"
    if not path.is_file() or path.resolve() != path:
        return []
    from .schemas import CatalogRecord
    catalog = [CatalogRecord.model_validate(item) for item in read_jsonl(path)]
    focused = words(req.target) | words(req.domain)
    keywords = focused or words(req.problem_statement)

    def matches(row):
        item = row.metadata
        searchable = f"{item.name} {item.description or ''} {item.target_column or ''}"
        return len(keywords & words(searchable))

    matching = [row for row in catalog if not keywords or matches(row)]
    return sorted(matching, key=lambda row: (
        -matches(row),
        -int(req.problem_type in row.metadata.supported_problem_types),
        not bool(row.metadata.description), row.metadata.dataset_id))[:20]


async def rank(root, request):
    run_id = uuid4()
    run_directory(root.parent, run_id)
    output = directory(directory(root, "prediction_runs", True), str(run_id), True)
    trace = TraceWriter(root.parent, run_id)
    history = []
    started = monotonic()
    req = Requirements.model_validate(request.model_dump(exclude={"model_id", "allow_experimental", "limit", "cached_only"}))

    def event(name, **details):
        entry = TraceEvent(agent=AgentName.DATASET, operation=f"dspm.{name}", tool="dspm.model_ranking",
            input_source="structured_requirements", output_destination=f"dspm/prediction_runs/{run_id}",
            duration_ms=(monotonic() - started) * 1000, tool_result={"message": name.replace(".", " ").capitalize(), **details})
        trace.record(entry)
        history.append(entry.model_dump(mode="json"))
        with (output / "execution.log").open("a", encoding="utf-8") as stream:
            stream.write(entry.model_dump_json() + "\n")
        write_json(output / "tool_calls.json", history)

    write_json(output / "user_requirements.json", req.model_dump(mode="json"))
    event("prediction.started")
    generated = queries(req)
    providers, candidates, rejected = [], [], []
    if not request.cached_only:
        async with httpx.AsyncClient(timeout=12, follow_redirects=False) as client:
            engine = DatasetEngine(root.parent, client)
            try:
                found = await asyncio.wait_for(engine.search(run_id, SearchRequest(**req.model_dump(), limit=10)), timeout=65)
                providers = found["providers"]
                rejected = json.loads((root.parent / "runs" / str(run_id) / "dataset/filtering_report.json").read_text(encoding="utf-8"))
                source = "provider_search_cache" if found["cached"] else "live_provider_search"
                candidates = [(catalog_record(Metadata.model_validate(item["metadata"]), utc()), source)
                              for item in found["candidates"]]
                target_query = req.target.strip().casefold() if req.target else ""
                if len(candidates) < request.limit and target_query and target_query not in generated:
                    generated.append(target_query)
                    provider = OpenML(client)
                    try:
                        extra = await asyncio.wait_for(provider.search([target_query], 8), timeout=30)
                        statuses = await asyncio.gather(*(provider.metadata(item) for item in extra[:6]), return_exceptions=True)
                        known = {(item.metadata.provider, item.metadata.dataset_id) for item, _ in candidates}
                        for item, detailed in zip(extra[:6], statuses):
                            if (item.provider, item.dataset_id) not in known:
                                candidates.append((catalog_record(detailed if isinstance(detailed, Metadata) else item, utc()), "live_target_search"))
                        providers.append({"provider": "openml", "status": "complete", "query": target_query, "count": len(extra)})
                    except (ProviderError, TimeoutError):
                        providers.append({"provider": "openml", "status": "unavailable", "query": target_query})
            except (TimeoutError, httpx.HTTPError):
                providers = [{"status": "unavailable", "message": "Live provider search exceeded its budget."}]
            finally:
                await engine.close()
    if not any(assess(item.metadata, req, Limits()).status != "incompatible" for item, _ in candidates):
        known = {(item.metadata.provider, item.metadata.dataset_id) for item, _ in candidates}
        for item in catalog_candidates(root, req):
            key = (item.metadata.provider, item.metadata.dataset_id)
            if key not in known:
                candidates.append((item, "phase4_catalog_cache"))
                known.add(key)
    write_json(output / "search_queries.json", generated)
    write_json(output / "candidate_datasets.json", [{"source": source, **item.model_dump(mode="json")} for item, source in candidates])

    def score():
        pipeline, model = None, None
        fallback_reason = None
        try:
            pipeline, model = load_model(root, request.model_id, request.allow_experimental)
        except DataError as error:
            if request.model_id is not None:
                raise
            fallback_reason = str(error)
        eligible = []
        for item, source in candidates:
            decision = assess(item.metadata, req, Limits())
            if decision.status == "incompatible":
                rejected.append({"dataset_id": item.metadata.dataset_id, "provider": item.metadata.provider, **decision.model_dump()})
            else:
                eligible.append((item, source))
        problem = Problem(problem_id="PROB_000", problem_family_id="live_request", title="Dataset recommendation",
                          requirements=req, target_description=req.target, minimum_rows=12)
        vectors = Embeddings(root).encode([embedding_text(problem=problem),
                     *(embedding_text(metadata=item.metadata) for item, _ in eligible)])
        rows = []
        if model:
            event("explanation.started", candidates=len(eligible), model_id=model["model_id"])
        for item, source in eligible:
            values, calculations, decision = calculate(problem, item, vectors)
            dataset = item.metadata
            key = f"{dataset.provider}:{dataset.dataset_id}"
            rows.append({"dataset_id": key, "source": source, "metadata": dataset.model_dump(mode="json"),
                         "compatibility": decision, "features": values, "calculations": calculations,
                         "baseline": baseline(values),
                         "prediction": explain(pipeline, model, values, key, req.problem_type) if model else None})
        event("features.extracted", eligible=len(rows), rejected=len(rejected))
        if model:
            event("prediction.completed", candidates=len(rows), model_id=model["model_id"])
        rows.sort(key=lambda row: (-(row["prediction"]["displayed_suitability_score"] if row["prediction"]
                                    else row["baseline"]["score"] if row["baseline"]["score"] is not None else -1), row["dataset_id"]))
        top = rows[:request.limit]
        comparison = compare(top[0]["prediction"], top[1]["prediction"]) if model and len(top) >= 2 else None
        probes = sensitivity(pipeline, top[0]["features"], "feature_overlap", [0, .25, .5, .75, 1], req.problem_type) if model and top else None
        return rows, top, comparison, probes, model, fallback_reason

    rows, top, comparison, probes, model, fallback_reason = await asyncio.to_thread(score)
    for name, payload in {
        "compatibility_report": rejected, "feature_vectors": {row["dataset_id"]: row["features"] for row in rows},
        "feature_calculations": {row["dataset_id"]: row["calculations"] for row in rows},
        "prediction_explanations": [row["prediction"] for row in top if row["prediction"]],
        "raw_predictions": {row["dataset_id"]: row["prediction"]["raw_prediction"] for row in rows if row["prediction"]},
        "shap_contributions": {row["dataset_id"]: row["prediction"]["feature_contributions"] for row in top if row["prediction"]},
        "candidate_comparison": comparison, "sensitivity": probes,
    }.items():
        write_json(output / f"{name}.json", payload)
    result = {"run_id": str(run_id), "method": "dspm" if model else "rule_based_fallback",
              "model": model, "fallback_reason": fallback_reason, "queries": generated, "providers": providers, "rejected": rejected,
              "eligible_count": len(rows), "ranking": top, "comparison": comparison, "sensitivity": probes}
    write_json(output / "final_ranking.json", result)
    write_json(output / "output.json", {"method": result["method"], "ranked": len(top)})
    if model:
        event("explanation.completed", count=len(top))
    event("ranking.completed", ranked=len(top), method=result["method"])
    return result
