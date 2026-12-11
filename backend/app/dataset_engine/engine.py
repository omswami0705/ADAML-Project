"""Coordinate ADAML dataset search, confirmations, acquisition, profiling and trace persistence."""
import asyncio
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from time import monotonic
from uuid import UUID, uuid4
from zipfile import BadZipFile

import httpx
import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs, make_classification, make_regression

from ..agents.base import AgentName
from ..ml_engine.config import EngineError, Limits, Request
from ..ml_engine.data import CLASSIFICATION, load_csv, profile, validate
from ..ml_engine.engine import write_json
from ..ml_engine.jobs import run_directory
from ..schemas.project import ProblemType
from ..tracing.writer import TraceEvent, TraceWriter
from .discovery import assess, equivalence, features, queries, relevance_matches
from .providers import Kaggle, OpenML, ProviderError, SearchBudget, search_requests
from .schemas import Candidate, Metadata, Requirements
from .storage import Cache, DatasetError, copy_bounded, file_hash, managed, materialize, save_reports


class DatasetEngine:
    def __init__(self, workspace, client, limits=None, ttl=3600, providers=None, search_budget=None):
        self.workspace = workspace.resolve()
        self.root = self.workspace / "datasets"
        if self.root.resolve() != self.root:
            raise DatasetError("Dataset storage directory must remain in the workspace.")
        self.root.mkdir(parents=True, exist_ok=True)
        self.limits = limits or Limits()
        self.byte_limit = self.limits.max_file_mb * 1024**2
        self.cache = Cache(self.root / ".dataset-cache.sqlite3", ttl)
        self.search_budget = search_budget or SearchBudget()
        self.providers = providers if providers is not None else {
            "openml": OpenML(client, self.search_budget), "kaggle": Kaggle(client, self.search_budget),
        }
        if isinstance(self.providers.get("openml"), OpenML):
            self.providers["openml"].cache = self.cache
        self.tasks = {}
        self.network_slots = asyncio.Semaphore(3)
        self.download_lock = asyncio.Lock()
        self.local_lock = RLock()

    async def close(self):
        pending = list(self.tasks.values())
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    def trace(self, run_id, event, message, *, dataset_id=None, details=None, started=None, error=None):
        run_directory(self.workspace, run_id)
        writer = TraceWriter(self.workspace, run_id)
        writer.record(TraceEvent(
            agent=AgentName.DATASET, operation=f"dataset.{event}", tool="dataset_engine",
            input_source="dataset_api", output_destination=f"runs/{run_id}/dataset",
            duration_ms=(monotonic() - started) * 1000 if started is not None else 0,
            tool_result={"message": message, "dataset_id": str(dataset_id) if dataset_id else None, **(details or {})},
            error=error,
        ))

    def snapshot(self, run_id, name, data):
        run_directory(self.workspace, run_id)
        writer = TraceWriter(self.workspace, run_id)
        directory = writer.directory / "dataset"
        if directory.resolve() != directory:
            raise DatasetError("Dataset trace folder is invalid.")
        directory.mkdir(exist_ok=True)
        write_json(directory / f"{name}.json", data)

    def launch(self, run_id, operation):
        self.cache.put("job", run_id, {"run_id": str(run_id), "status": "running"})

        async def execute():
            try:
                async with self.network_slots:
                    result = await asyncio.wait_for(operation(), timeout=180)
                self.cache.put("job", run_id, {"run_id": str(run_id), "status": "complete", "result": result})
            except (DatasetError, ProviderError, EngineError) as error:
                self.trace(run_id, "error", str(error), error=type(error).__name__)
                self.cache.put("job", run_id, {"run_id": str(run_id), "status": "failed",
                    "error": str(error), "status_code": getattr(error, "status", 422), **getattr(error, "details", {})})
            except asyncio.CancelledError:
                self.cache.put("job", run_id, {"run_id": str(run_id), "status": "cancelled"})
                raise
            except Exception as error:
                self.trace(run_id, "error", "Dataset operation failed.", error=type(error).__name__)
                self.cache.put("job", run_id, {"run_id": str(run_id), "status": "failed",
                    "error": "Dataset operation failed or exceeded its deadline."})
        task = asyncio.create_task(execute())
        self.tasks[run_id] = task
        task.add_done_callback(lambda _task: self.tasks.pop(run_id, None))
        return {"run_id": str(run_id), "status": "running"}

    def job(self, run_id):
        body = self.cache.get("job", run_id)
        if body and body["status"] == "running" and run_id not in self.tasks:
            return {**body, "status": "failed", "error": "The backend restarted before the dataset operation finished."}
        return body

    async def provider_status(self):
        async def check(name, provider):
            try:
                return {"provider": name, "status": await provider.health()}
            except (ProviderError, httpx.HTTPError, ValueError) as error:
                return {"provider": name, "status": "unavailable", "message": str(error) if isinstance(error, ProviderError) else "Provider could not be reached."}
        return await asyncio.gather(*(check(name, provider) for name, provider in self.providers.items()))

    async def search(self, run_id, request, semantic_rank=None):
        started = monotonic()
        requirements = Requirements.model_validate(request.model_dump(exclude={"limit", "refresh", "query_hints"}))
        direct = queries(requirements)
        hints = [hint.strip().casefold() for hint in request.query_hints if 1 <= len(hint.split()) <= 6]
        generated = list(dict.fromkeys([*direct[:2], *hints, *direct[2:]]))[:self.search_budget.queries]
        source = requirements.model_dump(mode="json")
        self.trace(run_id, "search.started", "Searching dataset providers.", started=started)
        self.snapshot(run_id, "input", source)
        self.snapshot(run_id, "search_queries", generated)
        key = hashlib.sha256(json.dumps({"requirements": source, "queries": generated, "relevance": 3}, sort_keys=True).encode()).hexdigest()
        cached = self.cache.get("search", key, fresh=True) if not request.refresh else None

        async def search_one(name, provider):
            tick = monotonic()
            self.trace(run_id, "provider.started", f"Searching {name}.", details={"provider": name})
            attempts = []
            scope = search_requests.set(attempts)
            try:
                records = await asyncio.wait_for(provider.search(generated, self.search_budget.candidates),
                                                 timeout=self.search_budget.total_seconds * .7)
            except TimeoutError:
                return {"provider": name, "status": "failed", "code": "budget_exhausted", "requests": attempts,
                        "message": "Provider search exhausted its time budget."}, []
            except (ProviderError, httpx.HTTPError, ValueError, TypeError, KeyError) as error:
                message = str(error) if isinstance(error, ProviderError) else "Provider returned an invalid response."
                self.trace(run_id, "provider.failed", message, details={"provider": name}, started=tick, error=type(error).__name__)
                return {"provider": name, "status": "failed", "message": message, "requests": attempts,
                        "code": getattr(error, "code", "invalid_response")}, []
            finally:
                search_requests.reset(scope)
            self.trace(run_id, "provider.completed", f"{name} search returned {len(records)} candidates.",
                       details={"provider": name, "count": len(records)}, started=tick)
            latest = {}
            for attempt in attempts:
                latest[(attempt["endpoint"], attempt["query"], json.dumps(attempt["parameters"], sort_keys=True))] = attempt
            partial = [attempt["error"] for attempt in latest.values() if attempt["error"]]
            return {"provider": name, "status": "partial" if partial else "complete" if records else "no_matches", "count": len(records),
                    "warnings": partial, "seconds": round(monotonic() - tick, 3), "requests": attempts,
                    "returned": [{"id": item.dataset_id, "name": item.name} for item in records]}, records

        if cached is None:
            groups = await asyncio.gather(*(search_one(name, provider) for name, provider in self.providers.items()))
            statuses = [status for status, _ in groups]
            records = [record for _, group in groups for record in group]
            shortlisted = [record for record in records if assess(record, requirements, self.limits).status != "incompatible"]
            shortlisted.sort(key=lambda item: (relevance_matches(item, requirements),
                                              any(token in item.name.casefold() for token in generated)), reverse=True)

            async def enrich(item):
                try:
                    return await self.providers[item.provider].metadata(item)
                except (ProviderError, httpx.HTTPError, KeyError, TypeError, ValueError):
                    return item

            selected = shortlisted[:self.search_budget.metadata]
            remaining = max(.01, self.search_budget.total_seconds - (monotonic() - started))
            async def enrich_bounded(item):
                async with self.network_slots:
                    return await enrich(item)
            jobs = {asyncio.create_task(enrich_bounded(item)): item for item in selected}
            replacements = {}
            if jobs:
                try:
                    done, _ = await asyncio.wait(jobs, timeout=remaining)
                    replacements = {(jobs[job].provider, jobs[job].dataset_id): job.result() for job in done}
                finally:
                    for job in jobs:
                        if not job.done():
                            job.cancel()
                    await asyncio.gather(*jobs, return_exceptions=True)
            details = [replacements.get((item.provider, item.dataset_id), item) for item in records]
            if all(status["status"] in {"complete", "no_matches"} for status in statuses) and details:
                self.cache.put("search", key, {"providers": statuses, "records": [item.model_dump(mode="json") for item in details]})
        else:
            statuses = cached["providers"]
            details = [Metadata.model_validate(item) for item in cached["records"]]

        candidates = []
        rejected = []
        duplicates = 0
        for item in details:
            decision = assess(item, requirements, self.limits)
            if not relevance_matches(item, requirements):
                rejected.append({"id": item.dataset_id, "provider": item.provider, "status": "incompatible",
                                 "reasons": ["Catalog metadata does not establish relevance to the requested topic."]})
                continue
            if decision.status == "incompatible":
                rejected.append({"id": item.dataset_id, "provider": item.provider, **decision.model_dump()})
                continue
            existing = next((candidate for candidate in candidates if equivalence(candidate.metadata, item)), None)
            if existing:
                duplicates += 1
                if existing.metadata.provider != item.provider or existing.metadata.dataset_id != item.dataset_id:
                    existing.equivalents.append(item)
                continue
            candidate = Candidate(id=uuid4(), metadata=item, compatibility=decision, features=features(item, requirements, self.limits))
            candidates.append(candidate)

        semantic_scores = {}
        remaining = self.search_budget.total_seconds - (monotonic() - started)
        if semantic_rank and candidates and remaining > 0:
            try:
                semantic_scores = await asyncio.wait_for(
                    asyncio.to_thread(semantic_rank, requirements, [row.metadata for row in candidates[:16]]),
                    timeout=min(remaining, 5),
                )
            except (TimeoutError, ValueError, OSError):
                pass
        candidates.sort(key=lambda candidate: (
            semantic_scores.get((candidate.metadata.provider, candidate.metadata.dataset_id), -2),
            candidate.compatibility.status == "compatible", len(candidate.compatibility.matches),
            candidate.metadata.download_available is True, -len(candidate.compatibility.missing)
        ), reverse=True)
        candidates = candidates[:request.limit]
        compatible_ids = {(item.provider, item.dataset_id) for item in details
                          if relevance_matches(item, requirements) and assess(item, requirements, self.limits).status != "incompatible"}
        statuses = [{**status, "requests": [
            {**attempt, "compatible_count": sum((status["provider"], identifier) in compatible_ids
                                               for identifier in set(attempt.get("result_ids", [])))}
            if "result_ids" in attempt else attempt for attempt in status.get("requests", [])]} for status in statuses]
        for candidate in candidates:
            self.trace(run_id, "candidate.discovered", "Dataset candidate shortlisted.", dataset_id=candidate.id,
                       details={"provider": candidate.metadata.provider, "compatibility": candidate.compatibility.status})
        outcome = ("recommendations_available" if candidates else
                   "providers_failed" if all(status["status"] == "failed" for status in statuses) else
                   "all_incompatible" if rejected and all(row.get("status") == "incompatible" for row in rejected)
                   and not any("Catalog metadata" in reason for row in rejected for reason in row["reasons"]) else
                   "no_relevant_results")
        result = {"outcome": outcome, "method": "preliminary_rule_based", "cached": cached is not None, "queries": generated, "providers": statuses,
                  "candidates": [item.model_dump(mode="json") for item in candidates],
                  "retrieval": {"retrieved": len(details), "duplicates": duplicates, "rejected": rejected,
                                "shortlisted": len(candidates), "seconds": round(monotonic() - started, 3),
                                "semantic_relevance": [{"provider": provider, "id": dataset_id, "cosine": score}
                                                       for (provider, dataset_id), score in semantic_scores.items()]}}
        self.snapshot(run_id, "provider_results", statuses)
        self.snapshot(run_id, "tool_calls", [{"tool": status["provider"], "operation": "search", **status} for status in statuses])
        self.snapshot(run_id, "filtering_report", rejected)
        self.snapshot(run_id, "candidate_features", [item.features.model_dump() for item in candidates])
        self.snapshot(run_id, "candidates", result["candidates"])
        self.cache.put("discovery", run_id, {**result, "requirements": source})
        self.trace(run_id, "metadata.completed", "Candidate metadata and available features recorded.", started=started)
        self.trace(run_id, "filtering.completed", "Preliminary filtering finished.", details={"retained": len(candidates), "rejected": len(rejected)}, started=started)
        if candidates:
            self.trace(run_id, "selection.required", "Select a candidate before any download.")
        return result

    def candidate(self, search_id, identifier):
        search = self.cache.get("discovery", search_id)
        if search:
            for record in search["candidates"]:
                if record["id"] == str(identifier):
                    return Candidate.model_validate(record), Requirements.model_validate(search["requirements"])
        raise DatasetError("Candidate was not found in this search.", 404)

    def select(self, search_id, identifier, reviewed):
        candidate, _ = self.candidate(search_id, identifier)
        if not reviewed:
            raise DatasetError("Confirm that you reviewed licensing and access terms before downloading.", 409)
        self.cache.put("selection", f"{search_id}:{identifier}", {"selected": True})
        self.snapshot(search_id, "selected_dataset", candidate.model_dump(mode="json"))
        self.trace(search_id, "selection.confirmed", "Candidate selected by the user.", dataset_id=identifier)

    def record(self, identifier):
        body = self.cache.get("local", identifier)
        directory = managed(self.root, identifier)
        file = directory / "dataset.csv"
        if not body or not file.is_file() or file.resolve() != file:
            raise DatasetError("Managed dataset was not found.", 404)
        return body

    def acquire(self, source, original_name, requirements, run_id, *, provider=None, generation=None):
        if Path(original_name).suffix.lower() != ".csv":
            raise DatasetError("Upload a .csv file.")
        identifier = uuid4()
        directory = managed(self.root, identifier)
        directory.mkdir(exist_ok=False)
        try:
            with _copy_context(source) as stream:
                digest = copy_bounded(stream, directory / "dataset.csv", self.byte_limit)
            self.snapshot(run_id, "input", {"source": provider.provider if provider else "synthetic" if generation else "upload",
                                            "requirements": requirements.model_dump(mode="json")})
            with self.local_lock:
                body = self.analyze(directory, identifier, requirements, run_id, digest, original_name, provider, generation)
            return body
        except Exception:
            for entry in directory.iterdir():
                entry.unlink()
            directory.rmdir()
            raise

    def analyze(self, directory, identifier, requirements, run_id, digest, original_name, provider, generation, approved=False):
        started = monotonic()
        self.trace(run_id, "validation.started", "Validating the local CSV.", dataset_id=identifier)
        path = directory / "dataset.csv"
        frame, info = load_csv(path, self.limits)
        target = requirements.target or (provider.target_column if provider and requirements.problem_type != ProblemType.CLUSTERING else None)
        request = Request(dataset=path, problem_type=requirements.problem_type, target=target, limits=self.limits)
        report = validate(frame, request)
        stats = profile(frame, info, request)
        numeric = frame.drop(columns=[target] if target in frame else []).select_dtypes(include="number").shape[1]
        measured = {
            "row_count": len(frame), "column_count": frame.shape[1], "file_size_bytes": info["file_bytes"],
            "target_column": target, "feature_names": [name for name in frame.columns if name != target],
            "numerical_feature_count": numeric, "categorical_feature_count": frame.shape[1] - numeric - int(target in frame),
            "missing_value_percentage": 100 * int(frame.isna().sum().sum()) / frame.size,
            "duplicate_percentage": 100 * stats["duplicates"] / len(frame),
            "file_format": "csv", "download_available": True,
        }
        if report.detection.problem_type in CLASSIFICATION and target in frame:
            counts = frame[target].value_counts()
            measured.update(class_count=len(counts), class_distribution={str(key): int(value) for key, value in counts.head(100).items()})
        if report.valid:
            measured["supported_problem_types"] = [report.detection.problem_type]
        metadata = Metadata(
            **(provider.model_dump(exclude=set(measured) | {"metadata_provenance", "dataset_id"}) if provider else
               {"provider": "synthetic" if generation else "local", "name": Path(original_name).name}),
            dataset_id=str(identifier), **measured,
            metadata_provenance={**(provider.metadata_provenance if provider else {}), **dict.fromkeys(measured, "local_profile")},
        )
        duplicate = self.cache.get("hash", digest)
        if duplicate and duplicate["id"] != str(identifier):
            try:
                self.record(UUID(duplicate["id"]))
            except DatasetError:
                duplicate = None
        body = {"id": str(identifier), "run_id": str(run_id), "metadata": metadata.model_dump(mode="json"),
                "relative_path": f"datasets/{identifier}/dataset.csv", "sha256": digest,
                "duplicate_of": duplicate["id"] if duplicate and duplicate["id"] != str(identifier) else None,
                "ready": report.valid and approved, "confirmation_required": not approved,
                "clarification_required": not report.valid,
                "validation": report.model_dump(mode="json"), "possible_targets": list(frame.columns[:100]),
                "features": features(metadata, requirements, self.limits).model_dump(),
                "compatibility": assess(metadata, requirements, self.limits).model_dump()}
        provenance = {"provider_metadata": provider.model_dump(mode="json") if provider else None, "generation": generation}
        save_reports(directory, body["metadata"], body["validation"], stats, provenance)
        self.cache.put("local", identifier, body)
        if not duplicate:
            self.cache.put("hash", digest, {"id": str(identifier)})
        self.snapshot(run_id, "validation_report", body["validation"])
        self.snapshot(run_id, "tool_calls", [{"tool": "pandas", "operation": "load and profile CSV", "status": "complete"},
                                             {"tool": "ml_engine.validate", "operation": "check compatibility", "valid": report.valid}])
        self.snapshot(run_id, "output", {"dataset_id": str(identifier), "ready": body["ready"], "relative_path": body["relative_path"]})
        self.trace(run_id, "validation.completed", "CSV profiling and validation complete.", dataset_id=identifier,
                   details={"valid": report.valid, "rows": len(frame), "columns": len(frame.columns)}, started=started)
        self.trace(run_id, "ready" if body["ready"] else "selection.required",
                   "Dataset is ready for ML." if body["ready"] else "Confirm requirements and the dataset before ML use.",
                   dataset_id=identifier)
        return body

    def confirm(self, identifier, requirements, approved, run_id=None):
        with self.local_lock:
            body = self.record(identifier)
            directory = managed(self.root, identifier)
            provenance = self.read_report(identifier, "source")
            provider = Metadata.model_validate(provenance["provider_metadata"]) if provenance["provider_metadata"] else None
            return self.analyze(directory, identifier, requirements, run_id or uuid4(), file_hash(directory / "dataset.csv"),
                                body["metadata"]["name"], provider, provenance["generation"], approved)

    def read_report(self, identifier, name):
        self.record(identifier)
        path = managed(self.root, identifier) / f"{name}.json"
        if path.resolve() != path or not path.is_file():
            raise DatasetError("Dataset report is unavailable.", 404)
        return json.loads(path.read_text(encoding="utf-8"))

    async def download(self, run_id, identifier, request):
        candidate, requirements = self.candidate(request.search_id, identifier)
        if not self.cache.get("selection", f"{request.search_id}:{identifier}"):
            raise DatasetError("Select this dataset and review its terms first.", 409)
        key = f"{candidate.metadata.provider}:{candidate.metadata.dataset_id}:{request.member or ''}"
        async with self.download_lock:
            cached = self.cache.get("download", key)
            if cached:
                try:
                    body = self.record(UUID(cached["id"]))
                except DatasetError:
                    self.cache.delete("download", key)
                else:
                    self.trace(run_id, "download.completed", "Reused an acquired dataset.", dataset_id=identifier)
                    body = await complete_thread(self.confirm, UUID(body["id"]), requirements, False, run_id)
                    return {**body, "cached": True}
            with TemporaryDirectory(dir=self.root) as folder:
                payload, csv = Path(folder) / "download", Path(folder) / "data.csv"
                self.trace(run_id, "download.started", "Downloading selected dataset.", dataset_id=identifier)
                await self.providers[candidate.metadata.provider].download(
                    candidate.metadata, payload, self.byte_limit,
                    lambda received, total: self.trace(run_id, "download.progress", "Receiving data.",
                        dataset_id=identifier, details={"bytes_received": received, "total_bytes": total}),
                )
                try:
                    await complete_thread(materialize, payload, csv, candidate.metadata.file_format,
                                            request.member, self.byte_limit, self.limits.max_rows, self.limits.max_columns)
                except (ValueError, OSError, NotImplementedError, BadZipFile) as error:
                    if isinstance(error, DatasetError):
                        raise
                    raise DatasetError("Provider file could not be converted to a supported CSV.") from None
                self.trace(run_id, "download.completed", "Selected CSV acquired.", dataset_id=identifier,
                           details={"source_sha256": await complete_thread(file_hash, payload)})
                body = await complete_thread(self.acquire, csv, "dataset.csv", requirements, run_id, provider=candidate.metadata)
                self.cache.put("download", key, {"id": body["id"]})
                return {**body, "cached": False}

    def synthetic(self, options, run_id):
        if not options.approved:
            raise DatasetError("Approve synthetic generation explicitly.", 409)
        task = options.problem_type
        if options.minority_weight is not None and task != ProblemType.BINARY:
            raise DatasetError("Minority weight is supported for binary classification.")
        params = {"n_samples": options.samples, "n_features": options.features, "random_state": options.random_seed}
        if task in CLASSIFICATION:
            weights = [options.minority_weight, 1 - options.minority_weight] if options.minority_weight else None
            values, target = make_classification(**params, n_classes=2 if task == ProblemType.BINARY else 3,
                n_informative=min(4, options.features), n_redundant=0, n_clusters_per_class=1,
                weights=weights, flip_y=min(options.noise, 1))
        elif task == ProblemType.REGRESSION:
            values, target = make_regression(**params, noise=options.noise)
        else:
            values, _ = make_blobs(**params, centers=3, cluster_std=max(options.noise, 0.01))
            target = None
        rng = np.random.default_rng(options.random_seed)
        values[rng.random(values.shape) < options.missing_ratio] = np.nan
        frame = pd.DataFrame(values, columns=[f"feature_{index}" for index in range(options.features)])
        if target is not None:
            frame["target"] = target
        with TemporaryDirectory(dir=self.root) as folder:
            path = Path(folder) / "synthetic.csv"
            frame.to_csv(path, index=False)
            return self.acquire(path, "synthetic.csv", Requirements(problem_type=task, target="target" if target is not None else None),
                                run_id, generation=options.model_dump(mode="json"))

    def delete(self, identifier):
        with self.local_lock:
            self.record(identifier)
            directory = managed(self.root, identifier)
            allowed = {"dataset.csv", "metadata.json", "validation_report.json", "profile.json", "source.json"}
            entries = list(directory.iterdir())
            if any(entry.name not in allowed or not entry.is_file() or entry.is_symlink() for entry in entries):
                raise DatasetError("Unexpected files are present; managed deletion was refused.", 409)
            for entry in entries:
                entry.unlink()
            directory.rmdir()
            self.cache.delete("local", identifier)


def _copy_context(source):
    return source.open("rb") if isinstance(source, Path) else nullcontext(source)


async def complete_thread(operation, *args, **kwargs):
    """Keep temporary files alive until the thread has stopped using them."""
    task = asyncio.create_task(asyncio.to_thread(operation, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise
