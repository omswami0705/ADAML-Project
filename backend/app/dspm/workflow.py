"""Coordinate reproducible DSPM stages, local artifacts, manifests and execution traces."""
import asyncio
import json
from collections import Counter
from pathlib import Path
from time import monotonic
from uuid import uuid4

import pandas as pd
import psutil

from ..agents.base import AgentName
from ..dataset_engine.discovery import FEATURES
from ..ml_engine.engine import write_json
from ..ml_engine.jobs import run_directory
from ..tracing.writer import TraceEvent, TraceWriter
from .annotations import import_reviews, prepare, read_annotations, summarize, write_csv
from .collection import collect, dataset_key, pair_records, problems
from .embeddings import Embeddings, components, embedding_text
from .features import baseline, calculate, schema
from .preparation import digest, quality, separated
from .schemas import CatalogRecord, MODEL, Pair, Problem, RUBRIC, VERSION, utc

STAGES = ("problems", "collect", "pairs", "embeddings", "features", "annotations", "build", "charts", "report")
MASTER_FIELDS = ("pair_id", "problem_id", "problem_family_id", "dataset_id", "problem_type", "domain",
                 *FEATURES, *("missing_" + name for name in FEATURES),
                 "suitability_score", "label_source", "annotation_confidence", "review_status", "split")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def jsonl(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def managed_root(workspace):
    root = workspace.resolve() / "dspm"
    if root.resolve() != root:
        raise ValueError("DSPM output must remain within the managed workspace.")
    return root


class Workflow:
    def __init__(self, workspace: Path, options):
        self.workspace = workspace.resolve()
        self.root = managed_root(self.workspace)
        self.options = options
        for name in ("raw", "processed", "annotations", "explanations", "traces", "reports", "visualizations", "visualization_json"):
            directory = self.root / name
            if directory.resolve() != directory:
                raise ValueError("DSPM output subdirectories must remain within managed storage.")
            directory.mkdir(parents=True, exist_ok=True)
        self.run_id = uuid4()
        run_directory(self.workspace, self.run_id)
        self.trace = TraceWriter(self.workspace, self.run_id)
        self.log_dir = self.root / "traces" / str(self.run_id)
        self.log_dir.mkdir()
        self.history = []
        self.latest = self.root / "preparation_status.json"
        previous = read_json(self.latest) if self.latest.exists() else {}
        self.previous_history = previous.get("history", [])
        write_json(self.log_dir / "input.json", options)
        self.vectors = None
        self.embedding_digest = None
        self.memory_bytes = psutil.virtual_memory().available

    def run(self, stages):
        write_json(self.latest, {"run_id": str(self.run_id), "status": "running", "history": []})
        for name in stages:
            started = monotonic()
            try:
                result = getattr(self, name)()
            except Exception as error:
                self.event(name, started, {"error": type(error).__name__}, "failed")
                write_json(self.latest, {"run_id": str(self.run_id), "status": "failed", "history": self.history})
                raise
            self.event(name, started, result, "complete")
            write_json(self.latest, {"run_id": str(self.run_id), "status": "running", "history": self.history})
            print(f"{name}: {result}", flush=True)
        final = {"run_id": str(self.run_id), "status": "complete", "history": self.history}
        write_json(self.log_dir / "output.json", final)
        write_json(self.latest, final)
        return final

    def event(self, name, started, result, status):
        entry = {"stage": name, "status": status, "duration_ms": (monotonic() - started) * 1000,
                 "timestamp": utc(), "output": result}
        self.history.append(entry)
        write_json(self.log_dir / f"{name}_report.json", entry)
        write_json(self.log_dir / "tool_calls.json", self.history)
        with (self.log_dir / "execution.log").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.trace.record(TraceEvent(agent=AgentName.DATASET, operation=f"dspm.{name}", tool=f"Workflow.{name}",
            input_source="dspm_cli", output_destination=f"dspm/traces/{self.run_id}", duration_ms=entry["duration_ms"],
            tool_result=result, error=result.get("error")))

    def problems(self):
        items = problems()
        write_json(self.root / "raw/problem_statements.json", [item.model_dump(mode="json") for item in items])
        return {"problems": len(items), "families": len({item.problem_family_id for item in items})}

    def collect(self):
        items, result = asyncio.run(collect(self.root, self.options["limit"], self.options["enrich"], self.options["refresh"]))
        target = self.root / "raw/dataset_metadata.jsonl"
        if not items and target.exists():
            retained = self.load_catalog()
            result["retained_previous_snapshot"] = True
            result["count_by_provider"] = dict(Counter(record.metadata.provider for record in retained.values()))
        else:
            jsonl(target, [item.model_dump(mode="json") for item in items])
        write_json(self.root / "raw/collection_report.json", result)
        return result

    def pairs(self):
        catalog = self.load_catalog()
        pairs = pair_records(self.load_problems().values(), list(catalog.values()), self.options["per_problem"], self.options["seed"])
        jsonl(self.root / "raw/problem_dataset_pairs.jsonl", [pair.model_dump(mode="json") for pair in pairs])
        return {"pairs": len(pairs), "categories": dict(Counter(pair.category for pair in pairs)),
                "unique_datasets_in_pairs": len({pair.dataset_id for pair in pairs})}

    def embeddings(self):
        problems_by_id, datasets = self.load_problems(), self.load_catalog()
        texts = [text for item in problems_by_id.values() for text in
                 [embedding_text(problem=item), *components(problem=item).values()]]
        texts += [text for item in datasets.values() for text in
                  [embedding_text(metadata=item.metadata), *components(metadata=item.metadata).values()]]
        service = Embeddings(self.root)
        self.vectors = service.encode(texts)
        self.embedding_digest = service.identity
        result = {"model": MODEL, "model_digest": self.embedding_digest, "available": service.available,
                  "availability_error": service.error, **service.stats,
                  "dimensions": sorted({row["dimensions"] for row in self.vectors.values()})}
        write_json(self.root / "raw/embedding_report.json", result)
        return result

    def features(self):
        if self.vectors is None:
            self.embeddings()
        datasets, problems_by_id = self.load_catalog(), self.load_problems()
        evidence_rows = []
        for pair in self.load_pairs():
            problem, dataset = problems_by_id[pair.problem_id], datasets[pair.dataset_id]
            values, formulae, compatibility = calculate(problem, dataset, self.vectors, technical=self.options["technical"],
                                                         memory_bytes=self.memory_bytes)
            ranking = baseline(values)
            basic = {"pair": pair.model_dump(mode="json"), "values": values,
                     "compatibility": compatibility, "baseline": ranking}
            evidence_rows.append({**basic, "calculation": {
                entry["name"]: {"value": entry["value"], "availability": entry["availability"], "inputs": entry["inputs"],
                                "provenance": entry["provenance"]}
                for entry in formulae if entry["name"] in {"semantic_similarity", "target_match", "feature_overlap", "hardware_compatibility"}
            }})
            directory = self.root / "explanations" / pair.pair_id
            if directory.resolve() != directory:
                raise ValueError("The pair explanation folder must remain inside the workspace.")
            directory.mkdir(exist_ok=True)
            write_json(directory / "feature_inputs.json", {"problem": problem.model_dump(mode="json"), "dataset": dataset.model_dump(mode="json")})
            write_json(directory / "feature_calculations.json", formulae)
            write_json(directory / "feature_vector.json", {"version": VERSION, "names": list(values), "values": list(values.values()),
                                                           "missing": [value is None for value in values.values()]})
            write_json(directory / "feature_provenance.json", {entry["name"]: entry["provenance"] for entry in formulae})
            write_json(directory / "feature_explanation.json", {**basic, "calculations": formulae})
        jsonl(self.root / "processed/pair_evidence.jsonl", evidence_rows)
        write_json(self.root / "processed/feature_manifest.json", {
            **schema(), "model_input_columns": [*FEATURES, *("missing_" + name for name in FEATURES)],
            "target": "suitability_score", "exclusions": ["identifiers", "review metadata", "baseline scores", "candidate categories"],
        })
        return {"explanations": len(evidence_rows), "semantic_similarities": sum(row["values"]["semantic_similarity"] is not None for row in evidence_rows)}

    def annotations(self):
        return prepare(self.root / "annotations", self.load_pairs(), self.load_problems(), self.load_catalog())

    def import_annotations(self):
        return {"imported": import_reviews(self.root / "annotations", Path(self.options["annotation_file"]),
                                           {pair.pair_id for pair in self.load_pairs()}, self.options["source"])}

    def build(self):
        problems_by_id, catalog = self.load_problems(), self.load_catalog()
        pairs = self.load_pairs()
        known = {pair.pair_id for pair in pairs}
        annotations = [row for name, source in (("reviewed_labels", "human"), ("provisional_labels", "provisional"), ("weak_labels", "weak"))
                       for row in read_annotations(self.root / f"annotations/{name}.csv", known, source)]
        scores, annotation_report = summarize(annotations)
        rows = []
        pending = {"suitability_score": None, "label_source": "pending", "annotation_confidence": None, "review_status": "pending"}
        for item in self.load_evidence():
            pair = item["pair"]
            if pair["pair_id"] not in known:
                raise ValueError("Pair evidence is stale. Recalculate features before building.")
            problem, dataset = problems_by_id[pair["problem_id"]], catalog[pair["dataset_id"]]
            values = item["values"]
            rows.append({
                **pair, "problem_family_id": problem.problem_family_id, "problem_type": problem.requirements.problem_type.value,
                "domain": problem.requirements.domain, "duplicate_group": dataset.duplicate_group,
                **values, **{"missing_" + name: int(value is None) for name, value in values.items()},
                **scores.get(pair["pair_id"], pending), "split": "unassigned",
            })
        if len(rows) != len(known) or len({row["pair_id"] for row in rows}) != len(known):
            raise ValueError("Corpus and evidence pairs do not agree; regenerate features.")
        checks = quality(list(problems_by_id.values()), list(catalog.values()), pairs, rows, annotation_report)
        if checks["invalid_feature_pairs"] or checks["duplicate_pairs"]:
            raise ValueError("Invalid or duplicate pairs detected; see input evidence.")
        splits, manifest, disjoint = separated(rows, self.options["seed"])
        for name, records in splits.items():
            for row in records:
                row["split"] = name
        processed = self.root / "processed"
        write_csv(processed / "dspm_master_dataset.csv", rows, MASTER_FIELDS)
        for name in ("train", "validation", "test", "dataset_disjoint_test"):
            file = processed / f"dspm_{name}.csv"
            if name in splits or name in disjoint:
                write_csv(file, (splits | disjoint)[name], MASTER_FIELDS)
            else:
                file.unlink(missing_ok=True)
        write_json(processed / "split_manifest.json", manifest)
        write_json(processed / "dataset_quality_report.json", checks)
        statistics = {
            "problems": len(problems_by_id), "families": len({problem.problem_family_id for problem in problems_by_id.values()}),
            "datasets": len(catalog), "providers": dict(Counter(row.metadata.provider for row in catalog.values())),
            "pairs": len(rows), "paired_datasets": len({row["dataset_id"] for row in rows}), "label_sources": checks["label_sources"],
            "real_semantic_pairs": sum(row["semantic_similarity"] is not None for row in rows),
            "split_status": manifest["status"], "train_rows": len(splits.get("train", [])),
            "feature_complete_rows": sum(all(row[name] is not None for name in FEATURES) for row in rows),
        }
        write_json(processed / "dataset_statistics.json", statistics)
        files = sorted(path for directory in ("raw", "processed", "annotations")
                       for path in (self.root / directory).glob("*") if path.is_file() and path.name != "dataset_version.json")
        hashes = {path.relative_to(self.root).as_posix(): digest(path) for path in files}
        version = "dspm-" + hashes["processed/dspm_master_dataset.csv"][:12]
        embedding = read_json(self.root / "raw/embedding_report.json")
        write_json(processed / "dataset_version.json", {"version": version, "feature_schema_version": VERSION,
            "rubric_version": RUBRIC, "generated_at": utc(), "seed": self.options["seed"], "embedding": embedding,
            "statistics": statistics, "split": manifest, "collection_timestamps": sorted({item.retrieved_at for item in catalog.values()}),
            "configuration": self.options, "sha256": hashes})
        return statistics

    def charts(self):
        from .visualization import chart_specs, render
        processed = self.root / "processed"
        frame = pd.read_csv(processed / "dspm_master_dataset.csv").astype(object)
        rows = frame.where(pd.notna(frame), None).to_dict("records")
        evidence = self.load_evidence()
        sample = [item for item in evidence if item["pair"]["problem_id"] == evidence[0]["pair"]["problem_id"]] if evidence else []
        version = read_json(processed / "dataset_version.json")["version"]
        partitions = {name: [row for row in rows if row["split"] == name] for name in ("train", "validation", "test")}
        partitions = partitions if any(partitions.values()) else {}
        specs = chart_specs(list(self.load_problems().values()), list(self.load_catalog().values()), rows, sample, partitions)
        outputs = render(self.root, specs, version)
        return {"generated": [name for name, item in outputs.items() if item["status"] == "generated"],
                "unavailable": [name for name, item in outputs.items() if item["status"] != "generated"]}

    def report(self):
        from .visualization import faculty_report
        processed = self.root / "processed"
        report = faculty_report(self.root, read_json(processed / "dataset_statistics.json"),
            read_json(processed / "dataset_quality_report.json"), read_json(self.root / "visualizations.json"),
            self.load_problems(), self.load_catalog(), self.load_evidence(),
            read_json(processed / "split_manifest.json"), {
                "run_id": str(self.run_id), "trace": f"../traces/{self.run_id}/execution.log",
                "stages": self.history or self.previous_history,
            }, schema())
        return {"report": report.relative_to(self.root).as_posix()}

    def load_problems(self):
        return {row["problem_id"]: Problem.model_validate(row) for row in read_json(self.root / "raw/problem_statements.json")}

    def load_catalog(self):
        return {dataset_key(item.metadata): item for row in read_jsonl(self.root / "raw/dataset_metadata.jsonl")
                if (item := CatalogRecord.model_validate(row))}

    def load_pairs(self):
        return [Pair.model_validate(row) for row in read_jsonl(self.root / "raw/problem_dataset_pairs.jsonl")]

    def load_evidence(self):
        return read_jsonl(self.root / "processed/pair_evidence.jsonl")
