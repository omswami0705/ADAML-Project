"""Package a completed workflow with the exact standalone ML runtime and selected fitted pipeline."""
import ast
from hashlib import sha256
from html import escape
from importlib.metadata import version
import json
import subprocess
import sys
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4
from zipfile import ZipFile, ZIP_DEFLATED

from pydantic import BaseModel, ConfigDict

from .api.ml import local_csv
from .ml_engine.data import load_csv
from .ml_engine.engine import split
from .ml_engine.jobs import run_directory


class ExportOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include_dataset: bool = False
    include_model: bool = True
    include_notebook: bool = True
    include_reports: bool = True
    include_deployment: bool = False
    include_trace: bool = False


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def managed(root, path):
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError("Unsafe export location.")
    return path


def create_export(workspace, state, request, options, record, trace=None):
    root = workspace.resolve()
    project = managed(root, root / "exports" / str(state.project_id))
    project.mkdir(parents=True, exist_ok=True)
    export_id = uuid4()
    destination = managed(root, project / str(export_id))
    source = run_directory(root, UUID(state.data["training_id"]))
    csv = local_csv(root, Path(state.data["dataset"]["path"]))
    dataset_hash = digest(csv)
    split_report = managed(root, source / "pipeline_split.json")
    if split_report.is_file():
        recorded_hash = json.loads(split_report.read_text(encoding="utf-8")).get("dataset_sha256")
        if recorded_hash and dataset_hash != recorded_hash:
            raise ValueError("The source dataset changed since training.")
    metadata = record["metadata"]
    license_name = (metadata.get("license") or "").strip().lower()
    if options.include_dataset and metadata.get("provider") in {"openml", "kaggle"} and license_name not in {
        "cc0", "cc0-1.0", "cc by 4.0", "cc-by-4.0", "public domain",
    }:
        raise ValueError("Dataset redistribution permission is unavailable for this source. Export metadata only.")
    template = Path(__file__).with_name("export_templates")
    app = Path(__file__).parent
    with TemporaryDirectory(dir=project, prefix=".building-") as temporary:
        work = Path(temporary) / "p"
        package = work / "generated_project"
        package.mkdir(parents=True)
        def copy(origin, relative):
            target = package / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(origin, target)
        def put(relative, value):
            target = package / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

        for name in ("main.py", "README.md"):
            copy(template / name, name)
        if options.include_deployment:
            copy(template / "deployment.py", "deployment.py")
        runtime = [str(path.relative_to(app)).replace("\\", "/") for path in (app / "ml_engine").glob("*.py")
                   if path.name not in {"__main__.py", "jobs.py"}]
        runtime += ["agents/base.py", "schemas/contracts.py", "schemas/project.py", "tracing/writer.py"]
        for relative in runtime:
            copy(app / relative, "backend/app/" + relative)
        packages = ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "joblib", "pydantic", "psutil", "optuna", "threadpoolctl"]
        if options.include_deployment:
            packages += ["fastapi", "uvicorn"]
        (package / "requirements.txt").write_text("".join(f"{name}=={version(name)}\n" for name in packages), encoding="utf-8")

        config = request.model_dump(mode="json")
        config["dataset"] = "data/raw/dataset.csv"
        put("project_config.json", config)
        put("data/dataset_info.json", {
            "included": options.include_dataset, "sha256": dataset_hash,
            **{key: metadata.get(key) for key in ("name", "provider", "license", "source_url", "row_count", "column_count", "target_column")},
        })
        if options.include_dataset:
            copy(csv, "data/raw/dataset.csv")
        model = json.loads(managed(root, source / "model_metadata.json").read_text(encoding="utf-8"))
        model["training_run_id"] = state.data["training_id"]
        model["preprocessing"] = config["preprocessing"]
        model["sha256"] = None
        fitted = managed(root, source / "artifacts" / "best_model.joblib")
        if options.include_model and model["supports_prediction"]:
            copy(fitted, "models/best_model.joblib")
            model["sha256"] = digest(package / "models/best_model.joblib")
        put("models/model_metadata.json", model)
        if options.include_reports:
            for name in ("evaluation_report.json", "model_comparison.json", "preprocessing_report.json", "feature_report.json", "visualizations.json", "training_report.json"):
                copy(managed(root, source / name), "reports/" + name)
            (package / "reports/evaluation_report.html").write_text(
                "<!doctype html><meta charset=utf-8><title>Evaluation</title><h1>Recorded evaluation</h1><pre>"
                + escape(json.dumps(model["evaluation"], indent=2)) + "</pre>", encoding="utf-8")
            for name in ("pipeline_validation.json", "pipeline_acceptance.json", "pipeline_split.json"):
                report = managed(root, source / name)
                if report.is_file():
                    copy(report, "reports/" + name)
        if options.include_trace and trace:
            put("reports/execution_summary.json", {key: trace.get(key) for key in ("dspm", "communications", "artifacts", "statistics")})
        if options.include_notebook:
            put("notebooks/exploratory_data_analysis.ipynb", {
                "nbformat": 4, "nbformat_minor": 5, "metadata": {},
                "cells": [{"id": "preview", "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": ["import pandas as pd\n", "from pathlib import Path\n",
                                      "path = next(p for p in [Path('data/raw/dataset.csv'), Path('../data/raw/dataset.csv')] if p.is_file())\n",
                                      "data = pd.read_csv(path)\n", "display(data.describe(include='all'))"]}],
            })
        files = []
        for path in sorted(package.rglob("*")):
            if path.is_file():
                if path.suffix == ".py":
                    ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
                relative = path.relative_to(package).as_posix()
                files.append({"id": len(files), "path": relative, "bytes": path.stat().st_size, "sha256": digest(path)})
        manifest = {"export_id": str(export_id), "project_id": str(state.project_id), "run_id": str(state.run_id),
                    "training_run_id": state.data["training_id"], "algorithm": model["algorithm"],
                    "options": options.model_dump(), "files": files, "static_validation": "passed", "status": "ready"}
        put("export_manifest.json", manifest)
        archive = work / "generated_project.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=3) as zipped:
            for path in sorted(package.rglob("*")):
                if path.is_file():
                    zipped.write(path, "generated_project/" + path.relative_to(package).as_posix())
        with ZipFile(archive) as zipped:
            if zipped.testzip() is not None:
                raise ValueError("ZIP integrity validation failed.")
            extracted = Path(temporary) / "verify"
            zipped.extractall(extracted)
        standalone = extracted / "generated_project"
        def execute(*args):
            try:
                process = subprocess.run([sys.executable, "-E", str(standalone / "main.py"), *args],
                                         cwd=standalone, capture_output=True, timeout=60, check=True)
                return json.loads(process.stdout)
            except (subprocess.SubprocessError, ValueError) as error:
                raise ValueError("Independent export command failed.") from error

        if execute("evaluate") != model["evaluation"]:
            raise ValueError("Standalone evaluation differed from the recorded report.")
        verification = {"evaluation": "passed", "prediction": "not_applicable"}
        if model["sha256"]:
            import joblib
            if request.problem_type is None:
                raise ValueError("Export verification requires a recorded task.")
            frame, _ = load_csv(csv, request.limits)
            development, *_ = split(frame, request.problem_type, request)
            probe = Path(temporary) / "probe.csv"
            development.iloc[:5].to_csv(probe, index=False)
            fitted_model = joblib.load(fitted)
            expected = fitted_model.predict(development.iloc[:5]).tolist()
            actual = execute("predict", "--csv", str(probe))
            if isinstance(expected[0], float):
                import numpy as np
                matched = np.allclose(expected, actual, rtol=1e-8, atol=1e-10)
            else:
                matched = expected == actual
            if not matched:
                raise ValueError("Standalone predictions differed from the fitted pipeline.")
            verification.update(prediction="passed", probe_rows=len(expected))
        manifest["standalone_verification"] = verification
        manifest.update(zip_bytes=archive.stat().st_size, zip_sha256=digest(archive))
        (work / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        work.rename(destination)
    return manifest
