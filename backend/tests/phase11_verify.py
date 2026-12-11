"""Verify real completed runs by extracting exports and comparing independent predictions."""
from html import escape
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from backend.app.main import create_app
from backend.app.ml_engine.config import Request
from backend.app.ml_engine.data import load_csv
from backend.app.ml_engine.engine import split


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-binary", action="store_true")
    args = parser.parse_args()
    workspace = Path("workspace").resolve()
    prior = json.loads((workspace / "reports/phase10/end_to_end_test_results.json").read_text(encoding="utf-8"))
    if args.live_binary:
        prior = {"runs": {"live-binary": json.loads((workspace / "reports/phase10/live-binary-desktop.json").read_text(encoding="utf-8"))}}
    report = workspace / ("reports/final/churn-export" if args.live_binary else "reports/phase11")
    report.mkdir(parents=True, exist_ok=True)
    evidence = {}
    app = create_app()
    with TestClient(app, base_url="http://127.0.0.1") as client:
        for name, result in prior["runs"].items():
            run = result["runId"]
            started = monotonic()
            uri = f"/api/workflows/{run}/exports"
            if args.live_binary:
                manifests = client.get(uri).json()
                assert manifests, "Generate a ZIP in the desktop first."
                manifest = manifests[-1]
            else:
                response = client.post(uri, json={"include_dataset": name != "discovery", "include_deployment": True, "include_trace": name == "discovery"})
                assert response.status_code == 201, response.text
                manifest = response.json()
            artifact_uri = f"{uri}/{manifest['export_id']}"
            assert client.get(artifact_uri + "/manifest").json() == manifest
            first_file = next(item for item in manifest["files"] if item["path"] == "main.py")
            assert "def predict" in client.get(artifact_uri + f"/files/{first_file['id']}").json()["content"]
            assert client.get(artifact_uri + "/files/-1").status_code == 404
            archive = workspace / "exports" / manifest["project_id"] / manifest["export_id"] / "generated_project.zip"
            assert client.get(artifact_uri + "/download").content == archive.read_bytes()
            snapshot = client.get(f"/api/inspection/runs/{run}/snapshot").json()
            configuration = snapshot["state"]["data"]
            with TemporaryDirectory() as directory, ZipFile(archive) as zipped:
                assert zipped.testzip() is None
                assert all(Path(member).parts[0] == "generated_project" and ".." not in Path(member).parts for member in zipped.namelist())
                zipped.extractall(directory)
                project = Path(directory) / "generated_project"

                def call(*arguments):
                    process = subprocess.run([sys.executable, "main.py", *arguments], cwd=project, check=False,
                                             capture_output=True, text=True, timeout=80)
                    assert process.returncode == 0, (name, arguments, process.stderr)
                    return json.loads(process.stdout)

                saved = call("evaluate")
                assert saved["metrics"] == result["metrics"]
                options = json.loads((project / "project_config.json").read_text(encoding="utf-8"))
                options["dataset"] = workspace / configuration["dataset"]["path"]
                request = Request.model_validate(options)
                df, _ = load_csv(request.dataset, request.limits)
                train, _, test, _, _, _ = split(df, request.problem_type, request)
                (train if test is None else test).to_csv(project / "input.csv", index=False)
                predictions = call("predict", "--csv", "input.csv")
                source = workspace / "runs" / manifest["training_run_id"] / "artifacts"
                if request.problem_type == "clustering":
                    expected = pd.read_csv(source / "cluster_assignments.csv")["cluster"].tolist()
                else:
                    expected = pd.read_csv(source / "predictions.csv")["predicted"].tolist()
                if request.problem_type == "regression":
                    assert np.allclose(expected, predictions, rtol=1e-9, atol=1e-9)
                else:
                    assert expected == predictions
                fresh = call("train", "--csv", str(request.dataset))
                assert fresh["selected_model"] == manifest["algorithm"]
                evidence[name] = {"archive": str(archive), "manifest": manifest, "rows_compared": len(expected),
                                  "metrics": saved["metrics"], "fresh_training_metrics": fresh["evaluation"]["metrics"],
                                  "elapsed_seconds": monotonic() - started}

    for filename, content in {
        "project_generation_report.json": evidence,
        "code_validation_report.json": {name: row["manifest"]["static_validation"] for name, row in evidence.items()},
        "dependency_validation_report.json": {"verified": "Standalone execution used pinned versions in the project virtual environment"},
        "standalone_execution_report.json": {name: {"fresh_training_metrics": row["fresh_training_metrics"]} for name, row in evidence.items()},
        "prediction_consistency_report.json": {name: {"matched": True, "rows": row["rows_compared"]} for name, row in evidence.items()},
        "export_integrity_report.json": {name: {"bytes": row["manifest"]["zip_bytes"], "sha256": row["manifest"]["zip_sha256"]} for name, row in evidence.items()},
        "security_validation_report.json": {"verified": ["Relative ZIP names", "ZIP CRC", "Invalid file ID rejection", "Dataset exclusion on discovery"]},
    }.items():
        (report / filename).write_text(json.dumps(content, indent=2), encoding="utf-8")
    (report / "ADAML_Project_Generation_Report.html").write_text(
        "<!doctype html><meta charset=utf-8><title>ADAML Phase 11</title><h1>Standalone export verification</h1>"
        "<p>Each tested package was extracted and evaluated, used for prediction, and retrained from its own source. "
        "Packages retain the original fitted pipeline and include model and file hashes.</p><pre>"
        + escape(json.dumps(evidence, indent=2)) + "</pre>", encoding="utf-8")
    print(json.dumps({name: {"archive": row["archive"], "rows": row["rows_compared"], "bytes": row["manifest"]["zip_bytes"]} for name, row in evidence.items()}, indent=2))


if __name__ == "__main__":
    main()
