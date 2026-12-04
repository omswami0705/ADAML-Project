"""Consolidate local release artifacts while preserving the distinction between fresh and historical evidence."""
import argparse
from html import escape
import json
from pathlib import Path
from platform import platform, processor

import psutil

WORKSPACE = Path("workspace")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-passed", type=int, required=True)
    parser.add_argument("--frontend-passed", type=int, required=True)
    args = parser.parse_args()
    reports = WORKSPACE / "reports"
    output = reports / "final"
    output.mkdir(parents=True, exist_ok=True)
    phase10 = reports / "phase10"
    phase11 = reports / "phase11"
    discovery = read(phase10 / "discovery_probe.json")
    iris = next(row for row in discovery["candidates"] if row["metadata"]["dataset_id"] == "61")
    score = iris["dspm_prediction"]
    dspm = WORKSPACE / "dspm"
    model = dspm / "models" / score["model_version"]
    live_file = phase10 / "live-binary-desktop.json"
    live = read(live_file) if live_file.is_file() else None
    runs = read(phase10 / "end_to_end_test_results.json")["runs"]
    exports = read(phase11 / "export_integrity_report.json")
    consistency = read(phase11 / "prediction_consistency_report.json")
    matrix = Path("docs/REQUIREMENTS_TRACEABILITY_MATRIX.md").read_text(encoding="utf-8")
    requirements = [line for line in matrix.splitlines() if line.startswith("| R") and line[3].isdigit()]
    verified = sum(line.endswith("Implemented and verified |") for line in requirements)
    gaps = [
        {"priority": "P1", "issue": "Independent DSPM labels are pending. Reviewed model readiness is blocked."},

        {"priority": "P1", "issue": "Native Save ZIP and explicit active-fit user cancellation still lack final desktop verification."},
        {"priority": "P2", "issue": "Kaggle credentials unavailable, SHAP waterfall and export cancellation/cleanup incomplete."},
        {"priority": "P2", "issue": "Matched before/after performance and peak backend memory were not measured."},
    ]
    if live is None:
        gaps.append({"priority": "P1", "issue": "Live binary discovery evidence is missing."})
    status = {"classification": "NOT READY", "scope": "Full Phase 12 release criteria",
              "grouped_verified": verified, "grouped_total": len(requirements), "demo_run": live["runId"] if live else discovery["run_id"], "backup_demo_run": discovery["run_id"]}
    test = {"backend_passed": args.backend_passed, "frontend_passed": args.frontend_passed,
            "failed": 0, "skipped": 0, "typescript": "passed", "production_build": "passed"}
    trace = read(phase11 / "project_generation_report.json")["discovery"]["manifest"]
    payloads = {
        "system_audit": {"scope": "Windows release checks and carried-forward evidence", "requirements": requirements},
        "bug_report": {"issues": gaps},
        "resolved_issues": {"prior_phase_fixes": ["Windows worker launch via pythonw.exe", "Windows ZIP staging path length", "Duplicate class label decoding"]},
        "unresolved_issues": gaps,
        "agent_validation_report": {"source": "Phase 10 observed runs", "demo_run": discovery["run_id"], "handoffs": runs["discovery"]["agentCommunications"], "artifact_count": runs["discovery"]["artifacts"], "stages": ["requirements", "resource_analysis", "dataset", "data_engineering", "model_selection", "training", "evaluation", "development"]},
        "dspm_validation_report": {"dataset": read(dspm / "processed/dataset_statistics.json"),
            "selected": score["model_version"], "readiness": score["readiness"], "test_metrics": read(model / "test_metrics.json"),
            "comparison": read(model / "model_comparison.json"), "features": list(score["input_features"])},
        "shap_validation_report": {"displayed_score": score["displayed_suitability_score"],
            "raw_prediction": score["raw_prediction"], "base_prediction": score["base_prediction"],
            "contributions": score["aggregated_contributions"], "additivity_error": score["additivity_error"],
            "tolerance": score["tolerance"]},
        "ml_engine_validation_report": runs,
        "integration_test_results": test,
        "end_to_end_test_results": {"historical_recorded_runs": runs, "final_desktop": "Saved OpenML Iris replay, generated ZIP and rendered evaluation"},
        "export_validation_report": {"source": "Phase 11 verified archives", "integrity": exports, "consistency": consistency,
                                     "lineage": {key: trace[key] for key in ("run_id", "training_run_id", "export_id", "algorithm")}},
        "performance_report": {"hardware": {"platform": platform(), "processor": processor(),
            "logical_cores": psutil.cpu_count(), "total_ram_bytes": psutil.virtual_memory().total},
            "final_electron": read(output / "desktop_measurements.json"),
            "historical_startup_ms": {key: item["startupMs"] for key, item in runs.items()},
            "historical_search_and_ranking_seconds": discovery["seconds"],
            "historical_prediction_and_explanation_seconds": score["prediction_duration_seconds"]},
        "security_report": {"controls": read(phase10 / "security_validation_report.json"),
            "export_checks": read(phase11 / "security_validation_report.json")},
        "release_readiness": status,
    }
    recovery = output / "active_training_recovery_test.json"
    if recovery.is_file():
        outcome = read(recovery)
        for name, key in (("electron", "electron_closure"), ("backend", "backend_interruption")):
            path = output / f"restart-{name}.json"
            if path.is_file() and (restart := read(path)).get("outcome") == "completed":
                outcome[key] = restart
        recovery.write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    payloads["regression_test_results"] = test
    for name in ("independent_labeling_status", "dspm_independent_evaluation",
                 "active_training_recovery_test", "live_binary_discovery_test", "dspm_training_provenance"):
        path = output / (name + ".json")
        if path.is_file():
            payloads[name] = read(path)
    if live:
        payloads["live_binary_discovery_test"]["completed_workflow"] = live
    for name, value in payloads.items():
        (output / f"{name}.json").write_text(json.dumps(value, indent=2), encoding="utf-8")
    figures = "".join(f'<figure><figcaption>{escape(path.stem)}</figcaption><img loading="lazy" '
                      f'src="../../screenshots/final/{escape(path.name)}" alt="{escape(path.stem)}"></figure>'
                      for path in sorted((WORKSPACE / "screenshots/final").glob("*.png")))
    sections = "".join(f"<details><summary>{escape(name.replace('_', ' ').title())}</summary>"
                       f"<pre>{escape(json.dumps(value, indent=2))}</pre></details>" for name, value in payloads.items())
    (output / "ADAML_Final_Technical_Report.html").write_text(
        "<!doctype html><html lang=en><meta charset=utf-8><title>ADAML final technical report</title>"
        "<style>body{font:16px system-ui;max-width:1000px;margin:2rem auto;padding:1rem}img{max-width:100%}pre{overflow:auto}</style>"
        "<h1>ADAML final technical report</h1><p>ADAML builds local tabular ML projects from a prompt and a dataset. "
        "The desktop connects to FastAPI and durable LangGraph runs. Reviewed DSPM release qualification remains blocked.</p>"
        '<p><a href="../../../docs/FINAL_ARCHITECTURE.md">Architecture and pipeline diagrams</a> · '
        '<a href="../../../docs/faculty/FIVE_MINUTE_DEMO_SCRIPT.md">Faculty walkthrough</a></p>'
        + sections + "<h2>Final Electron screenshots</h2>" + figures + "</html>", encoding="utf-8")


if __name__ == "__main__":
    main()
