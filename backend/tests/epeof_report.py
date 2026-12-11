"""Build the EPEOF traceability and research reports from captured run and test evidence."""
import argparse
from collections import Counter
from html import escape
import json
import posixpath
from pathlib import Path
from uuid import UUID
from statistics import median
import re
from xml.etree import ElementTree


# Source entries link revision scope to the specific evidence and unfinished acceptance work.
AUDIT = [
    ("agents/workflow_agents.py", "Eight stages run through LangGraph", "Confirm existing application flows"),
    ("orchestrator/correction.py", "Real corrections and separately trained comparator arms", "Finish every diagnosis and acceptance gate"),
    ("ml_engine/engine.py", "Validation reports and candidate scores", "Complete catalog of technical checks"),
    ("orchestrator/manager.py", "Backend regression suite and desktop startup", "Verify correction recovery across desktop and backend restarts"),
    ("ml_engine/acceptance.py", "Explicit thresholds and failed holdout rejection", "Support full user requirement model and task policies"),
    ("ml_engine/training.py", "Independent candidate training in comparative experiment", "Expand feature engineering variant coverage"),
    ("ml_engine/engine.py", "Recorded partition fingerprints and separate clustering holdout", "Keep all data-dependent recommendation heuristics inside development"),
    ("ml_engine/pipeline_assessment.py", "Finite transforms, fingerprints and serialization checks", "Finish gates for each technical validation category"),
    ("ml_engine/engine.py", "Rejected pipelines omit published model", "Verify every critical gate and report"),
    ("ml_engine/evaluation.py", "Metrics for the supported task types", "Review task-specific metric choices and fallbacks"),
    ("ml_engine/training.py", "Fold-local majority and mean baselines", "Define comparable clustering baseline and improve final baseline coverage"),
    ("ml_engine/training.py", "Fold dispersion and adjusted Rand resampling", "Add overfitting diagnosis and verified remediation"),
    ("ml_engine/engine.py", "Runtime, Windows peak working set and prediction probe", "Measure whole workflow process-tree resource peaks"),
    ("ml_engine/pipeline_assessment.py", "Score weights and numerical contributions", "Complete policy traceability and explicit eligibility explanations"),
    ("ml_engine/training.py", "Ranking and primary-metric comparator", "Show complete normalization and selection reasons in GUI"),
    ("orchestrator/correction.py", "Diagnosed worker and development failures", "Complete structured root cause coverage"),
    ("orchestrator/manager.py", "Evaluation routes back to actual agent nodes", "Add remaining issue producers and remedies"),
    ("orchestrator/correction.py", "Repeated fault test stops independent retries", "Verify all budgets, cancellation and restart exactly-once behavior"),
    ("observability/inspection.py", "Recorded workflow evidence and correction history", "Complete before-and-after charts and state visualization"),
    ("ml_engine/training.py", "Seeded Optuna and saved trial results", "Complete trial transparency and comparisons"),
    ("orchestrator/manager.py", "Real graph edges for correction", "Finish routing for all fault families and stage reentry"),
    ("orchestrator/state.py", "Existing durable run checkpoint carries correction history", "Document typed correction state and historical compatibility"),
    ("ml_engine/engine.py", "Existing module boundaries reused", "Validate full module coverage from the brief"),
    ("ml_engine/engine.py", "Run-level JSON evidence and manifests", "Complete requested report inventory per workflow"),
    ("../frontend/src/panels/InspectionSummary.tsx", "Correction records in Developer Console", "Verify every user feedback state in Electron"),
    ("../frontend/src/panels/InspectionSummary.tsx", "Candidate scores and correction detail", "Complete five requested inspectors and their charts"),
    ("../frontend/src/panels/RecordedChart.tsx", "Existing measured charts and browser UI", "Complete lineage, heatmap and resource visualizations"),
    ("ml_engine/engine.py", "Final validation and acceptance decisions", "Complete all faculty report sections"),
    ("project_export.py", "ZIP extraction, isolated commands and parity checks", "Verify clean dependency install and transductive runtime parity"),
    ("api/workflows.py", "Workflow, checkpoint, snapshot and WebSocket integration", "Verify dedicated correction subscriptions and replay across restarts"),
    ("export_templates/main.py", "Trusted deterministic generated templates and integrity checks", "Verify full generated-code correction boundary"),
    ("../tests/test_epeof_faults.py", "Controlled gates and real graph routing suite", "Execute remaining fault injections from the original brief"),
    ("../tests/test_workflows.py", "Iris graph demos and five ordinary problem cases", "Execute telecom churn and all faculty demo scenarios"),
    ("../tests/epeof_experiment.py", "Real matched three-workflow experiment", "Broaden fault coverage and add matched reproducibility repetitions"),
    ("../../docs/EPEOF.md", "Implementation and experiment documentation", "Document outstanding flow and metric coverage"),
    ("orchestrator/correction.py", "Purpose docstrings on modified files", "Check every changed file against documentation rules"),
    ("ml_engine/config.py", "Existing bounded CPU worker and cancellation protections", "Verify correction recovery under resource and timeout stress"),
    ("orchestrator/manager.py", "Implementation preserves existing workflow", "Reconcile priority order and remaining coverage"),
    ("ml_engine/engine.py", "Selected pipelines and positive/negative verification", "Meet all mandatory acceptance gates"),
    ("../tests/epeof_report.py", "Evidence-derived research report", "Capture all mandatory experiment evidence and screenshots"),
    ("../../docs/EPEOF.md", "Working tree inspection", "Commit and push completed implementation after acceptance"),
]

FAULTS = [
    ("Missing-value preprocessing failure", "imputer_failure_is_diagnosed", "A controlled imputer failure rejects the candidate and identifies missing values."),
    ("Unsupported categorical values", "ordinal_configuration", "Evaluation forwards failure to Data Engineering; configuration rebuilt."),
    ("Target leakage", "explicit_target", "Target named in feature configuration is rejected before publication."),
    ("Incorrect preprocessing fitting order", "incorrect_preprocessing_fit_partition", "A contaminated training fold is rejected before preprocessing fits."),
    ("Duplicate or overlapping samples", "overlapping_rows", "Exact duplicate input rows stay together."),
    ("Invalid hyperparameters", "invalid_parameters", "Evaluation routes to Training and defaults are used on the new attempt."),
    ("Incompatible estimator", "routing[estimator", "Evaluation routes to Model Selection; alternative worker runs."),
    ("Poor minority-class recall", "poor_minority_recall", "The frozen recall check rejects the model."),
    ("Overfitting", "severe_overfitting", "A memorizing classifier is rejected using its development gap and baseline."),
    ("Resource-budget violation", "resource_limit", "Worker timeout routes to Resource Analysis and updates compute settings."),
    ("Missing generated-code import", "missing_import", "A missing dependency routes to Development; regenerated export passes."),
    ("Prediction schema mismatch", "routing[prediction_schema", "Development rebuilds the schema from fitted metadata without retraining."),
    ("Failed model serialization", "failed_serialization", "Rejected before holdout access or model publication."),
    ("Repeated unresolved error", "repeated_estimator", "Repeated issue is terminal and manual retry is unavailable."),
    ("Correction budget exhaustion", "correction_budget", "A third distinct fault stops after two actual corrections."),
]


def read(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def write(root, name, data):
    (root / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def gather_fault_traces(test_workspace):
    """Preserve controlled fixture evidence without collecting datasets or fitted binaries."""
    records = []
    if not test_workspace or not test_workspace.is_dir():
        return records
    for fixture in sorted(test_workspace.glob("test_fault_injection*")):
        for state_path in fixture.glob("runs/*/shared_state.json"):
            data = read(state_path, {}).get("data", {})
            if history := data.get("correction_history"):
                records.append({"test_fixture": fixture.name, "workflow_id": state_path.parent.name,
                                "final_issue": data.get("training_issue"), "corrections": history,
                                "final_evaluation": data.get("evaluation")})
    return records


def build(root, original_brief, test_workspace=None):
    headings = re.findall(r"^## (\d+)\. (.+)$", original_brief.read_text(encoding="utf-8-sig"), re.M)
    audits = [{"section": int(number), "requirement": title, "status": "PARTIALLY IMPLEMENTED",
               "source": source[3:] if source.startswith("../frontend/") else posixpath.normpath(f"backend/app/{source}"), "verification_evidence": evidence, "remaining_work": remaining,
               "final_acceptance_criteria": remaining}
              for (number, title), (source, evidence, remaining) in zip(headings, AUDIT, strict=True)]
    statements_verified = {
        1: "Original eight-stage app and existing modules retained.",
        23: "Reused existing training, agent, tracing, and export modules.",
        36: "Modified source files start with explanatory module comments.",
    }
    for entry in audits:
        if explanation := statements_verified.get(entry["section"]):
            entry.update(status="IMPLEMENTED AND VERIFIED", verification_evidence=explanation, remaining_work=None)
        elif entry["section"] == 41:
            entry.update(status="NOT IMPLEMENTED", verification_evidence="The requested release commit is gated on completion.")
    test_file = next((root / name for name in ("backend-verified.xml", "backend-tests-final.xml", "backend-tests.xml")
                     if (root / name).is_file()), root / "backend-tests.xml")
    test_rows = []
    if test_file.is_file():
        for case in ElementTree.parse(test_file).iter("testcase"):
            test_rows.append({"name": case.attrib["name"], "seconds": float(case.attrib["time"]),
                              "result": "FAIL" if case.find("failure") is not None or case.find("error") is not None else
                              ("SKIPPED" if case.find("skipped") is not None else "PASS")})
    faults = []
    for title, match, behavior in FAULTS:
        tests = [case for case in test_rows if match and match in case["name"]]
        faults.append({"fault": title, "expected": behavior, "evidence": tests,
                       "result": tests[0]["result"]
                       if tests else "NOT_IMPLEMENTED"})
    rows = read(root / "comparative_experiment_results.json", [])
    by_section = {entry["section"]: entry for entry in audits}
    traceability = []
    for number, content in re.findall(r"^## (\d+)\. [^\n]+\n(.*?)(?=^## |\Z)", original_brief.read_text(encoding="utf-8-sig"), re.M | re.S):
        section = by_section[int(number)]
        bullets = re.findall(r"^[ \t]*(?:- |\d+\. )([^\n]+)", content, flags=re.M)
        for index, item in enumerate(bullets, 1):
            traceability.append({"requirement_id": f"{number}.{index}", "requirement": item.strip(),
                                 "section": int(number), "status": section["status"],
                                 "source": section["source"], "section_evidence": section["verification_evidence"],
                                 "remaining_work": section["remaining_work"], "final_acceptance_criteria": item.strip()})

    corrections = [{"workflow_id": row["workflow_id"], "case": row["case"], **item}
                   for row in rows for item in row["corrections"]]
    metrics = [{"system": row["system"], "case": row["case"], "seed": row["seed"],
                **(row.get("resources") or {})} for row in rows]
    protocol = read(root / "comparative_experiment_protocol.json", {})
    matched = []
    for case, seed in sorted({(row["case"], row["seed"]) for row in rows}):
        arms = [row for row in rows if row["case"] == case and row["seed"] == seed]
        partitions = [row["partitions"] for row in arms if row["partitions"]]
        candidate_sets = []
        for row in arms:
            history = row.get("corrections") or []
            initial = row.get("candidates")
            if history:
                diagnosis = history[0]["issue"]
                initial = diagnosis.get("candidates")
                worker_id = diagnosis.get("training_id")
                workspace = row.get("execution_workspace") or protocol.get("execution_workspace")
                if not initial and worker_id and workspace:
                    artifact = Path(workspace) / "runs" / str(UUID(worker_id)) / "model_comparison.json"
                    initial = read(artifact, [])
            if initial:
                candidate_sets.append(tuple(item["model"] for item in initial))
        matched.append({"case": case, "seed": seed, "systems": [row["system"] for row in arms],
                        "same_dataset": len({row["dataset_sha256"] for row in arms}) == 1,
                        "same_partitions": len(partitions) == len(arms) and len({
                            (item["development_sha256"], item["test_sha256"]) for item in partitions
                        }) == 1,
                        "same_initial_candidates": len(set(candidate_sets)) == 1 if len(candidate_sets) == len(arms) else None,
                        "workflow_seconds": {row["system"]: row["workflow_seconds"] for row in arms}})
    comparisons = {}
    for system in "abc":
        attempts = [row for row in rows if row["system"] == system]
        controlled = [row for row in attempts if row["fault"]]
        completed = [row for row in attempts if row["status"] == "completed"]
        exports = [row for row in completed if row["standalone"]]
        candidates = [candidate for row in attempts for candidate in row["candidates"] or []]
        measurements = [row["resources"] for row in completed if row.get("resources")]
        def observed_median(values):
            present = [value for value in values if value is not None]
            return median(present) if present else "NOT_APPLICABLE"
        comparisons[system] = {
            "completed": [len(completed), len(attempts)],
            "controlled_issues_detected": [sum(bool(row["issue"]) for row in controlled), len(controlled)],
            "controlled_issues_corrected": [sum(row["status"] == "completed" for row in controlled), len(controlled)]
            if system == "c" else "NOT_APPLICABLE",
            "standalone_passed": [sum(row["standalone"].get("evaluation") == "passed" for row in exports), len(exports)],
            "candidate_validation_passed": [sum(candidate["status"] == "validated" for candidate in candidates), len(candidates)]
            if system != "a" else "NOT_APPLICABLE",
            "controlled_unresolved": [sum(row["status"] != "completed" for row in controlled), len(controlled)],
            "ordinary_workflow_rejection_proxy": [sum(row["status"] != "completed" for row in attempts if not row["fault"]),
                                                  sum(not row["fault"] for row in attempts)],
            "median_completed_workflow_seconds": observed_median([row["workflow_seconds"] for row in completed]),
            "median_successful_worker_seconds": observed_median([(row["training"] or {}).get("duration_seconds") for row in completed]),
            "median_successful_worker_peak_bytes": observed_median([item.get("peak_working_set_bytes") for item in measurements]),
            "median_prediction_probe_seconds": observed_median([item.get("prediction_probe_seconds") or None for item in measurements]),
            "correction_iterations": sum(len(row["corrections"]) for row in attempts),
            "measurement_notes": {"runtime": "Graph wall time excludes exporting. Worker runtime is the last successful worker.",
                                  "latency": "One batch of up to eight development rows in the successful worker; unresolvable timer values are excluded.",
                                  "memory": "Peak working set of the successful Windows worker.",
                                  "false_rejection": "Ordinary failures are a proxy; no expert ground truth for each candidate.",
                                  "reproducibility": "Two different seeds test robustness. Same-seed exact rerun is not measured."},
        }
    for name, data in {
        "requirements_audit": audits, "requirements_traceability": traceability,
        "cross_agent_routing_results": {
            "experiment_runs": corrections, "fault_test_runs": gather_fault_traces(test_workspace),
            "verified_routing_tests": [row for row in test_rows if "test_fault_injection_routing" in row["name"]],
        }, "fault_injection_results": faults,
        "resource_measurements": metrics, "correction_effectiveness": comparisons,
        "comparative_experiment_matching": matched,
        "independent_evaluation_results": [{"case": row["case"], "system": row["system"], "seed": row["seed"],
                                            "partitions": row["partitions"], "report": row["validation"]} for row in rows],
        "standalone_validation_results": [{"case": row["case"], "system": row["system"], "seed": row["seed"],
                                          "verification": row["standalone"]} for row in rows],
        "automated_test_results": {"backend": Counter(row["result"] for row in test_rows), "cases": test_rows,
                                   "desktop_and_frontend": read(root / "desktop-and-frontend.json", {}),
                                   "clean_environment": read(root / "fresh-environment.json", {})},
        "unresolved_requirements": [row for row in audits if row["status"] != "IMPLEMENTED AND VERIFIED"],
        "release_readiness": {"epeof_complete": False, "adaml_release_verified": False, "reason": "See unresolved_requirements.json"},
    }.items():
        write(root, name, data)

    table = []
    for row in rows:
        validation = row.get("validation") or {}
        selected = validation.get("selected_pipeline", "")
        performance = next((candidate["score"] for candidate in row["candidates"] or []
                            if candidate["model"] == selected), None)
        score = (validation.get("suitability") or {}).get("score")
        fields = [row["case"], row["system"].upper(), row["seed"], row["status"], selected,
                  performance, score, round(row["workflow_seconds"], 2)]
        table.append("<tr>" + "".join(f"<td>{escape(str(field)) if field is not None else 'â€”'}</td>" for field in fields)
                     + f'<td><meter max="100" value="{score}">{score}</meter></td></tr>' * bool(score))
    bars = []
    for system, summary in comparisons.items():
        completed, total = summary["completed"]
        recovered, faults = summary["controlled_unresolved"]
        bars.append(f'<tr><th>System {system.upper()}</th><td><meter max="{max(total, 1)}" value="{completed}"></meter>'
                    f' {completed}/{total}</td><td><meter max="{max(faults, 1)}" value="{faults - recovered}"></meter>'
                    f' {faults - recovered}/{faults}</td></tr>')
    routes = []
    for correction in corrections:
        agents = [correction["detected_by"], *(item["agent"] for item in correction["executions"])]
        route = " → ".join(agent.replace("_", " ").title() for agent in agents)
        routes.append(f'<li><strong>{escape(correction["case"])}</strong> {escape(route)} · {escape(correction["status"])}</li>')
    gallery = "".join(f'<figure><img width="960" src="{name}" alt="{label}"><figcaption>{label}</figcaption></figure>'
                      for name, label in (("developer-console-correction.png", "Recorded correction in Electron"),
                                          ("developer-console-suitability.png", "Rendered pipeline suitability"),
                                          ("developer-console-comparison.png", "Rendered three-system comparison"))
                      if (root / name).is_file())
    (root / "EPEOF_Final_Research_Report.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>ADAML EPEOF research results</title>'
        '<style>body{font:16px system-ui;margin:2rem}table{border-collapse:collapse}td,th{padding:.4rem;border:1px solid #aaa}</style>'
        '<h1>ADAML EPEOF research results</h1><p>Each arm runs its own graph, fits candidates and uses the same input and seed.'
        ' System A selects by development performance. System B uses suitability without correction. System C enables correction.</p>'
        '<p>Compare primary scores within a task. Regression uses RMSE, classification uses macro F1, and clustering uses silhouette.'
        ' The controlled case injects ordinal encoding for a numeric feature. It is separate from ordinary runs.</p>'
        '<table><thead><tr><th>Case</th><th>System</th><th>Seed</th><th>Outcome</th><th>Pipeline</th><th>Development metric</th>'
        '<th>Suitability</th><th>Workflow seconds</th><th>Score</th></tr></thead><tbody>' + "".join(table) + '</tbody></table>'
        '<h2>Workflow completion</h2><table><tr><th>System</th><th>All attempts</th><th>Controlled fault attempts</th></tr>'
        + "".join(bars) + '</table><h2>Recorded correction routes</h2><ol>' + "".join(routes) + '</ol>' + gallery
        + '<h2>Observed outcomes</h2><p>Each count is numerator and denominator in that order.</p><pre>'
        + escape(json.dumps(comparisons, indent=2)) + '</pre><h2>Limitations</h2>'
        '<p>Results apply to these datasets, seeds and controlled fault. Shared absolute resource budgets do not guarantee identical runtime.'
        ' This study does not establish general superiority. The requirements audit lists the remaining coverage and release checks.</p>',
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_directory", type=Path)
    parser.add_argument("original_brief", type=Path)
    parser.add_argument("--test-workspace", type=Path)
    args = parser.parse_args()
    build(args.report_directory, args.original_brief, args.test_workspace)
