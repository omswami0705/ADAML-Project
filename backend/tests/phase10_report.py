"""Build the local Phase 10 report from real results and explicit test coverage notes."""
import argparse
from html import escape
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend-passed", type=int, required=True)
    parser.add_argument("--frontend-passed", type=int, required=True)
    args = parser.parse_args()
    report = Path("workspace/reports/phase10")
    report.mkdir(parents=True, exist_ok=True)

    def load(name):
        return json.loads((report / name).read_text(encoding="utf-8"))

    def save(name, data):
        (report / name).write_text(json.dumps(data, indent=2), encoding="utf-8")

    runs = {name.name.removesuffix("-desktop.json"): load(name.name)
            for name in sorted(report.glob("*-desktop.json"))}
    discovery = load("discovery_probe.json")
    contract = load("api_contract_report.json")
    audit = {"baseline": "4fe735a", "document": "../../../docs/INTEGRATION_AUDIT.md",
             "reviewed_openapi_operations": sum(len(operations) for operations in contract.values()),
             "verified_desktop_scenarios": list(runs)}
    security = {"tests": ["External Origin rejected by health route",
                          "Interaction UUID from another project rejected",
                          "Replay events carry the correct run ID"],
                "reviewed_controls": ["Loopback server", "Sandboxed isolated renderer", "Fixed IPC routes",
                                      "Native file path from preload", "Bounded upload", "Sanitized Markdown"],
                "limitation": "The local API relies on the loopback and origin boundary. Per-session authorization was not added."}
    known = [
        "Kaggle credentials were unavailable. OpenML completed discovery and download.",
        "The DSPM demonstration explicitly opted into an experimental local model.",
        "Discovery was initiated by a local API probe. Electron restored the pending selection, rendered SHAP, and completed the run.",
        "Requirements used explicit structured confirmation for the tested desktop tasks. Live multi-turn LLM token streaming remains unwired.",
        "Forced network interruption during a desktop training run and live restart during a model fit were not exercised.",
        "Settings describe backend configuration. Workspace, provider credentials and retention changes still require environment configuration.",
        "Memory pressure, full reconnect latency and standalone graph render durations were not benchmarked.",
    ]
    save("integration_audit.json", audit)
    save("integration_test_results.json", {"backend_passed": args.backend_passed, "frontend_passed": args.frontend_passed,
                                          "verified": ["TypeScript check", "Production build", "Desktop replay"]})
    save("end_to_end_test_results.json", {"runs": runs, "discovery": discovery})
    save("performance_report.json", {name: {"connected_startup_ms": run["startupMs"],
                                         "driver_elapsed_ms": run["elapsedMs"]} for name, run in runs.items()})
    save("security_validation_report.json", security)
    save("known_issues.json", known)

    def block(value):
        return "<pre>" + escape(json.dumps(value, indent=2)) + "</pre>"

    images = sorted(Path("workspace/screenshots/phase10").glob("*.png"))
    figures = "".join(f'<figure><img loading="lazy" src="../../screenshots/phase10/{escape(image.name)}" alt="{escape(image.stem)}">'
                      f"<figcaption>{escape(image.stem)}</figcaption></figure>" for image in images)
    rows = "".join(f"<h3>{escape(name)}</h3>{block(run)}" for name, run in runs.items())
    limitations = "".join(f"<li>{escape(issue)}</li>" for issue in known)
    first = discovery["candidates"][0]["dspm_prediction"]
    report_html = f"""<!doctype html><meta charset="utf-8"><title>ADAML Phase 10 integration report</title>
<style>body{{font:16px system-ui;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#23233b}}
img{{max-width:100%;height:auto}} pre{{padding:1rem;background:#f2f0f8;overflow:auto}} figure{{margin:1rem 0}}</style>
<h1>ADAML Phase 10 integration report</h1>
<p>Electron supervises a local FastAPI process. LangGraph checkpoints hold durable workflow state. Sequenced events refresh the desktop snapshot, while the same snapshot supplies historical and faculty views.</p>
<h2>Automated tests</h2><p>{args.backend_passed} backend and {args.frontend_passed} frontend tests passed. Backend tests verify restart, replay cursor, isolation and stale interactions. The desktop restored a pending provider selection after backend restart.</p>
<h2>Local training and execution evidence</h2>{rows}
<p>The recorded training runs include handoffs from dataset validation and preprocessing into training. Reports list observed handoff counts and retained artifacts.</p>
<h2>OpenML, Nomic and TreeSHAP</h2>{block({"run_id": discovery["run_id"], "providers": discovery["providers"], "score": first["displayed_suitability_score"], "raw_prediction": first["raw_prediction"], "shap_base": first["base_prediction"], "additivity_error": first["additivity_error"], "semantic_similarity": first["input_features"]["semantic_similarity"]})}
<h2>Windows screenshots and charts</h2>{figures}
<h2>Failures and limitations</h2><ul>{limitations}</ul>
<h2>Reproduction</h2><p>See the <a href="../../../docs/END_TO_END_TESTING.md">desktop test guide</a>. Launch using scripts/start.ps1 and open Faculty mode from a saved History entry.</p>
"""
    (report / "ADAML_Integration_Report.html").write_text(report_html, encoding="utf-8")


if __name__ == "__main__":
    main()
