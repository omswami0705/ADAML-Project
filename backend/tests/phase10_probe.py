"""Collect OpenAPI and genuine dataset discovery evidence from a running local ADAML instance."""
import argparse
import json
from pathlib import Path
from time import monotonic, sleep

import httpx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    report = Path("workspace/reports/phase10")
    report.mkdir(parents=True, exist_ok=True)

    def save(filename, result):
        (report / filename).write_text(json.dumps(result, indent=2), encoding="utf-8")

    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=15, trust_env=False) as client:
        def request(method, route, **kwargs):
            response = client.request(method, route, **kwargs)
            response.raise_for_status()
            return response.json()

        api = request("GET", "/openapi.json")
        save("api_contract_report.json", {path: {
            method: {name: contract[name] for name in ("operationId", "parameters", "requestBody", "responses") if name in contract}
            for method, contract in methods.items()
        } for path, methods in api["paths"].items()})
        availability = request("GET", "/api/health/dependencies")
        models = availability["dspm_models"]
        experimental = next((model for model in models if model["readiness"] != "reviewed_evaluation"), None)
        payload = {"prompt": "Classify Iris flower species from petal and sepal measurements.",
                   "problem_type": "multiclass_classification", "use_llm": False, "search": True}
        if experimental:
            payload.update(dspm_model_id=experimental["model_id"], allow_experimental_dspm=True)
        start = request("POST", "/api/workflows/start", json=payload)
        run = start["run_id"]
        started = monotonic()
        while monotonic() - started < 150:
            if request("GET", f"/api/workflows/{run}")["status"] not in {"created", "running"}:
                break
            sleep(0.7)
        snapshot = request("GET", f"/api/inspection/runs/{run}/snapshot")
        evidence = snapshot.get("dspm") or {}
        result = {"run_id": run, "status": snapshot["overview"]["status"], "error": snapshot["overview"].get("error"),
                  "seconds": monotonic() - started, "ollama_available": availability["ollama"]["available"],
                  "providers": evidence.get("providers", availability["providers"]), "method": evidence.get("dspm_method"),
                  "candidates": [{name: row.get(name) for name in ("id", "metadata", "ranking_score", "dspm_prediction",
                                 "preliminary_baseline", "feature_values")} for row in evidence.get("candidates", [])]}
        save("discovery_probe.json", result)
        print(json.dumps({key: value for key, value in result.items() if key != "candidates"}))
        print("Candidates:", len(result["candidates"]))


if __name__ == "__main__":
    main()
