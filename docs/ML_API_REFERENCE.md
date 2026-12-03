# Local ML API

The Windows launcher starts FastAPI on `127.0.0.1:8765` by default. Use `python -m backend.app.main` to start only the service. The interactive API schema is available at `/docs` on the same loopback host. Requests are local-only and restricted to the configured workspace's `datasets/` directory. Absolute paths, traversal and symlink escapes are rejected.

| Method | Route | Response |
| --- | --- | --- |
| POST | /api/ml/validate | Validity, task detection, errors, warnings and recommendations |
| POST | /api/ml/profile | Bounded profile and preview |
| POST | /api/ml/recommend-models | Candidate records with parameters and rationale |
| POST | /api/ml/train | HTTP 202 with run UUID and initial status |
| GET | /api/ml/runs/{run_id} | Current status and optional error |
| GET | /api/ml/runs/{run_id}/results | Winner, evaluation, report objects and artifact names |
| POST | /api/ml/runs/{run_id}/cancel | HTTP 202 when cancellation is requested |

```powershell
$base = 'http://127.0.0.1:8765'
$body = @{
    dataset = 'datasets/flowers.csv'
    target = 'species'
    problem_type = 'multiclass_classification'
} | ConvertTo-Json
$run = Invoke-RestMethod "$base/api/ml/train" -Method Post -ContentType 'application/json' -Body $body
Invoke-RestMethod "$base/api/ml/runs/$($run.run_id)"
# Once status is complete:
Invoke-RestMethod "$base/api/ml/runs/$($run.run_id)/results"
```

Use `ws://127.0.0.1:8765/ws?run_id=<uuid>` to replay recorded progress and receive later events. The first message is the existing connection status event. ML subscribers receive `ml_progress` events followed by `ml_status` for the terminal state. Phase 1 clients can connect to `/ws` with no run ID.

Typical HTTP errors use a structured `detail` object with a code and message. HTTP 422 covers validation or malformed input, HTTP 404 covers missing datasets or runs, HTTP 409 covers a busy worker or unavailable results, and HTTP 403 covers a non-local request. Terminal states are complete, failed, cancelled and timed_out. Inspect failure traces and comparison reports locally when a run cannot select a valid model.
