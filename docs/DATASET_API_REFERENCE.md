# Dataset API

Use the default local base URL `http://127.0.0.1:8765`. The FastAPI OpenAPI UI is at `/docs`.

| Method | Path | Behavior |
| --- | --- | --- |
| POST | /api/datasets/upload | Raw CSV body with filename query parameter. Returns the managed record. |
| POST | /api/datasets/search | Accepts structured requirements and starts an asynchronous search. |
| GET | /api/datasets/search/{search_id} | Returns search job state and shortlist once finished. |
| GET | /api/datasets/runs/{run_id} | Returns dataset job state. |
| GET | /api/datasets/providers/status | Checks configured provider access. |
| GET | /api/datasets/local | Lists managed records with offset and limit. |
| GET | /api/datasets/{id}/metadata, /preview, /profile, /features | Returns the selected report from a managed dataset. |
| POST | /api/datasets/{id}/select | Selects a candidate UUID from a search and requires terms review. |
| POST | /api/datasets/{id}/download | Starts acquisition for the selected candidate. |
| POST | /api/datasets/{id}/validate | Validates task and target and optionally confirms a managed dataset. |
| POST | /api/datasets/synthetic | Generates a dataset with explicit approval and typed settings. |
| DELETE | /api/datasets/{id} | Removes only a managed dataset and its known reports. |

```powershell
$base = 'http://127.0.0.1:8765/api/datasets'
$dataset = Invoke-RestMethod "$base/upload?filename=iris.csv" -Method Post -ContentType 'text/csv' -InFile 'workspace/datasets/iris.csv'
Invoke-RestMethod "$base/$($dataset.id)/preview"
$settings = @{approved=$true; requirements=@{problem_type='multiclass_classification'; target='target'}} | ConvertTo-Json
Invoke-RestMethod "$base/$($dataset.id)/validate" -Method Post -ContentType 'application/json' -Body $settings
```

For discovery, submit a JSON body with `problem_statement`, optional `problem_type`, `target`, `domain`, and `expected_features`. `refresh: true` skips search reuse. From a completed shortlist, send `{"search_id":"...","license_reviewed":true}` to the candidate's select endpoint. Send `{"search_id":"..."}` to download and poll its run. An archive with multiple CSVs returns choices in the failed job's `files` field and can be requested again with an explicit `member` value.

Subscribe to `ws://127.0.0.1:8765/ws?dataset_run_id=<uuid>` for recorded and ongoing dataset activity. Messages contain type, run UUID, timestamp, dataset UUID where applicable, and a status message. Download progress includes bytes received and total when known. Managed record confirmation uses the acquired UUID, which is distinct from the candidate UUID.
