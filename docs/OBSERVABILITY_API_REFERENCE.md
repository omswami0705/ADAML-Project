# Observability API

Use `GET /api/inspection/runs` to list workflows. Read `/api/inspection/runs/{run_id}/snapshot` for the inspectable view or request a single section such as `/communications`, `/data-flow`, `/state/history`, `/decisions`, or `/training`. Read `/events?after=0&limit=100` for a sequence page. Optional filters accept event kind and agent ID.

Per-agent routes display attempts. Artifact routes accept only registered IDs within the current run. `/replay` pages recorded events and `/faculty` generates the HTML report and chart artifacts. Use `/ws?inspection_run_id=<uuid>&after=<sequence>` to replay and then follow observations. At a pause or terminal state the server sends a separate status message.
