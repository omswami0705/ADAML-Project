# Workflow API

Start with `POST /api/workflows/start`. Supply a prompt and optionally a problem type, target, dataset UUID, `search`, or an explicitly chosen DSPM model UUID. Experimental DSPM versions also require `allow_experimental_dspm: true`.

Read status at `GET /api/workflows/{run_id}`; inspect `/state`, `/interactions`, `/agents`, `/events`, `/artifacts`, `/graph`, and `/inspector`. Post decisions to `/interactions/{interaction_id}/respond` with an `approved` flag and the required typed fields. `POST /resume`, `/retry` and `/cancel` apply to the corresponding run state. Subscribe at `/ws?workflow_run_id=<uuid>` for activity until the run pauses or ends.
