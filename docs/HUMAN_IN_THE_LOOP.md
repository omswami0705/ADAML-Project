# Human decisions

A workflow pause identifies its stage and asks for a typed decision. Approve requirements by supplying a confirmed problem type and target where known. Supply a managed upload UUID, request provider search, choose a shortlisted candidate after reviewing license terms, or explicitly approve a synthetic dataset. The data engineering and training stages also require approval.

Post the decision to the pending interaction UUID. Stale interaction IDs are rejected. A rejection cancels the workflow. Requirements currently support initial confirmation and correction at the dataset target gate. Revising an already completed project requires a new workflow.
