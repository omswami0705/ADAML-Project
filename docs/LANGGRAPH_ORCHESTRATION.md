# LangGraph orchestration

The graph starts at requirement analysis, then advances through resources, dataset, engineering, selection, training, evaluation and development. A stage can route to a dedicated human node. LangGraph interrupts there and resumes after a typed answer. Failed stages route to a recovery interrupt until the retry budget is exhausted.

Workflow statuses and checkpoints are separate from the training worker's status. Graph execution runs in a background task and holds a bounded recursion limit. The Mermaid source comes from the compiled graph and is available via the workflow API.
