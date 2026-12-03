# Workflow shared state

The versioned Run contract stores project and run UUIDs, the typed request, status, last agent execution summaries, the next stage, pending interaction and response history. Agent results propose structured updates consumed by downstream stages. Stage output files preserve the producer's evidence. Checkpoints retain dataset and training references and a compact shortlist. Feature calculations and original provider metadata remain in files.
