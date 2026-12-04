# Observed agent communication

A consumer stage records configured shared-state fields present in its input and links them to the execution that wrote them. The ledger records both agents, both execution IDs, the shared field and the producer's local output reference. It records state handoffs, with no simulated conversation. Older runs remain readable and can lack field-level events.
