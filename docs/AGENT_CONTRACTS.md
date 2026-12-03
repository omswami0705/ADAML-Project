# Agent contracts

The running Phase 7 graph uses the typed Run, Input, Interaction, Answer and AgentResult contracts. Its registry lists the input and output keys for each of the eight concrete stages. The earlier generic agent contract remains available. See [workflow architecture](MULTI_AGENT_ARCHITECTURE.md) and [shared state](SHARED_PROJECT_STATE.md).

The orchestrator accepts a ProjectState and returns updated state. Its resume interface takes a run UUID and user answers. Future conditional routing pauses for requirement clarification or dataset selection. Specialized agents use the generic Agent protocol and receive AgentContext with run identity, input source, and output destination.

| Agent | Input | Output |
| --- | --- | --- |
| Requirement Analysis | Prompt and answers | Structured requirements and outstanding questions |
| Resource Analysis | Workspace path | CPU threads, available RAM and storage, GPU names, training limits |
| Dataset | Requirements, resource budget, optional uploaded reference | Selected dataset, ranked candidates, validation issues |
| Data Engineering | Dataset and requirements | Prepared data and EDA report paths |
| Model Selection | Requirements, prepared data, hardware limits | Candidate models and parameter sets |
| Training | Prepared data, candidates, hardware limits | Named trained model artifacts |
| Evaluation | Requirements, prepared data, trained artifacts | Metrics, recommended model, visualization paths |
| Development | Project state, training and evaluation results | Export directory |

TraceSink accepts typed execution events and snapshots. Events record agent identity, timestamp, operation, tool and result, decision summary, source and destination, duration, warnings, and errors when applicable. Typed snapshots use input.json, tool_calls.json, output.json, and shared_state.json.
