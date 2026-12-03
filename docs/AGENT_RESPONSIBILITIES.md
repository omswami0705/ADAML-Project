# Agent responsibilities

| Agent | Responsibility | Main service |
| --- | --- | --- |
| Requirement analysis | Extract and confirm tabular problem and target | Qwen 3 when needed, deterministic validation |
| Resource analysis | Measure RAM, CPU and storage | psutil |
| Dataset | Validate upload, search providers, shortlist, acquire, or generate approved synthetic data | Dataset Engine, local Nomic and DSPM |
| Data engineering | Profile CSV and prepare a fold-local preprocessing plan | pandas and ML engine |
| Model selection | Recommend bounded CPU candidates | ML registry |
| Training | Train and compare candidates inside the existing worker | ML RunManager |
| Evaluation | Read actual holdout or clustering metrics and supported prediction capabilities | ML artifacts |
| Development | Write a reproducible specification and validated initial preview | Jinja2 and AST, optional Qwen Coder |

Actual preprocessing is fitted inside the existing ML training pipelines. Development output stays in the local run workspace.
