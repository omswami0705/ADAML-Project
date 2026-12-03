# Workflow recovery

Retry resumes the failing stage using its persisted inputs. The workflow allows two retries and creates distinct training attempt IDs. A reported unsupported task is a workflow failure and requires a supported requirement before useful training can continue. Cancel closes the active graph coroutine and asks the training worker to stop when applicable.

Provider availability, dataset validation, artifact errors and compute conflicts are recorded. In-flight jobs can leave preliminary files that are not completed results.
