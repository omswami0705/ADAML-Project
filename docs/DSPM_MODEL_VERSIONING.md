# DSPM model versions

Every training run saves a distinct model UUID with dataset and feature schema versions, random seed, fitted hyperparameters, library versions, training label counts, readiness and artifact hash. Older versions remain available. No run automatically replaces the active model. A compatible model with independently reviewed evaluation can be activated explicitly using the CLI or local API. Activation is prohibited for experimental versions.

Only load models created and stored in the trusted local workspace. Integrity hashes detect changed model files relative to their local metadata. Keep the registry private and do not copy untrusted serialized models or metadata into it.
