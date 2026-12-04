# Project generation architecture

The generation service reads a completed workflow and its training run, stages a standalone package, writes a manifest, verifies the ZIP, then publishes the directory. The workflow API scopes artifacts by run and export UUIDs.
