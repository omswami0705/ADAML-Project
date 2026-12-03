# Ollama configuration

Start the installed Ollama service on Windows, then run `ollama list`. Verify the exact installed tags `qwen3:1.7b`, `qwen2.5-coder:3b` and `nomic-embed-text:latest`. ADAML will report when an approved tag is missing. The service accepts a loopback HTTP origin only.

Set `ADAML_OLLAMA_HOST`, `ADAML_OLLAMA_TIMEOUT_SECONDS`, `ADAML_LLM_CONTEXT_TOKENS` and `ADAML_LLM_OUTPUT_TOKENS` in the root `.env`. Port 11434 is the default. For CPU inference set `cpu: true` in a generation request. If a model is busy, check `ollama ps` and wait for it to unload.
