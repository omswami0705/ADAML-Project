"""Report the three approved models using Ollama's read-only local inventory endpoint."""
import json
from urllib.request import urlopen

PERMITTED_MODELS = ("qwen3:1.7b", "qwen2.5-coder:3b", "nomic-embed-text:latest")


def main() -> int:
    try:
        with urlopen("http://127.0.0.1:11434/api/tags", timeout=4) as response:
            installed = {entry["name"] for entry in json.load(response)["models"]}
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Ollama inventory unavailable: {error}")
        return 1

    for model in PERMITTED_MODELS:
        print(f"{model}: {'installed' if model in installed else 'missing'}")
    return int(not set(PERMITTED_MODELS).issubset(installed))


if __name__ == "__main__":
    raise SystemExit(main())
