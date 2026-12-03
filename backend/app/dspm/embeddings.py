"""Embed retrieval text with the installed local Nomic model and cache measured vectors."""
import hashlib
from pathlib import Path
from time import monotonic, sleep

import httpx
import numpy as np
from ollama import Client, ResponseError

from ..dataset_engine.storage import Cache
from .schemas import MODEL

CONVENTION = "nomic-search-prefix-v1"


def cosine(left, right):
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Embedding vectors must be finite and have equal nonzero dimensions.")
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if not denominator:
        raise ValueError("Cosine similarity requires two nonzero vectors.")
    return float(np.clip(np.dot(a, b) / denominator, -1, 1))


class Embeddings:
    def __init__(self, root: Path, client=None, keep_alive="30s"):
        self.cache = Cache(root.resolve() / "embeddings.sqlite3", 0)
        self.client = client if client is not None else Client(host="http://127.0.0.1:11434", timeout=30, trust_env=False)
        self.keep_alive = keep_alive
        self.identity = None
        self.available = False
        self.error = None
        self.stats = {"generated": 0, "cached": 0, "unavailable": 0, "errors": []}
        try:
            installed = next((row for row in self.client.list().models if row.model == MODEL), None)
            if not installed or not installed.digest:
                self.error = "Approved local Nomic model is not installed."
            else:
                self.identity = installed.digest
                self.cache.put("model", MODEL, {"digest": self.identity})
                self.available = True
        except (httpx.HTTPError, ResponseError, ConnectionError):
            self.error = "The local Ollama server is unavailable."
        if not self.identity and (cached := self.cache.get("model", MODEL)):
            self.identity = cached["digest"]

    def encode(self, texts):
        ordered = list(dict.fromkeys(text for text in texts if text and text.strip()))
        results, missing = {}, []
        for text in ordered:
            key = self.key(text)
            row = self.cache.get("vector", key) if key else None
            if row:
                results[text] = row
                self.stats["cached"] += 1
            else:
                missing.append(text)
        if self.available:
            for start in range(0, len(missing), 16):
                batch = missing[start:start + 16]
                generated = self.generate(batch)
                if generated is None:
                    # Stop after a persistent failure to keep offline preparation bounded.
                    break
                results.update(zip(batch, generated))
        self.stats["unavailable"] += len(ordered) - len(results)
        return results

    def key(self, text):
        if self.identity:
            return hashlib.sha256(f"{MODEL}:{self.identity}:{CONVENTION}:{text}".encode()).hexdigest()
        return None

    def generate(self, batch):
        started = monotonic()
        failure = None
        for attempt in range(2):
            try:
                response = self.client.embed(MODEL, input=batch, truncate=False, keep_alive=self.keep_alive)
                if len(response.embeddings) != len(batch):
                    raise ValueError("Ollama returned an unexpected embedding count.")
                rows = []
                for text, vector in zip(batch, response.embeddings):
                    cosine(vector, vector)
                    rows.append({"text": text, "model": MODEL, "digest": self.identity, "dimensions": len(vector),
                                 "vector": vector, "generation_batch_seconds": monotonic() - started})
                for row in rows:
                    self.cache.put("vector", self.key(row["text"]), row)
                self.stats["generated"] += len(rows)
                return rows
            except (httpx.HTTPError, ResponseError, ValueError, ConnectionError) as error:
                failure = type(error).__name__
                if attempt == 0:
                    sleep(0.3)
        self.stats["errors"].append(failure)
        return None


def embedding_text(problem=None, metadata=None):
    if problem is not None:
        req = problem.requirements
        return f"search_query: {req.problem_statement} Target: {req.target or 'none'}. Inputs: {', '.join(req.expected_features)}."[:3500]
    return f"search_document: {metadata.name}. {metadata.description or ''} Target: {metadata.target_column or 'unknown'}. Columns: {', '.join(metadata.feature_names[:40])}."[:3500]


def components(problem=None, metadata=None):
    if problem is not None:
        req = problem.requirements
        values = {"target": req.target, "features": ", ".join(req.expected_features)}
        prefix = "search_query"
    else:
        values = {"description": metadata.description, "target": metadata.target_column,
                  "features": ", ".join(metadata.feature_names[:40])}
        prefix = "search_document"
    return {key: f"{prefix}: {value}"[:3500] for key, value in values.items() if value}
