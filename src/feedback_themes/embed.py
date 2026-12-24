"""Sentence embeddings computed locally (no API calls) with fastembed's small English model.

Embeddings are cached in data/embeddings.npz, keyed by a hash of each text, so they are
computed once.
"""

import hashlib
from pathlib import Path

import numpy as np

from feedback_themes.data import ROOT

MODEL = "BAAI/bge-small-en-v1.5"      # 384 dimensions, ~130 MB, runs on a laptop CPU
CACHE = ROOT / "data" / "embeddings.npz"


def _key(text: str) -> str:
    return hashlib.sha256(f"{MODEL}\n{text}".encode()).hexdigest()[:16]


def embed(texts: list[str], cache: Path = CACHE) -> np.ndarray:
    """Unit-length vectors, one row per text."""
    stored = dict(np.load(cache)) if cache.exists() else {}
    todo = [t for t in dict.fromkeys(texts) if _key(t) not in stored]
    if todo:
        from fastembed import TextEmbedding

        model = TextEmbedding(MODEL)
        for t, v in zip(todo, model.embed(todo, batch_size=64)):
            stored[_key(t)] = np.asarray(v, dtype=np.float32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **stored)
    vectors = np.stack([stored[_key(t)] for t in texts])
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
