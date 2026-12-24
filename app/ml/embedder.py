"""Lightweight deterministic 384-dim semantic embedder for pgvector retrieval.

Uses signed feature hashing over word unigrams, word bigrams, and character
n-grams, followed by L2 normalization. Zero external model downloads, sub-ms
latency, and identical vectors across machines and CI runs.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from app.config import settings

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _feature_bucket(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, "little")
    index = raw % dim
    sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
    return index, sign


class Embedder:
    """Deterministic dense vector encoder compatible with pgvector cosine distance."""

    def __init__(self, dim: int | None = None) -> None:
        self.dim = dim or settings.embedding_dim

    def _extract_features(self, text: str) -> Counter[str]:
        normalized = text.lower().strip()
        tokens = _TOKEN_RE.findall(normalized)
        counts: Counter[str] = Counter()

        # Word unigrams (highest weight)
        for tok in tokens:
            counts[f"w1:{tok}"] += 3

        # Word bigrams (phrase structure)
        for a, b in zip(tokens, tokens[1:]):
            counts[f"w2:{a}_{b}"] += 2

        # Character 4-grams (morphological / typo resilience)
        compact = f" {normalized} "
        for i in range(max(0, len(compact) - 3)):
            gram = compact[i : i + 4]
            if gram.strip():
                counts[f"c4:{gram}"] += 1

        return counts

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        features = self._extract_features(text)
        for feat, count in features.items():
            idx, sign = _feature_bucket(feat, self.dim)
            vec[idx] += sign * (1.0 + math.log(count))

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]
