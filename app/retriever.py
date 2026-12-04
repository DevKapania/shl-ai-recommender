"""Hybrid retrieval over the catalog: BM25 (lexical) + dense embeddings, fused with RRF.

Why hybrid: catalog names are full of exact tokens ("SQL", ".NET", "OPQ32r") that BM25
matches perfectly, while intent-style queries ("re-skill a sales org") need semantic
matching. Reciprocal Rank Fusion combines both without score calibration.

The corpus is ~400 items, so dense search is a brute-force cosine over a numpy matrix;
a vector DB (FAISS/Chroma) would add a dependency without any speed-up at this size.
"""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from app import config
from app.catalog import get_catalog
from app.models import CatalogItem

log = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9+#.]+")
_STOP = {"the", "a", "an", "and", "or", "of", "for", "to", "in", "on", "with", "is", "are", "test"}


def tokenize(text: str) -> list[str]:
    return [t.strip(".") for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP and t.strip(".")]


@dataclass
class Filters:
    """Hard constraints extracted from the conversation. All optional."""

    max_duration: int | None = None
    job_level: str | None = None
    language: str | None = None
    remote_only: bool = False
    exclude_ids: set[str] = field(default_factory=set)

    def accept(self, item: CatalogItem) -> bool:
        if item.id in self.exclude_ids:
            return False
        # Items without a listed duration (mostly reports) are kept: they add no test time.
        if self.max_duration and item.duration_min and item.duration_min > self.max_duration:
            return False
        if self.job_level and item.job_levels and not any(
            self.job_level.lower() in lvl.lower() for lvl in item.job_levels
        ):
            return False
        if self.language and item.languages and not any(
            self.language.lower() in lang.lower() for lang in item.languages
        ):
            return False
        return not (self.remote_only and not item.remote)


class HybridRetriever:
    def __init__(self, items: list[CatalogItem] | None = None, use_embeddings: bool | None = None):
        self.items = items if items is not None else get_catalog()
        self.by_id = {it.id: it for it in self.items}
        self._bm25 = BM25Okapi([tokenize(it.search_text()) for it in self.items])
        use = config.LLM_ENABLED if use_embeddings is None else use_embeddings
        self._emb: np.ndarray | None = self._load_embeddings() if use else None

    # ---------- dense ----------
    def _embed(self, texts: list[str]) -> np.ndarray:
        from openai import OpenAI

        client = OpenAI(api_key=config.OPENAI_API_KEY)
        out = []
        for i in range(0, len(texts), 128):
            resp = client.embeddings.create(model=config.EMBEDDING_MODEL, input=texts[i : i + 128])
            out.extend(d.embedding for d in resp.data)
        arr = np.asarray(out, dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)

    def _load_embeddings(self) -> np.ndarray | None:
        texts = [it.search_text() for it in self.items]
        digest = hashlib.sha1(("\n".join(texts) + config.EMBEDDING_MODEL).encode()).hexdigest()[:12]
        path = config.CACHE_DIR / f"emb_{digest}.npy"
        if path.exists():
            return np.load(path)
        try:
            emb = self._embed(texts)
        except Exception as exc:  # network / auth problems -> degrade to BM25 only
            log.warning("Embedding failed, falling back to BM25 only: %s", exc)
            return None
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
        return emb

    # ---------- search ----------
    def _bm25_rank(self, query: str) -> list[int]:
        scores = self._bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(-scores) if scores[i] > 0]

    def _dense_rank(self, query: str) -> list[int]:
        if self._emb is None:
            return []
        try:
            q = self._embed([query])[0]
        except Exception as exc:
            log.warning("Query embedding failed: %s", exc)
            return []
        return [int(i) for i in np.argsort(-(self._emb @ q))]

    def search(self, query: str, k: int = config.CANDIDATES_PER_QUERY, filters: Filters | None = None) -> list[CatalogItem]:
        return self.search_many([query], k=k, filters=filters)

    def search_many(
        self, queries: list[str], k: int = config.MAX_CANDIDATES, filters: Filters | None = None
    ) -> list[CatalogItem]:
        """RRF over (BM25, dense) x every query; then apply hard filters."""
        filters = filters or Filters()
        fused: dict[int, float] = {}
        for q in filter(None, (q.strip() for q in queries)):
            for ranking in (self._bm25_rank(q), self._dense_rank(q)):
                for rank, idx in enumerate(ranking[:100]):
                    fused[idx] = fused.get(idx, 0.0) + 1.0 / (config.RRF_K + rank + 1)
        ordered = sorted(fused, key=fused.get, reverse=True)
        return [self.items[i] for i in ordered if filters.accept(self.items[i])][:k]

    def find_by_name(self, name: str) -> CatalogItem | None:
        name_l = name.lower().strip()
        for it in self.items:
            if it.name.lower() == name_l:
                return it
        hits = self.search(name, k=1)
        return hits[0] if hits else None
