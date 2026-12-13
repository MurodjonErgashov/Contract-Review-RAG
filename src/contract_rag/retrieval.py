"""Hybrid search inside one contract: BM25 (words) + embeddings (meaning), fused, then reranked."""
import math
import re
import threading
from collections import Counter
from functools import lru_cache

import numpy as np

from . import config


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Classic keyword ranking: rare words count more, long chunks are penalised."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.tf = [Counter(tokens(d)) for d in docs]
        self.length = [sum(tf.values()) for tf in self.tf]
        self.average = sum(self.length) / max(len(docs), 1) or 1
        df = Counter(word for tf in self.tf for word in tf)
        self.idf = {w: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query):
        words = set(tokens(query))
        out = []
        for tf, length in zip(self.tf, self.length):
            norm = self.k1 * (1 - self.b + self.b * length / self.average)
            out.append(sum(self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in words if w in tf))
        return np.array(out)


def rrf(rankings, k=60):
    """Reciprocal rank fusion: merge ranked lists without comparing their raw scores."""
    score = Counter()
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            score[item] += 1 / (k + rank + 1)
    return [item for item, _ in score.most_common()]


# The models are shared and not safe to call from several threads (clause extraction uses a pool).
MODEL_LOCK = threading.RLock()


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBEDDER, device=device())


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANKER, device=device())


def embed(texts):
    with MODEL_LOCK:
        return embedder().encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)


class Index:
    """The search index of one contract."""

    def __init__(self, chunks, headers=None, mode="hybrid", rerank=None):
        headers = config.USE_HEADERS if headers is None else headers
        self.chunks, self.mode = chunks, mode
        self.rerank = config.USE_RERANKER if rerank is None else rerank
        self.docs = [f"{c.header}\n{c.text}" if headers else c.text for c in chunks]
        self.bm25 = BM25(self.docs) if mode != "dense" else None
        self.vectors = embed(self.docs) if mode != "bm25" and chunks else None

    def search(self, query, k=None, front=False):
        """Best k chunks. front=True guarantees the opening chunk is among them."""
        k = k or config.TOP_K
        if not self.chunks:
            return []
        rankings = []
        if self.bm25:
            scores = self.bm25.scores(query)
            rankings.append([int(i) for i in np.argsort(-scores)[:config.CANDIDATES] if scores[i] > 0])
        if self.vectors is not None:
            rankings.append([int(i) for i in np.argsort(-(self.vectors @ embed([query])[0]))[:config.CANDIDATES]])
        found = rrf(rankings)[:config.CANDIDATES]
        if self.rerank and found:
            with MODEL_LOCK:
                scores = reranker().predict([(query, self.docs[i]) for i in found], show_progress_bar=False)
            found = [found[i] for i in np.argsort(-scores)]
        if front:
            found = [0] + [i for i in found if i != 0]
        return [self.chunks[i] for i in found[:k]]
