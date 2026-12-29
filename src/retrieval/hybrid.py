from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.data.normalize import DocumentRecord

_TOK_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOK_RE.findall((text or "").lower())


def _doc_text(doc: DocumentRecord) -> str:
    return f"{doc.title}. " + " ".join(s.text for s in doc.sentences)


class DenseEncoder:
    """Shared CPU sentence-transformers encoder for retrieval and path relevance."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")
        self.dim = int(self.model.get_embedding_dimension())

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)


def rank_documents_bm25(question: str, docs: list[DocumentRecord]) -> list[tuple[str, float]]:
    if not docs:
        return []
    corpus = [_tokenize(_doc_text(d)) or ["empty"] for d in docs]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(_tokenize(question) or ["empty"])
    pairs = [(d.doc_id, float(sc)) for d, sc in zip(docs, scores)]
    pairs.sort(key=lambda x: (-x[1], x[0]))
    return pairs


def rank_documents_dense(
    question: str,
    docs: list[DocumentRecord],
    encoder: DenseEncoder,
) -> list[tuple[str, float]]:
    if not docs:
        return []
    q_vec = encoder.encode([question])[0]
    d_vecs = encoder.encode([_doc_text(d) for d in docs])
    scores = d_vecs @ q_vec
    pairs = [(d.doc_id, float(sc)) for d, sc in zip(docs, scores)]
    pairs.sort(key=lambda x: (-x[1], x[0]))
    return pairs


def rank_documents_hybrid(
    question: str,
    docs: list[DocumentRecord],
    encoder: DenseEncoder,
    rrf_k: int = 60,
) -> list[tuple[str, float]]:
    bm25_ranked = rank_documents_bm25(question, docs)
    dense_ranked = rank_documents_dense(question, docs, encoder)
    scores: dict[str, float] = {d.doc_id: 0.0 for d in docs}
    for rank, (did, _) in enumerate(bm25_ranked, start=1):
        scores[did] += 1.0 / (rrf_k + rank)
    for rank, (did, _) in enumerate(dense_ranked, start=1):
        scores[did] += 1.0 / (rrf_k + rank)
    pairs = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return pairs


def rank_sentences_all(
    question: str,
    sentences: list[tuple[str, str]],
    encoder: DenseEncoder,
    rrf_k: int = 60,
) -> dict[str, Any]:
    """
    Rank (sent_id, formatted_text) pairs with BM25, Dense, and Hybrid RRF in one pass.
    Also returns q_vec and dense score lookup for reuse by KG2RAG / path ranking.
    """
    if not sentences:
        return {"bm25": [], "dense": [], "hybrid": [], "dense_scores": {}, "q_vec": None}

    sids = [sid for sid, _ in sentences]
    texts = [txt for _, txt in sentences]

    corpus = [_tokenize(t) or ["empty"] for t in texts]
    bm25_scores = BM25Okapi(corpus).get_scores(_tokenize(question) or ["empty"])
    bm25_ranked = sorted(
        [(sid, float(sc)) for sid, sc in zip(sids, bm25_scores)],
        key=lambda x: (-x[1], x[0]),
    )

    q_vec = encoder.encode([question])[0]
    s_vecs = encoder.encode(texts)
    dense_arr = (s_vecs @ q_vec).tolist()
    dense_scores = {sid: float(sc) for sid, sc in zip(sids, dense_arr)}
    dense_ranked = sorted(dense_scores.items(), key=lambda x: (-x[1], x[0]))

    rrf: dict[str, float] = {sid: 0.0 for sid in sids}
    for rank, (sid, _) in enumerate(bm25_ranked, start=1):
        rrf[sid] += 1.0 / (rrf_k + rank)
    for rank, (sid, _) in enumerate(dense_ranked, start=1):
        rrf[sid] += 1.0 / (rrf_k + rank)
    hybrid_ranked = sorted(rrf.items(), key=lambda x: (-x[1], x[0]))

    return {
        "bm25": [sid for sid, _ in bm25_ranked],
        "dense": [sid for sid, _ in dense_ranked],
        "hybrid": [sid for sid, _ in hybrid_ranked],
        "dense_scores": dense_scores,
        "q_vec": q_vec,
    }