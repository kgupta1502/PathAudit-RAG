from __future__ import annotations

from dataclasses import dataclass

from src.audit.nli_verifier import NLIScore, NLIVerifier
from src.extraction.provenance import EdgeRecord


@dataclass(frozen=True)
class EdgeAuditResult:
    edge_id: str
    p_entailment: float
    p_contradiction: float
    p_neutral: float
    r_score: float
    raw_token_len: int
    truncated: bool


def compute_edge_reliability(
    nli: NLIScore,
    rho: float = 0.5,
    eps: float = 1e-6,
) -> float:
    return max(eps, min(1.0, nli.p_entailment - rho * nli.p_contradiction))


def format_edge_premise(edge: EdgeRecord, use_doc_title: bool = True) -> str:
    if use_doc_title and edge.source_doc_title:
        return f"{edge.source_doc_title}: {edge.source_sentence}"
    return edge.source_sentence


def audit_edges(
    edges: list[EdgeRecord],
    verifier: NLIVerifier,
    rho: float = 0.5,
    eps: float = 1e-6,
    use_doc_title: bool = True,
) -> dict[str, EdgeAuditResult]:
    if not edges:
        return {}
    pairs = [(format_edge_premise(e, use_doc_title=use_doc_title), e.claim) for e in edges]
    scores = verifier.score_pairs(pairs)
    return {
        e.edge_id: EdgeAuditResult(
            edge_id=e.edge_id,
            p_entailment=sc.p_entailment,
            p_contradiction=sc.p_contradiction,
            p_neutral=sc.p_neutral,
            r_score=round(compute_edge_reliability(sc, rho=rho, eps=eps), 6),
            raw_token_len=sc.raw_token_len,
            truncated=sc.truncated,
        )
        for e, sc in zip(edges, scores)
    }