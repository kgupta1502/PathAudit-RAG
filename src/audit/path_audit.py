from __future__ import annotations

import math
from dataclasses import dataclass

from src.audit.edge_audit import EdgeAuditResult, format_edge_premise
from src.audit.nli_verifier import NLIVerifier
from src.extraction.provenance import EdgeRecord, verbalize_relation
from src.graph.path_search import CandidatePath
from src.retrieval.hybrid import DenseEncoder


def _traversal_endpoints(edges: list[EdgeRecord], dirs: list[str]) -> tuple[str, str]:
    start = edges[0].subject if dirs[0] == "fwd" else edges[0].object
    end = edges[-1].object if dirs[-1] == "fwd" else edges[-1].subject
    return start, end


def build_composed_hypothesis(
    edges: list[EdgeRecord],
    directions: list[str] | None = None,
    mask_bridges: bool = True,
) -> str:
    """Direction-faithful composed path hypothesis for fwd/rev edge chains."""
    if not edges:
        return ""
    dirs = list(directions) if directions is not None else ["fwd"] * len(edges)
    if len(edges) == 1:
        e = edges[0]
        return f"{e.subject} {verbalize_relation(e.relation)} {e.object}."
    if not mask_bridges:
        clauses = [f"{e.subject} {verbalize_relation(e.relation)} {e.object}" for e in edges]
        return ", and ".join(clauses) + "."

    vrs = [verbalize_relation(e.relation) for e in edges]
    start, end = _traversal_endpoints(edges, dirs)

    if len(edges) == 2:
        d0, d1 = dirs[0], dirs[1]
        if d0 == "fwd" and d1 == "fwd":
            return f"{start} {vrs[0]} an entity that {vrs[1]} {end}."
        if d0 == "rev" and d1 == "fwd":
            return f"An entity that {vrs[0]} {start} {vrs[1]} {end}."
        if d0 == "fwd" and d1 == "rev":
            return f"{start} {vrs[0]} an entity, and {end} {vrs[1]} that same entity."
        return f"{end} {vrs[1]} an entity that {vrs[0]} {start}."

    # Exact variable-bound representation for 3–4 hop mixed-direction paths
    node_vars = [start] + [f"entity X{i}" for i in range(1, len(edges))] + [end]
    clauses = []
    for i, d in enumerate(dirs):
        if d == "fwd":
            clauses.append(f"{node_vars[i]} {vrs[i]} {node_vars[i + 1]}")
        else:
            clauses.append(f"{node_vars[i + 1]} {vrs[i]} {node_vars[i]}")
    return ", and ".join(clauses) + "."


def assemble_path_evidence(
    edges: list[EdgeRecord],
    use_doc_title: bool = True,
) -> tuple[str, list[str], bool]:
    """Concatenate unique source sentences (optionally title-prefixed) in traversal order."""
    ordered_ids: list[str] = []
    ordered_texts: list[str] = []
    seen: set[str] = set()
    deduped = False
    for e in edges:
        if e.source_sent_id in seen:
            deduped = True
            continue
        seen.add(e.source_sent_id)
        ordered_ids.append(e.source_sent_id)
        ordered_texts.append(format_edge_premise(e, use_doc_title=use_doc_title))
    return " ".join(ordered_texts), ordered_ids, deduped


@dataclass(frozen=True)
class PathAuditResult:
    path_id: str
    n_hops: int
    directions: list[str]
    all_forward: bool
    evidence_sent_ids: list[str]
    deduped_sentences: bool
    composed_hypothesis: str
    named_hypothesis: str
    g_path_entailment: float
    p_path_contradiction: float
    p_path_neutral: float
    path_raw_token_len: int
    path_truncated: bool
    edge_r_scores: list[float]
    c_geom: float
    c_min: float
    c_prod: float
    edge_only_geom: float
    edge_only_min: float
    query_relevance_dense: float
    query_relevance_lex: float
    query_relevance_combined: float
    final_score_geom: float


def audit_paths(
    paths: list[CandidatePath],
    edge_audits: dict[str, EdgeAuditResult],
    question: str,
    verifier: NLIVerifier,
    encoder: DenseEncoder,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 0.1,
    eps: float = 1e-6,
    use_doc_title: bool = True,
    rel_dense_weight: float = 0.5,
) -> list[PathAuditResult]:
    if not paths:
        return []

    assembled = [assemble_path_evidence(p.edges, use_doc_title=use_doc_title) for p in paths]
    composed_hyps = [
        build_composed_hypothesis(p.edges, directions=p.directions, mask_bridges=True)
        for p in paths
    ]
    named_hyps = [
        build_composed_hypothesis(p.edges, directions=p.directions, mask_bridges=False)
        for p in paths
    ]

    nli_pairs = [(ev_text, hyp) for (ev_text, _, _), hyp in zip(assembled, composed_hyps)]
    nli_scores = verifier.score_pairs(nli_pairs)

    q_vec = encoder.encode([question])[0]
    ev_vecs = encoder.encode([ev_text for ev_text, _, _ in assembled])
    rels_dense = (ev_vecs @ q_vec).tolist()

    out: list[PathAuditResult] = []
    for p, (_, sids, deduped), chyp, nhyp, pnli, qrel_d in zip(
        paths, assembled, composed_hyps, named_hyps, nli_scores, rels_dense
    ):
        r_list = [edge_audits[e.edge_id].r_score for e in p.edges]
        k = len(r_list)
        g_p = max(eps, pnli.p_entailment)
        prod_edges = math.prod(r_list)
        prod_joint = g_p * prod_edges

        c_geom = prod_joint ** (1.0 / (k + 1))
        c_min = min(pnli.p_entailment, min(r_list))
        c_prod = prod_joint
        edge_only_geom = prod_edges ** (1.0 / k)
        edge_only_min = min(r_list)

        qrel_lex = float(p.relevance_lexical)
        qrel_comb = rel_dense_weight * float(qrel_d) + (1.0 - rel_dense_weight) * qrel_lex
        final_geom = alpha * qrel_comb + beta * math.log(c_geom + eps) - gamma * (k - 1)

        out.append(
            PathAuditResult(
                path_id=p.path_id,
                n_hops=k,
                directions=list(p.directions),
                all_forward=p.all_forward,
                evidence_sent_ids=sids,
                deduped_sentences=deduped,
                composed_hypothesis=chyp,
                named_hypothesis=nhyp,
                g_path_entailment=round(pnli.p_entailment, 6),
                p_path_contradiction=round(pnli.p_contradiction, 6),
                p_path_neutral=round(pnli.p_neutral, 6),
                path_raw_token_len=pnli.raw_token_len,
                path_truncated=pnli.truncated,
                edge_r_scores=r_list,
                c_geom=round(c_geom, 6),
                c_min=round(c_min, 6),
                c_prod=round(c_prod, 6),
                edge_only_geom=round(edge_only_geom, 6),
                edge_only_min=round(edge_only_min, 6),
                query_relevance_dense=round(float(qrel_d), 6),
                query_relevance_lex=round(qrel_lex, 6),
                query_relevance_combined=round(qrel_comb, 6),
                final_score_geom=round(float(final_geom), 6),
            )
        )

    out.sort(key=lambda x: (-x.final_score_geom, x.path_id))
    return out