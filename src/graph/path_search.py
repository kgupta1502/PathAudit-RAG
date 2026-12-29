from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from src.extraction.provenance import EdgeRecord
from src.graph.entity_linking import content_tokens


@dataclass(frozen=True)
class CandidatePath:
    path_id: str
    node_ids: list[str]
    edge_ids: list[str]
    directions: list[str]
    edges: list[EdgeRecord]
    n_hops: int
    relevance_lexical: float
    all_forward: bool
    n_unique_docs: int


def _path_relevance(
    q_toks: set[str],
    q_focus_toks: set[str],
    edges: list[EdgeRecord],
) -> float:
    """Blend overall question coverage with non-seed relation/focus token coverage."""
    if not q_toks or not edges:
        return 0.0
    text = " ".join(
        f"{e.subject} {e.relation} {e.object} {e.source_doc_title} {e.source_sentence}"
        for e in edges
    )
    p_toks = content_tokens(text)
    cov_all = len(q_toks & p_toks) / max(len(q_toks), 1)
    if q_focus_toks:
        cov_focus = len(q_focus_toks & p_toks) / len(q_focus_toks)
        return 0.4 * cov_all + 0.6 * cov_focus
    return cov_all


def retrieve_candidate_paths(
    graph: nx.MultiDiGraph,
    edge_map: dict[str, EdgeRecord],
    seed_ids: list[str],
    question: str,
    min_hops: int = 2,
    max_hops: int = 4,
    beam_width: int = 40,
    max_candidate_paths: int = 20,
    bidirectional: bool = True,
    require_distinct_sents: bool = True,
    require_distinct_docs: bool = True,
    cross_doc_beam_bonus: float = 0.20,
) -> tuple[list[CandidatePath], dict[str, int | bool]]:
    """Deterministic beam search enforcing multi-sentence/cross-doc multi-hop paths."""
    q_toks = content_tokens(question)
    seed_toks: set[str] = set()
    for sid in seed_ids:
        if sid in graph:
            seed_toks |= content_tokens(str(graph.nodes[sid].get("label", "")))
    q_focus_toks = q_toks - seed_toks

    frontier: list[tuple[float, float, list[str], list[str], list[str], set[str], set[str]]] = []
    for sid in sorted(seed_ids):
        if sid in graph:
            frontier.append((0.0, 0.0, [sid], [], [], set(), set()))

    completed: list[tuple[float, float, list[str], list[str], list[str], int]] = []
    seen_edge_sets: set[tuple[str, ...]] = set()

    for hop in range(1, max_hops + 1):
        next_frontier: list[tuple[float, float, list[str], list[str], list[str], set[str], set[str]]] = []
        for _, _, nodes, eids, dirs, used_sids, used_docs in frontier:
            cur = nodes[-1]
            neighbors: list[tuple[str, str, str]] = []
            for _, nxt, eid in graph.out_edges(cur, keys=True):
                neighbors.append((nxt, eid, "fwd"))
            if bidirectional:
                for prev, _, eid in graph.in_edges(cur, keys=True):
                    neighbors.append((prev, eid, "rev"))
            neighbors.sort(key=lambda t: (t[0], t[2], edge_map[t[1]].relation, t[1]))

            for nxt, eid, direction in neighbors:
                if nxt in nodes:
                    continue
                edge = edge_map[eid]
                if require_distinct_sents and edge.source_sent_id in used_sids:
                    continue

                new_nodes = nodes + [nxt]
                new_eids = eids + [eid]
                new_dirs = dirs + [direction]
                new_sids = used_sids | {edge.source_sent_id}
                new_docs = used_docs | {edge.source_doc_id}

                raw_rel = _path_relevance(q_toks, q_focus_toks, [edge_map[k] for k in new_eids])
                sort_sc = raw_rel + (cross_doc_beam_bonus if len(new_docs) >= 2 else 0.0)
                next_frontier.append((sort_sc, raw_rel, new_nodes, new_eids, new_dirs, new_sids, new_docs))

                if hop >= min_hops:
                    if require_distinct_docs and len(new_docs) < 2:
                        continue
                    ek = tuple(sorted(new_eids))
                    if ek not in seen_edge_sets:
                        seen_edge_sets.add(ek)
                        completed.append((sort_sc, raw_rel, new_nodes, new_eids, new_dirs, len(new_docs)))

        next_frontier.sort(key=lambda x: (-x[0], -x[1], x[3]))
        frontier = next_frontier[:beam_width]
        if not frontier:
            break

    completed.sort(key=lambda x: (-x[0], -x[1], len(x[3]), x[3]))
    chosen = completed[:max_candidate_paths]
    paths = [
        CandidatePath(
            path_id=f"P{idx + 1:03d}",
            node_ids=nodes,
            edge_ids=eids,
            directions=dirs,
            edges=[edge_map[k] for k in eids],
            n_hops=len(eids),
            relevance_lexical=round(raw_rel, 4),
            all_forward=all(d == "fwd" for d in dirs),
            n_unique_docs=n_docs,
        )
        for idx, (_, raw_rel, nodes, eids, dirs, n_docs) in enumerate(chosen)
    ]

    n_fwd_only = sum(1 for p in paths if p.all_forward)
    diag: dict[str, int | bool] = {
        "n_seeds": len(seed_ids),
        "n_completed_raw": len(completed),
        "n_returned": len(paths),
        "n_all_forward_returned": n_fwd_only,
        "bidirectional_used": bool(paths) and (n_fwd_only == 0),
        "n_cross_doc_returned": sum(1 for p in paths if p.n_unique_docs >= 2),
    }
    return paths, diag
