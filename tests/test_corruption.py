from src.graph.corruption import apply_corruption
from src.graph.graph_builder import build_evidence_graph


def _sample_data():
    docs = [
        {"doc_id": "D0", "title": "Alpha", "sentences": [{"sent_id": "D0_S0", "doc_id": "D0", "doc_title": "Alpha", "sent_idx": 0, "text": "Alpha owns Beta."}]},
        {"doc_id": "D1", "title": "Gamma", "sentences": [{"sent_id": "D1_S0", "doc_id": "D1", "doc_title": "Gamma", "sent_idx": 0, "text": "Gamma acquired Delta."}]},
        {"doc_id": "D2", "title": "Omega", "sentences": [{"sent_id": "D2_S0", "doc_id": "D2", "doc_title": "Omega", "sent_idx": 0, "text": "Omega launched Zephyr in 2020."}]},
    ]
    edges = [
        {"edge_id": "R1", "subject": "Alpha", "subject_id": "E1", "relation": "owns", "object": "Beta", "object_id": "E2", "claim": "Alpha owns Beta.", "source_doc_id": "D0", "source_doc_title": "Alpha", "source_sent_id": "D0_S0", "source_sentence": "Alpha owns Beta.", "subject_grounded": True, "object_grounded": True, "subject_in_title_or_sent": True, "object_in_title_or_sent": True},
        {"edge_id": "R2", "subject": "Gamma", "subject_id": "E3", "relation": "acquired", "object": "Delta", "object_id": "E4", "claim": "Gamma acquired Delta.", "source_doc_id": "D1", "source_doc_title": "Gamma", "source_sent_id": "D1_S0", "source_sentence": "Gamma acquired Delta.", "subject_grounded": True, "object_grounded": True, "subject_in_title_or_sent": True, "object_in_title_or_sent": True},
        {"edge_id": "R3", "subject": "Omega", "subject_id": "E5", "relation": "launched", "object": "Zephyr", "object_id": "E6", "claim": "Omega launched Zephyr.", "source_doc_id": "D2", "source_doc_title": "Omega", "source_sent_id": "D2_S0", "source_sentence": "Omega launched Zephyr in 2020.", "subject_grounded": True, "object_grounded": True, "subject_in_title_or_sent": True, "object_in_title_or_sent": True},
    ]
    return docs, edges


def test_corruptions_do_not_mutate_clean_and_are_deterministic() -> None:
    docs, edges = _sample_data()
    orig_claims = [e["claim"] for e in edges]
    for ctype in ("E1_unsupported_insertion", "E2_endpoint_rewiring", "E3_provenance_mismatch"):
        a, _, ma = apply_corruption(edges, docs, ctype, rate=0.34, seed=42)
        b, _, mb = apply_corruption(edges, docs, ctype, rate=0.34, seed=42)
        assert a == b and ma == mb
        assert ma["n_applied"] >= 1
        assert [e["claim"] for e in edges] == orig_claims


def test_e4_bridge_conflation_merges_nodes_but_keeps_edges_locally_true() -> None:
    docs, edges = _sample_data()
    out, merges, meta = apply_corruption(edges, docs, "E4_bridge_conflation", rate=0.5, seed=42)
    assert meta["n_applied"] >= 1
    assert all(not e["is_corrupted"] for e in out)
    g_clean, _, _ = build_evidence_graph(edges)
    g_conf, _, _ = build_evidence_graph(out, alias_merges=merges)
    assert g_conf.number_of_nodes() < g_clean.number_of_nodes()


def test_e5_relation_swap_preserves_grounding_and_flags() -> None:
    docs, edges = _sample_data()
    out, _, meta = apply_corruption(edges, docs, "E5_relation_swap", rate=0.34, seed=42)
    assert meta["n_applied"] >= 1
    _, _, emap = build_evidence_graph(out)
    corrupted = [e for e in emap.values() if e.is_corrupted]
    assert len(corrupted) == meta["n_applied"]
    assert all(e.corruption_type == "E5_relation_swap" for e in corrupted)
    assert all(e.subject_in_title_or_sent and e.object_in_title_or_sent for e in corrupted)
