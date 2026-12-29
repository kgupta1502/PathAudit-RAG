from src.audit.path_audit import build_composed_hypothesis
from src.data.normalize import SentenceRecord
from src.extraction.provenance import validate_raw_triple
from src.graph.graph_builder import build_evidence_graph
from src.graph.path_search import retrieve_candidate_paths


def test_provenance_rejects_bad_sent_id_and_binds_exact_text() -> None:
    smap = {
        "D000_S000": SentenceRecord("D000_S000", "D000", "Doc", 0, "Alpha owns Beta.", "Alpha owns Beta.")
    }
    bad, err = validate_raw_triple({"s": "Alpha", "r": "owns", "o": "Beta", "sid": "D999_S000"}, smap)
    assert bad is None and err == "invalid_sent_id"

    ok, err2 = validate_raw_triple({"s": "Alpha", "r": "owns", "o": "Beta", "sid": "D000_S000"}, smap)
    assert err2 is None and ok is not None
    assert ok["source_sentence"] == "Alpha owns Beta."


def test_directed_path_and_composed_hypothesis() -> None:
    smap = {
        "D000_S000": SentenceRecord("D000_S000", "D000", "A", 0, "Company A owns Subsidiary B.", "Company A owns Subsidiary B."),
        "D001_S000": SentenceRecord("D001_S000", "D001", "B", 0, "Subsidiary B acquired Company C.", "Subsidiary B acquired Company C."),
    }
    e1, _ = validate_raw_triple({"s": "Company A", "r": "owns", "o": "Subsidiary B", "sid": "D000_S000"}, smap)
    e2, _ = validate_raw_triple({"s": "Subsidiary B", "r": "acquired", "o": "Company C", "sid": "D001_S000"}, smap)
    g, reg, emap = build_evidence_graph([e1, e2])
    seed = [cid for cid, ent in reg.entries.items() if "company a" in ent.canonical_key]
    paths, diag = retrieve_candidate_paths(g, emap, seed, "What did Company A acquire?")
    assert len(paths) == 1
    assert diag["n_all_forward_returned"] == 1
    assert diag["bidirectional_used"] is False
    hyp = build_composed_hypothesis(paths[0].edges, mask_bridges=True)
    assert "an entity that" in hyp and "Company C" in hyp
    assert "Subsidiary B" not in hyp


def test_bidirectional_path_rev_fwd_hypothesis() -> None:
    smap = {
        "D000_S000": SentenceRecord("D000_S000", "D000", "Rosie Mac", 0, "Rosie Mac was body double for Emilia Clarke.", "Rosie Mac was body double for Emilia Clarke."),
        "D001_S000": SentenceRecord("D001_S000", "D001", "Rosie Mac", 0, "Rosie Mac was born in Cornwall.", "Rosie Mac was born in Cornwall."),
    }
    e1, _ = validate_raw_triple({"s": "Rosie Mac", "r": "was body double for", "o": "Emilia Clarke", "sid": "D000_S000"}, smap)
    e2, _ = validate_raw_triple({"s": "Rosie Mac", "r": "was born in", "o": "Cornwall", "sid": "D001_S000"}, smap)
    g, reg, emap = build_evidence_graph([e1, e2])
    seed = [cid for cid, ent in reg.entries.items() if "emilia clarke" in ent.canonical_key]
    paths, diag = retrieve_candidate_paths(g, emap, seed, "Where was the body double for Emilia Clarke born?")
    assert len(paths) == 1
    assert paths[0].directions == ["rev", "fwd"]
    assert diag["bidirectional_used"] is True
    hyp = build_composed_hypothesis(paths[0].edges, directions=paths[0].directions, mask_bridges=True)
    assert hyp == "An entity that was body double for Emilia Clarke was born in Cornwall."
    assert "Rosie Mac" not in hyp


def test_rejects_same_sentence_and_same_doc_paths() -> None:
    smap = {
        "D001_S000": SentenceRecord("D001_S000", "D001", "Georgetown", 0, "Georgetown is a CDP in El Dorado County.", "Georgetown is a CDP in El Dorado County."),
        "D001_S001": SentenceRecord("D001_S001", "D001", "Georgetown", 1, "Georgetown had 2367 residents.", "Georgetown had 2367 residents."),
    }
    e1, _ = validate_raw_triple({"s": "Georgetown", "r": "located in", "o": "El Dorado County", "sid": "D001_S000"}, smap)
    e2, _ = validate_raw_triple({"s": "Georgetown", "r": "is", "o": "CDP", "sid": "D001_S000"}, smap)
    e3, _ = validate_raw_triple({"s": "Georgetown", "r": "population", "o": "2367", "sid": "D001_S001"}, smap)
    g, reg, emap = build_evidence_graph([e1, e2, e3])
    seed = [cid for cid, ent in reg.entries.items() if "el dorado" in ent.canonical_key]
    paths, diag = retrieve_candidate_paths(g, emap, seed, "What borders the county of Georgetown?")
    assert paths == []
    assert diag["n_cross_doc_returned"] == 0


def test_junk_entity_filtered() -> None:
    smap = {
        "D000_S000": SentenceRecord("D000_S000", "D000", "China", 0, "China has the longest border.", "China has the longest border."),
    }
    bad1, err1 = validate_raw_triple({"s": "China", "r": "has longest border", "o": "true", "sid": "D000_S000"}, smap)
    bad2, err2 = validate_raw_triple({"s": "China", "r": "was first", "o": ":", "sid": "D000_S000"}, smap)
    assert bad1 is None and err1 == "junk_entity"
    assert bad2 is None and err2 == "junk_entity"