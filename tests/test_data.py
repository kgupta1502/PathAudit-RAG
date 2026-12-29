from pathlib import Path

import pytest

from src.data import load_hotpot, load_musique, split_sentences, stratified_sample

FORBIDDEN_INFERENCE_KEYS = {
    "answer",
    "answer_aliases",
    "supporting_facts",
    "supporting_sent_ids",
    "supporting_doc_ids",
    "supporting_paragraph_ids",
    "question_decomposition",
    "is_supporting",
    "type",
    "level",
    "n_hops",
    "gold",
}


def _assert_no_forbidden_keys(obj: object) -> None:
    if isinstance(obj, dict):
        overlap = FORBIDDEN_INFERENCE_KEYS.intersection(obj.keys())
        assert not overlap, f"Gold key leaked into inference dict: {overlap}"
        for v in obj.values():
            _assert_no_forbidden_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_forbidden_keys(item)


def test_split_sentences_abbreviations() -> None:
    text = "Dr. J. K. Smith moved to the U.S. in 2010. He joined Acme Inc. shortly after."
    sents = split_sentences(text)
    assert len(sents) == 2
    assert sents[0].startswith("Dr. J. K. Smith")
    assert sents[1].startswith("He joined")


@pytest.mark.skipif(
    not Path("data/hotpotqa/hotpot_dev_distractor_v1.json").exists(),
    reason="HotpotQA dev file missing",
)
def test_hotpot_dev_provenance_and_no_leakage() -> None:
    examples, stats = load_hotpot("data/hotpotqa/hotpot_dev_distractor_v1.json", split="distractor_dev")
    print("\nHotpotQA dev stats:", stats)
    assert len(examples) == 7405

    for ex in examples[:200]:
        _assert_no_forbidden_keys(ex.to_inference_dict())
        smap = ex.sentence_map()
        assert len(smap) == sum(len(d.sentences) for d in ex.documents)
        for sid, srec in smap.items():
            assert sid.startswith(srec.doc_id + "_S")
            assert srec.text
        for sid in ex.gold.supporting_sent_ids:
            assert sid in smap

    sample_a = stratified_sample(examples, n=200, seed=42)
    sample_b = stratified_sample(examples, n=200, seed=42)
    assert [e.question_id for e in sample_a] == [e.question_id for e in sample_b]
    assert len(sample_a) == 200


@pytest.mark.skipif(
    not Path("data/musique/musique_ans_v1.0_dev.jsonl").exists(),
    reason="MuSiQue dev file missing",
)
def test_musique_dev_provenance_and_no_leakage() -> None:
    examples, stats = load_musique("data/musique/musique_ans_v1.0_dev.jsonl", split="ans_dev")
    print("\nMuSiQue dev stats:", stats)
    assert len(examples) == 2417

    for ex in examples[:200]:
        _assert_no_forbidden_keys(ex.to_inference_dict())
        assert not ex.gold.has_sentence_gold
        dmap = ex.document_map()
        assert len(dmap) == len(ex.documents)
        for did in ex.gold.supporting_doc_ids:
            assert did in dmap
        smap = ex.sentence_map()
        for sid, srec in smap.items():
            assert sid.startswith(srec.doc_id + "_S")
            assert srec.text

    sample = stratified_sample(examples, n=200, seed=42)
    assert len(sample) == 200
    hops = {e.gold.n_hops for e in sample}
    assert {2, 3, 4}.issubset(hops)