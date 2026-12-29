from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_hotpot, load_musique

FORBIDDEN = {"answer", "answer_aliases", "supporting_facts", "supporting_sent_ids", "supporting_doc_ids", "question_decomposition", "is_supporting", "gold"}


def check_file(ds: str, path: Path, gold_map: dict) -> None:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    qids = [r["question_id"] for r in rows]
    assert len(rows) == 150, f"{ds}: expected 150 rows, got {len(rows)}"
    assert len(set(qids)) == 150, f"{ds}: duplicate question_ids found"

    n_edges = 0
    g_sent = 0
    g_ts = 0
    ext_rec_sum = 0.0
    all_gold_found = 0
    missing_sid = 0

    for r in rows:
        leaked = FORBIDDEN.intersection(r.keys())
        assert not leaked, f"{ds} {r['question_id']} leaked keys: {leaked}"
        valid_sids = {s["sent_id"] for d in r["documents"] for s in d["sentences"]}
        for e in r["edges"]:
            n_edges += 1
            if e["source_sent_id"] not in valid_sids:
                missing_sid += 1
            if e.get("subject_grounded") and e.get("object_grounded"):
                g_sent += 1
            if e.get("subject_in_title_or_sent") and e.get("object_in_title_or_sent"):
                g_ts += 1

        gold_docs = set(gold_map[r["question_id"]].gold.supporting_doc_ids)
        ext_docs = set(r["extracted_doc_ids"])
        hit = len(gold_docs & ext_docs)
        ext_rec_sum += hit / max(len(gold_docs), 1)
        if hit == len(gold_docs):
            all_gold_found += 1

    print(
        f"[{ds.upper()}] rows={len(rows)} unique=150 leak=0 missing_sid={missing_sid} | "
        f"edges={n_edges} ({n_edges/len(rows):.1f}/Q) | "
        f"ground_sent={g_sent/n_edges:.4f} ground_title_or_sent={g_ts/n_edges:.4f} | "
        f"ext_doc_recall={ext_rec_sum/len(rows):.4f} all_gold_docs={all_gold_found}/{len(rows)}"
    )


if __name__ == "__main__":
    hp_all, _ = load_hotpot("data/hotpotqa/hotpot_dev_distractor_v1.json", split="distractor_dev")
    mq_all, _ = load_musique("data/musique/musique_ans_v1.0_dev.jsonl", split="ans_dev")
    check_file("hotpotqa", Path("artifacts/extracted_edges/dev_graphs_hotpotqa_150.jsonl"), {e.question_id: e for e in hp_all})
    check_file("musique", Path("artifacts/extracted_edges/dev_graphs_musique_150.jsonl"), {e.question_id: e for e in mq_all})
