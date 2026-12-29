from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_musique, stratified_sample
from src.retrieval.hybrid import DenseEncoder, rank_documents_hybrid

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_group(label: str, rows: list[dict]) -> None:
    if not rows:
        print(f"  {label:24s}: n=0")
        return
    n = len(rows)
    em = sum(r["em"] for r in rows) / n
    f1 = sum(r["f1"] for r in rows) / n
    dr = sum(r["doc_r"] for r in rows) / n
    er = sum(r.get("extracted_doc_r", 0.0) for r in rows) / n
    ins = sum(1 for r in rows if "INSUFFICIENT EVIDENCE" in str(r["predicted_answer"]).upper())
    sents = sum(len(r["used_sent_ids"]) for r in rows) / n
    print(
        f"  {label:24s}: n={n:2d} | EM={em:.3f} F1={f1:.3f} | "
        f"doc_r={dr:.3f} ext_r={er:.3f} | avg_sents={sents:.1f} | abstain={ins}"
    )


for ds in ("hotpotqa", "musique"):
    path = Path(f"artifacts/predictions/proto_{ds}_25.jsonl")
    if not path.exists():
        print(f"[MISSING] {path}")
        continue
    rows = load_jsonl(path)
    print(f"\n================ {ds.upper()} (n={len(rows)}) ================")
    summarize_group("ALL", rows)
    summarize_group("route=graph_path", [r for r in rows if r["route"] == "graph_path"])
    summarize_group("route=passage_fallback", [r for r in rows if r["route"] == "passage_fallback"])

    by_reason: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_reason[r.get("route_reason", "unknown")].append(r)
    for k in sorted(by_reason):
        summarize_group(f"reason={k}", by_reason[k])

    if ds == "hotpotqa":
        by_type: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_type[str(r.get("question_type_gold"))].append(r)
        for k in sorted(by_type):
            summarize_group(f"type={k}", by_type[k])
    else:
        by_hop: dict[int, list[dict]] = defaultdict(list)
        for r in rows:
            by_hop[int(r.get("n_hops_gold") or 0)].append(r)
        for k in sorted(by_hop):
            summarize_group(f"hops={k}", by_hop[k])

    print("  Sample incorrect/abstained rows:")
    bad = [r for r in rows if r["em"] < 1.0][:8]
    for r in bad:
        print(
            f"    [{r.get('route_reason')}] h={r.get('n_hops_gold')} "
            f"ext_r={r.get('extracted_doc_r')} doc_r={r['doc_r']} | "
            f"PRED={r['predicted_answer']!r} | GOLD={r['gold_answer']!r}"
        )
        print(f"      Q: {r['question']}")

    gaps = []
    for r in rows:
        tpa = r.get("top_path_audit")
        if tpa and tpa.get("edge_r_scores"):
            gaps.append((tpa["edge_only_min"] - tpa["g_path_entailment"], r["em"], tpa["n_hops"], tpa["edge_only_min"], tpa["g_path_entailment"]))
    if gaps:
        n_edge_low = sum(1 for _, _, _, emn, gp in gaps if emn < 0.5 and gp >= 0.8)
        n_path_low = sum(1 for _, _, _, emn, gp in gaps if emn >= 0.8 and gp < 0.85)
        print(f"  NLI divergence (top_path, n={len(gaps)}): edge<0.5 & path>=0.8 -> {n_edge_low} | edge>=0.8 & path<0.85 -> {n_path_low}")

print("\n=== MUSIQUE HYBRID EXTRACT-K RECALL CHECK (25 train Qs) ===")
mq_all, _ = load_musique("data/musique/musique_ans_v1.0_train.jsonl", split="ans_train")
mq_25 = stratified_sample(mq_all, n=25, seed=42)
enc = DenseEncoder()
totals = {k: 0.0 for k in (5, 8, 10, 12, 15, 20)}
all_found = Counter()
for ex in mq_25:
    ranked = [did for did, _ in rank_documents_hybrid(ex.question, ex.documents, enc)]
    gold = set(ex.gold.supporting_doc_ids)
    for k in totals:
        hit = len(set(ranked[:k]) & gold)
        totals[k] += hit / len(gold)
        if hit == len(gold):
            all_found[k] += 1
for k in sorted(totals):
    print(f"  top-{k:2d}: mean_doc_recall={totals[k]/len(mq_25):.4f} | all_gold_docs_found={all_found[k]}/{len(mq_25)}")