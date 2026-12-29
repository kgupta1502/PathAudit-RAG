import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

for ds in ("hotpotqa", "musique"):
    pred_path = Path(f"artifacts/predictions/proto_{ds}_3.jsonl")
    graph_path = Path(f"artifacts/evidence_graphs/proto_{ds}_3.jsonl")
    if not pred_path.exists():
        print(f"\n[MISSING] {pred_path}")
        continue

    print(f"\n================ {ds.upper()} ================")
    with pred_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            r = json.loads(line)
            pdiag = r.get("path_diag", {})
            used_docs = sorted({sid.split("_S")[0] for sid in r.get("used_sent_ids", [])})
            print(
                f"[{i}] id={r['question_id']} route={r['route']} ({r.get('route_reason', '')}) "
                f"em={r['em']} f1={r['f1']} ext_doc_r={r.get('extracted_doc_r')} "
                f"doc_r={r['doc_r']} sent_r={r['sent_r']} "
                f"used_docs={used_docs} n_sents={len(r['used_sent_ids'])} "
                f"edges={r['n_edges']} g_both_ts={r.get('n_grounded_both_title_or_sent')} "
                f"tok={r['extract_tok_total']} rej={r['extract_rejected']} "
                f"fwd={pdiag.get('n_all_forward_returned')} bidir_only={pdiag.get('bidirectional_used')}"
            )
            print(f"    Q:    {r['question']}")
            print(f"    PRED: {r['predicted_answer']!r} | GOLD: {r['gold_answer']!r}")
            tpa = r.get("top_path_audit")
            if tpa:
                top_docs = sorted({sid.split("_S")[0] for sid in tpa.get("evidence_sent_ids", [])})
                print(
                    f"    TOP:  docs={top_docs} dirs={tpa.get('directions')} "
                    f"dedup={tpa.get('deduped_sentences')} "
                    f"q_d={tpa.get('query_relevance_dense')} q_l={tpa.get('query_relevance_lex')} "
                    f"g_p={tpa.get('g_path_entailment')} c_min={tpa.get('c_min')}"
                )
                print(f"          COMP:  {tpa.get('composed_hypothesis')}")
                print(f"          NAMED: {tpa.get('named_hypothesis')}")

    print(f"--- Edges NOT grounded even with doc title ({ds}) ---")
    shown = 0
    if graph_path.exists():
        with graph_path.open("r", encoding="utf-8") as f:
            for line in f:
                g = json.loads(line)
                for e in g["edges"]:
                    ok_ts = e.get("subject_in_title_or_sent", True) and e.get("object_in_title_or_sent", True)
                    if not ok_ts:
                        print(
                            f"  s_ts={e.get('subject_in_title_or_sent')} o_ts={e.get('object_in_title_or_sent')} | "
                            f"({e['subject']} | {e['relation']} | {e['object']})"
                        )
                        print(f"    TITLE={e.get('source_doc_title', '')!r} [{e['source_sent_id']}]: {e['source_sentence'][:140]}")
                        shown += 1
                        if shown >= 5:
                            break
                if shown >= 5:
                    break
    if shown == 0:
        print("  (none)")