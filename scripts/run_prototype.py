from __future__ import annotations

import argparse
import gc
import json
import re
import string
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audit.edge_audit import audit_edges
from src.audit.nli_verifier import NLIVerifier
from src.audit.path_audit import audit_paths
from src.data import QuestionExample, load_hotpot, load_musique, stratified_sample
from src.extraction.local_llm import LocalLLMClient
from src.extraction.triple_extractor import extract_document_triples
from src.generation.answer_generator import generate_answer
from src.graph.entity_linking import link_question_entities
from src.graph.graph_builder import build_evidence_graph, serialize_graph
from src.graph.path_search import retrieve_candidate_paths
from src.retrieval.hybrid import DenseEncoder, rank_documents_hybrid


def _norm_qa(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _em_f1(pred: str, golds: list[str]) -> tuple[float, float]:
    p_norm = _norm_qa(pred)
    best_em, best_f1 = 0.0, 0.0
    p_toks = p_norm.split()
    for g in golds:
        g_norm = _norm_qa(g)
        if p_norm == g_norm:
            best_em = 1.0
        g_toks = g_norm.split()
        if not p_toks or not g_toks:
            f1 = float(p_toks == g_toks)
        else:
            common = sum((Counter(p_toks) & Counter(g_toks)).values())
            f1 = (2 * common / (len(p_toks) + len(g_toks))) if common else 0.0
        best_f1 = max(best_f1, f1)
    return best_em, round(best_f1, 4)


def _prf(pred_ids: set[str], gold_ids: set[str]) -> tuple[float, float, float]:
    if not gold_ids:
        return 0.0, 0.0, 0.0
    if not pred_ids:
        return 0.0, 0.0, 0.0
    tp = len(pred_ids & gold_ids)
    prec = tp / len(pred_ids)
    rec = tp / len(gold_ids)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)

_ANAPHORA_PREFIXES = (
    "she ", "he ", "it ", "its ", "his ", "her ", "they ", "their ", "this ", "these ",
    "the film ", "the movie ", "the series ", "the show ", "the album ", "the book ",
    "the county ", "the city ", "the town ", "the company ", "the university ", "the population ",
)


def _expand_pronoun_leads(
    sids: list[str],
    smap: dict[str, Any],
    dmap: dict[str, Any],
    max_sents: int,
) -> list[str]:
    out: list[str] = []
    for sid in sids:
        if sid not in smap:
            continue
        srec = smap[sid]
        low = srec.text.lower()
        if srec.sent_idx > 0 and low.startswith(_ANAPHORA_PREFIXES):
            doc = dmap.get(srec.doc_id)
            if doc and doc.sentences:
                lead_id = doc.sentences[0].sent_id
                if lead_id not in out and len(out) + 1 < max_sents:
                    out.append(lead_id)
        if sid not in out and len(out) < max_sents:
            out.append(sid)
    return out

def run_dataset(
    dataset_name: str,
    examples: list[QuestionExample],
    llm: LocalLLMClient,
    verifier: NLIVerifier,
    encoder: DenseEncoder,
    args: argparse.Namespace,
) -> dict[str, Any]:
    graph_out = Path(f"artifacts/evidence_graphs/proto_{dataset_name}_{args.n}.jsonl")
    cand_out = Path(f"artifacts/candidate_paths/proto_{dataset_name}_{args.n}.jsonl")
    pred_out = Path(f"artifacts/predictions/proto_{dataset_name}_{args.n}.jsonl")
    graph_out.parent.mkdir(parents=True, exist_ok=True)
    cand_out.parent.mkdir(parents=True, exist_ok=True)
    pred_out.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    graph_rows: list[dict[str, Any]] = []
    cand_rows: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for idx, ex in enumerate(examples, start=1):
        tq0 = time.perf_counter()
        # Strict inference-only payload — ex.gold is NOT accessed until post-prediction scoring
        smap = ex.sentence_map()
        dmap = ex.document_map()

        ranked_docs = rank_documents_hybrid(ex.question, ex.documents, encoder)
        top_k = args.musique_top_docs if dataset_name == "musique" else len(ex.documents)
        selected_docs = [dmap[did] for did, _ in ranked_docs[:top_k]]

        raw_edges: list[dict[str, Any]] = []
        extract_diags: list[dict[str, Any]] = []
        for doc in selected_docs:
            triples, ddiag = extract_document_triples(doc, llm, max_tokens=args.max_extract_tokens)
            raw_edges.extend(triples)
            extract_diags.append(ddiag)

        graph, registry, edge_map = build_evidence_graph(raw_edges)
        seed_ids = link_question_entities(ex.question, registry)
        cand_paths, pdiag = retrieve_candidate_paths(
            graph,
            edge_map,
            seed_ids,
            ex.question,
            min_hops=2,
            max_hops=4,
            beam_width=20,
            max_candidate_paths=20,
        )

        use_title = not args.no_doc_title
        edge_list = [edge_map[eid] for eid in sorted(edge_map.keys())]
        edge_audits = audit_edges(edge_list, verifier, rho=0.5, use_doc_title=use_title)
        path_audits = audit_paths(
            cand_paths,
            edge_audits,
            ex.question,
            verifier,
            encoder,
            use_doc_title=use_title,
        )

        rel_ok: list[Any] = []
        valid_paths: list[Any] = []
        if not path_audits:
            route_reason = "no_candidate_paths"
            selected_paths = []
        else:
            rel_ok = [p for p in path_audits if p.query_relevance_lex >= args.min_query_lex]
            if not rel_ok:
                route_reason = "low_query_relevance"
                selected_paths = []
            else:
                valid_paths = [p for p in rel_ok if p.c_min >= args.path_threshold]
                if not valid_paths:
                    route_reason = "low_evidence_score"
                    selected_paths = []
                else:
                    route_reason = "selected_path"
                    selected_paths = valid_paths[: args.max_selected_paths]

        display_top = (
            selected_paths[0]
            if selected_paths
            else (
                rel_ok[0]
                if route_reason == "low_evidence_score" and rel_ok
                else (path_audits[0] if path_audits else None)
            )
        )

        if selected_paths:
            route = "graph_path"
            raw_sids: list[str] = []
            for p in selected_paths:
                for sid in p.evidence_sent_ids:
                    if sid not in raw_sids:
                        raw_sids.append(sid)
            ev_sids = _expand_pronoun_leads(raw_sids, smap, dmap, args.max_evidence_sents)
        else:
            route = "passage_fallback"
            ev_sids = []
            for did, _ in ranked_docs[: args.fallback_top_docs]:
                for s in dmap[did].sentences:
                    if s.sent_id not in ev_sids:
                        ev_sids.append(s.sent_id)
                if len(ev_sids) >= args.max_evidence_sents:
                    ev_sids = ev_sids[: args.max_evidence_sents]
                    break

        gen = generate_answer(ex.question, ev_sids, smap, llm)
        q_lat = round(time.perf_counter() - tq0, 3)

        # Offline post-prediction evaluation (gold touched only here)
        gold_answers = [ex.gold.answer] + list(ex.gold.answer_aliases)
        em, f1 = _em_f1(gen["answer"], gold_answers)
        used_doc_ids = {smap[sid].doc_id for sid in gen["used_sent_ids"] if sid in smap}
        doc_p, doc_r, doc_f1 = _prf(used_doc_ids, set(ex.gold.supporting_doc_ids))
        sent_p, sent_r, sent_f1 = (
            _prf(set(gen["used_sent_ids"]), set(ex.gold.supporting_sent_ids))
            if ex.gold.has_sentence_gold
            else (None, None, None)
        )

        extracted_doc_ids = {d.doc_id for d in selected_docs}
        _, ext_doc_r, _ = _prf(extracted_doc_ids, set(ex.gold.supporting_doc_ids))

        rec = {
            "dataset": dataset_name,
            "split": ex.split,
            "question_id": ex.question_id,
            "question": ex.question,
            "route": route,
            "route_reason": route_reason,
            "n_docs_extracted": len(selected_docs),
            "n_nodes": graph.number_of_nodes(),
            "n_edges": graph.number_of_edges(),
            "n_grounded_both": sum(1 for e in edge_list if e.subject_grounded and e.object_grounded),
            "n_grounded_both_title_or_sent": sum(
                1 for e in edge_list if e.subject_in_title_or_sent and e.object_in_title_or_sent
            ),
            "extracted_doc_r": ext_doc_r,
            "extract_parse_failed": sum(1 for d in extract_diags if d["parse_failed"]),
            "extract_json_repaired": sum(1 for d in extract_diags if d["json_repaired"]),
            "extract_trunc_items": sum(d["truncated_items"] for d in extract_diags),
            "extract_rejected": sum(sum(d["rejected"].values()) for d in extract_diags),
            "extract_tok_total": sum(d["completion_tokens"] for d in extract_diags),
            "path_diag": pdiag,
            "edge_truncated": sum(1 for a in edge_audits.values() if a.truncated),
            "path_truncated": sum(1 for a in path_audits if a.path_truncated),
            "n_rel_ok": len(rel_ok),
            "n_valid_paths": len(valid_paths),
            "top_path_audit": asdict(display_top) if display_top else None,
            "selected_path_ids": [p.path_id for p in selected_paths],
            "used_sent_ids": gen["used_sent_ids"],
            "predicted_answer": gen["answer"],
            "gold_answer": ex.gold.answer,
            "em": em,
            "f1": f1,
            "doc_p": doc_p,
            "doc_r": doc_r,
            "doc_f1": doc_f1,
            "sent_p": sent_p,
            "sent_r": sent_r,
            "sent_f1": sent_f1,
            "n_hops_gold": ex.gold.n_hops,
            "question_type_gold": ex.gold.question_type,
            "query_latency_s": q_lat,
        }
        rows.append(rec)
        graph_rows.append(
            {
                "question_id": ex.question_id,
                "edges": serialize_graph(edge_map),
                "extract_diags": extract_diags,
            }
        )
        cand_rows.append(
            {
                "question_id": ex.question_id,
                "route_reason": route_reason,
                "paths": [asdict(p) for p in path_audits],
            }
        )
        print(
            f"[{dataset_name} {idx:02d}/{len(examples)}] edges={rec['n_edges']:02d} "
            f"paths={pdiag['n_returned']:02d} route={route:16s} "
            f"em={em:.0f} f1={f1:.2f} {q_lat:.1f}s"
        )

    graph_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in graph_rows) + "\n", encoding="utf-8")
    cand_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cand_rows) + "\n", encoding="utf-8")
    pred_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    n = max(len(rows), 1)
    summary = {
        "dataset": dataset_name,
        "n_questions": len(rows),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "avg_edges_per_q": round(sum(r["n_edges"] for r in rows) / n, 2),
        "avg_grounded_both_frac": round(
            sum(r["n_grounded_both"] for r in rows) / max(sum(r["n_edges"] for r in rows), 1), 4
        ),
        "avg_grounded_both_title_or_sent_frac": round(
            sum(r["n_grounded_both_title_or_sent"] for r in rows) / max(sum(r["n_edges"] for r in rows), 1), 4
        ),
        "extract_parse_failed": sum(r["extract_parse_failed"] for r in rows),
        "extract_json_repaired": sum(r["extract_json_repaired"] for r in rows),
        "questions_with_directed_path": sum(1 for r in rows if r["path_diag"]["n_returned"] > 0),
        "questions_all_forward_path": sum(1 for r in rows if r["path_diag"]["n_all_forward_returned"] > 0),
        "questions_bidirectional_only": sum(1 for r in rows if r["path_diag"]["bidirectional_used"]),
        "questions_cross_doc_path": sum(1 for r in rows if r["path_diag"].get("n_cross_doc_returned", 0) > 0),
        "route_graph_path": sum(1 for r in rows if r["route"] == "graph_path"),
        "route_fallback": sum(1 for r in rows if r["route"] == "passage_fallback"),
        "route_reasons": dict(Counter(r["route_reason"] for r in rows)),
        "edge_truncated_total": sum(r["edge_truncated"] for r in rows),
        "path_truncated_total": sum(r["path_truncated"] for r in rows),
        "mean_em": round(sum(r["em"] for r in rows) / n, 4),
        "mean_f1": round(sum(r["f1"] for r in rows) / n, 4),
        "mean_doc_recall": round(sum(r["doc_r"] for r in rows) / n, 4),
        "mean_extracted_doc_recall": round(sum(r["extracted_doc_r"] for r in rows) / n, 4),
        "mean_doc_f1": round(sum(r["doc_f1"] for r in rows) / n, 4),
        "mean_sent_f1": (
            round(sum(r["sent_f1"] for r in rows if r["sent_f1"] is not None) / n, 4)
            if dataset_name == "hotpotqa"
            else None
        ),
        "sample_top_paths": [
            {
                "qid": r["question_id"],
                "route_reason": r["route_reason"],
                "q": r["question"],
                "docs": sorted({sid.split("_S")[0] for sid in r["top_path_audit"]["evidence_sent_ids"]}),
                "hyp": r["top_path_audit"]["composed_hypothesis"],
                "q_l": r["top_path_audit"]["query_relevance_lex"],
                "q_d": r["top_path_audit"]["query_relevance_dense"],
                "g_p": r["top_path_audit"]["g_path_entailment"],
                "r_edges": r["top_path_audit"]["edge_r_scores"],
                "c_geom": r["top_path_audit"]["c_geom"],
                "c_min": r["top_path_audit"]["c_min"],
            }
            for r in rows
            if r["top_path_audit"] is not None
        ][:6],
    }
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--n", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--musique-top-docs", type=int, default=10)
    parser.add_argument("--fallback-top-docs", type=int, default=5)
    parser.add_argument("--max-evidence-sents", type=int, default=15)
    parser.add_argument("--max-selected-paths", type=int, default=3)
    parser.add_argument("--max-extract-tokens", type=int, default=448)
    parser.add_argument("--path-threshold", type=float, default=0.35)
    parser.add_argument("--min-query-lex", type=float, default=0.25)
    parser.add_argument("--no-doc-title", action="store_true")
    args = parser.parse_args()

    llm = LocalLLMClient(base_url=args.base_url)
    verifier = NLIVerifier()
    encoder = DenseEncoder()

    print("Loading HotpotQA & MuSiQue train splits...", flush=True)
    hp_all, _ = load_hotpot("data/hotpotqa/hotpot_train_v1.1.json", split="distractor_train")
    mq_all, _ = load_musique("data/musique/musique_ans_v1.0_train.jsonl", split="ans_train")
    hp_sample = stratified_sample(hp_all, n=args.n, seed=args.seed)
    mq_sample = stratified_sample(mq_all, n=args.n, seed=args.seed)
    del hp_all, mq_all
    gc.collect()
    print(f"Sampled {len(hp_sample)} HotpotQA + {len(mq_sample)} MuSiQue questions.", flush=True)

    hp_sum = run_dataset("hotpotqa", hp_sample, llm, verifier, encoder, args)
    mq_sum = run_dataset("musique", mq_sample, llm, verifier, encoder, args)

    final = {
        "model": llm.model,
        "python": sys.version,
        "nli_model": verifier.model_name,
        "embed_model": encoder.model_name,
        "args": vars(args),
        "llm_calls_live": llm.calls_live,
        "llm_calls_cached": llm.calls_cached,
        "llm_completion_tokens": llm.total_completion_tokens,
        "nli_calls_live": verifier.calls_live,
        "nli_calls_cached": verifier.calls_cached,
        "nli_truncated_total": verifier.truncated_count,
        "hotpotqa": hp_sum,
        "musique": mq_sum,
    }
    out = Path("artifacts/evaluation/proto_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== PROTOTYPE SUMMARY ===")
    print(json.dumps(final, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()