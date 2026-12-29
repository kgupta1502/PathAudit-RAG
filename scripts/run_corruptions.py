from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_clean_eval import _collect_path_sids, _load_gold_map, kg2rag_select_sentences
from src.audit.edge_audit import audit_edges
from src.audit.nli_verifier import NLIVerifier
from src.audit.path_audit import PathAuditResult, audit_paths, build_composed_hypothesis
from src.data import SentenceRecord
from src.evaluation.metrics import compute_em_f1, compute_prf, safe_auroc_auprc
from src.extraction.local_llm import LocalLLMClient
from src.graph.corruption import apply_corruption, path_crosses_conflated_bridge
from src.graph.entity_linking import link_question_entities
from src.graph.graph_builder import build_evidence_graph
from src.graph.path_search import retrieve_candidate_paths
from src.generation.answer_generator import generate_answer
from src.retrieval.hybrid import DenseEncoder, rank_sentences_all

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ALL_TYPES = [
    "E1_unsupported_insertion",
    "E2_endpoint_rewiring",
    "E3_provenance_mismatch",
    "E4_bridge_conflation",
    "E5_relation_swap",
]
ALL_METHODS = [
    "A1_no_audit",
    "A2_struct_only",
    "A3_edge_nli",
    "A4_joint_cmin",
    "A4_joint_cgeom",
    "A6_full_pathaudit",
    "A6_lex_nli",
    "B5_kg2rag_adapt_k15",
]


class CachedEncoder:
    """In-memory embedding cache so identical sentences/paths aren't re-encoded across seeds."""

    def __init__(self, base: DenseEncoder) -> None:
        self.base = base
        self.dim = base.dim
        self.model_name = base.model_name
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            vecs = self.base.encode(missing, batch_size=batch_size)
            for t, v in zip(missing, vecs):
                self._cache[t] = v
        return np.stack([self._cache[t] for t in texts], axis=0)


def _bin_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    n_neg = sum(1 for y in y_true if y == 0)
    fp = sum(1 for y, p in zip(y_true, y_pred) if y == 0 and p == 1)
    return {
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "p": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "r": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "fpr": round(fp / max(n_neg, 1), 4),
    }


def _pack_auc(y: list[int], scores: list[float]) -> dict[str, float | None]:
    auroc, auprc = safe_auroc_auprc(y, scores)
    return {"auroc": auroc, "auprc": auprc}


def prepare_dataset_context(
    ds: str,
    split: str,
    n: int,
    encoder: CachedEncoder,
    verifier: NLIVerifier,
    fallback_sents: int,
) -> tuple[list[dict[str, Any]], list[tuple[int, float, float, float, float]]]:
    gpath = Path(f"artifacts/extracted_edges/{split}_graphs_{ds}_{n}.jsonl")
    records = [json.loads(l) for l in gpath.read_text(encoding="utf-8").splitlines() if l.strip()]
    gold_map = _load_gold_map(ds, split)

    ctxs: list[dict[str, Any]] = []
    tm_clean_pairs: list[tuple[str, str]] = []
    tm_clean_meta: list[tuple[float, float]] = []

    for rec in records:
        qid = rec["question_id"]
        q = rec["question"]
        gold = gold_map[qid]
        smap: dict[str, SentenceRecord] = {}
        doc_first: dict[str, str] = {}
        sent_pairs: list[tuple[str, str]] = []
        for d in rec["documents"]:
            if d["sentences"]:
                doc_first[d["doc_id"]] = d["sentences"][0]["sent_id"]
            for s in d["sentences"]:
                srec = SentenceRecord(
                    sent_id=s["sent_id"],
                    doc_id=s["doc_id"],
                    doc_title=s["doc_title"],
                    sent_idx=int(s["sent_idx"]),
                    text=s["text"],
                    raw_text=s["text"],
                )
                smap[srec.sent_id] = srec
                sent_pairs.append((srec.sent_id, f"{srec.doc_title}: {srec.text}"))

        sent_rank = rank_sentences_all(q, sent_pairs, encoder)
        g_clean, reg_clean, emap_clean = build_evidence_graph(rec["edges"])
        elist_clean = [emap_clean[k] for k in sorted(emap_clean)]
        ea_clean = audit_edges(elist_clean, verifier, rho=0.5, use_doc_title=True)

        # Precompute clean 2-hop fwd/fwd cross-doc paths for template-matched E4 probe
        seeds_clean = link_question_entities(q, reg_clean)
        c2, _ = retrieve_candidate_paths(
            g_clean, emap_clean, seeds_clean, q, min_hops=2, max_hops=2, beam_width=25, max_candidate_paths=12
        )
        for cp in c2:
            if cp.directions == ["fwd", "fwd"]:
                e1, e2 = cp.edges[0], cp.edges[1]
                prem = f"{e1.source_doc_title}: {e1.source_sentence} {e2.source_doc_title}: {e2.source_sentence}"
                hyp = build_composed_hypothesis([e1, e2], directions=["fwd", "fwd"], mask_bridges=True)
                tm_clean_pairs.append((prem, hyp))
                tm_clean_meta.append((ea_clean[e1.edge_id].r_score, ea_clean[e2.edge_id].r_score))

        ctxs.append(
            {
                "rec": rec,
                "qid": qid,
                "q": q,
                "gold": gold,
                "gold_answers": [gold.answer] + list(gold.answer_aliases),
                "gold_docs": set(gold.supporting_doc_ids),
                "gold_sents": set(gold.supporting_sent_ids),
                "all_gold_extracted": set(gold.supporting_doc_ids).issubset(set(rec["extracted_doc_ids"])),
                "smap": smap,
                "doc_first": doc_first,
                "sent_rank": sent_rank,
                "fb_sids": sent_rank["hybrid"][:fallback_sents],
                "clean_emap": emap_clean,
                "clean_ea": ea_clean,
            }
        )

    tm_scores = verifier.score_pairs(tm_clean_pairs) if tm_clean_pairs else []
    tm_clean_rows = [
        (0, min(r1, r2), sc.p_entailment, sc.p_contradiction, min(r1, r2, sc.p_entailment))
        for (r1, r2), sc in zip(tm_clean_meta, tm_scores)
    ]
    return ctxs, tm_clean_rows


def _cond_tag(ds: str, ctype: str, rate: float, seed: int) -> str:
    return f"{ds}_{ctype}_r{rate:.2f}_s{seed}"


def run_condition(
    ds: str,
    ctype: str,
    rate: float,
    seed: int,
    ctxs: list[dict[str, Any]],
    tm_clean_rows: list[tuple[int, float, float, float, float]],
    encoder: CachedEncoder,
    verifier: NLIVerifier,
    llm: LocalLLMClient | None,
    qa_methods: set[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    out_dir = Path("artifacts/corrupted_graphs")
    pred_dir = Path("artifacts/predictions")
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    tag = _cond_tag(ds, ctype, rate, seed)
    sum_path = out_dir / f"summary_{tag}.json"
    pred_path = pred_dir / f"corrupt_{tag}.jsonl"

    need_qa = (not args.skip_generation) and (llm is not None)
    if sum_path.exists():
        prev = json.loads(sum_path.read_text(encoding="utf-8"))
        if (not need_qa) or prev.get("has_qa", False):
            print(f"[SKIP] {tag} (already saved, has_qa={prev.get('has_qa')})", flush=True)
            return prev

    t0 = time.perf_counter()
    has_sent_gold = ds == "hotpotqa"

    # Detection accumulators
    ey, e_lex, e_nli, e_pc, e_lex_bin, e_nli_bin, e_both_bin = [], [], [], [], [], [], []
    py, p_emin, p_gp, p_pc, p_cmin, p_cgeom = [], [], [], [], [], []
    e4_pos_pairs: list[tuple[str, str]] = []
    e4_pos_meta: list[tuple[float, float]] = []
    total_applied = 0
    total_edges = 0
    has_cand_cnt = 0
    cand_doc_full = 0

    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pred_lines: list[str] = []

    for idx, ctx in enumerate(ctxs, 1):
        rec = ctx["rec"]
        q = ctx["q"]
        smap = ctx["smap"]
        doc_first = ctx["doc_first"]
        sent_rank = ctx["sent_rank"]
        fb_sids = ctx["fb_sids"]

        cedges, merges, meta = apply_corruption(rec["edges"], rec["documents"], ctype, rate=rate, seed=seed)
        total_applied += int(meta.get("n_applied", 0))
        graph, registry, edge_map = build_evidence_graph(cedges, alias_merges=merges)
        elist = [edge_map[k] for k in sorted(edge_map)]
        total_edges += len(elist)

        ea = audit_edges(elist, verifier, rho=0.5, use_doc_title=True)

        if ctype in ("E1_unsupported_insertion", "E2_endpoint_rewiring", "E3_provenance_mismatch", "E5_relation_swap"):
            for e in elist:
                aud = ea[e.edge_id]
                y = 1 if e.is_corrupted else 0
                lb = 0 if (e.subject_in_title_or_sent and e.object_in_title_or_sent) else 1
                nb = 1 if aud.r_score < args.tau_e else 0
                ey.append(y)
                e_lex.append(float(lb))
                e_nli.append(1.0 - aud.r_score)
                e_pc.append(aud.p_contradiction)
                e_lex_bin.append(lb)
                e_nli_bin.append(nb)
                e_both_bin.append(1 if (lb or nb) else 0)

        if ctype == "E4_bridge_conflation":
            cemap, cea = ctx["clean_emap"], ctx["clean_ea"]
            for pair in meta.get("e4_pairs", []):
                e1, e2 = cemap.get(pair["edge_id_1"]), cemap.get(pair["edge_id_2"])
                if e1 and e2:
                    prem = f"{e1.source_doc_title}: {e1.source_sentence} {e2.source_doc_title}: {e2.source_sentence}"
                    hyp = build_composed_hypothesis([e1, e2], directions=["fwd", "fwd"], mask_bridges=True)
                    e4_pos_pairs.append((prem, hyp))
                    e4_pos_meta.append((cea[e1.edge_id].r_score, cea[e2.edge_id].r_score))

        seeds = link_question_entities(q, registry)
        cpaths, _ = retrieve_candidate_paths(
            graph, edge_map, seeds, q, min_hops=2, max_hops=4, beam_width=40, max_candidate_paths=20
        )
        if cpaths:
            has_cand_cnt += 1
            if any(ctx["gold_docs"].issubset({e.source_doc_id for e in cp.edges}) for cp in cpaths):
                cand_doc_full += 1

        pa_list = audit_paths(cpaths, ea, q, verifier, encoder, use_doc_title=True)
        cp_by_id = {cp.path_id: cp for cp in cpaths}
        path_is_bad: dict[str, bool] = {}

        for pa in pa_list:
            cp = cp_by_id[pa.path_id]
            if ctype == "E4_bridge_conflation":
                bad = path_crosses_conflated_bridge(cp.edges, cp.directions, merges)
            else:
                bad = any(e.is_corrupted for e in cp.edges)
            path_is_bad[pa.path_id] = bad
            if ctype != "E0_clean":
                py.append(1 if bad else 0)
                p_emin.append(1.0 - pa.edge_only_min)
                p_gp.append(1.0 - pa.g_path_entailment)
                p_pc.append(pa.p_path_contradiction)
                p_cmin.append(1.0 - pa.c_min)
                p_cgeom.append(1.0 - pa.c_geom)

        def _lex_ok(pa: PathAuditResult) -> bool:
            cp = cp_by_id[pa.path_id]
            return all(e.subject_in_title_or_sent and e.object_in_title_or_sent for e in cp.edges)

        def _contra_ok(pa: PathAuditResult) -> bool:
            cp = cp_by_id[pa.path_id]
            return (
                pa.p_path_contradiction < args.tau_contra
                and all(ea[e.edge_id].p_contradiction < args.tau_contra for e in cp.edges)
            )

        rel_ok = [pa for pa in pa_list if pa.query_relevance_lex >= args.tau_lex]
        top_a1 = sorted(pa_list, key=lambda x: (-x.query_relevance_combined, x.path_id))
        top_a2 = sorted([pa for pa in rel_ok if _lex_ok(pa)], key=lambda x: (-x.query_relevance_combined, x.path_id))
        top_a3 = sorted(
            [pa for pa in rel_ok if pa.edge_only_min >= args.tau_e],
            key=lambda x: (-x.query_relevance_combined, -x.edge_only_min, x.path_id),
        )
        top_a4_min = sorted(
            [pa for pa in rel_ok if pa.c_min >= args.tau_c],
            key=lambda x: (-x.final_score_geom, x.path_id),
        )
        top_a4_geom = sorted(
            [pa for pa in rel_ok if pa.c_geom >= args.tau_c],
            key=lambda x: (-x.final_score_geom, x.path_id),
        )
        top_a6 = sorted(
            [pa for pa in top_a3 if pa.g_path_entailment >= args.tau_c and _contra_ok(pa)],
            key=lambda x: (-x.final_score_geom, x.path_id),
        )
        top_a6_ln = sorted(
            [pa for pa in top_a6 if _lex_ok(pa)],
            key=lambda x: (-x.final_score_geom, x.path_id),
        )

        def _pick(sel: list[PathAuditResult]) -> tuple[str, list[str], float | None]:
            chosen = sel[: args.max_selected_paths]
            if not chosen:
                return "passage_fallback", fb_sids, None
            clean_frac = sum(1 for p in chosen if not path_is_bad.get(p.path_id, False)) / len(chosen)
            sids = _collect_path_sids(chosen, smap, doc_first, args.max_evidence_sents)
            return "graph_path", sids, clean_frac

        method_inputs: dict[str, tuple[str, list[str], float | None]] = {
            "A1_no_audit": _pick(top_a1),
            "A2_struct_only": _pick(top_a2),
            "A3_edge_nli": _pick(top_a3),
            "A4_joint_cmin": _pick(top_a4_min),
            "A4_joint_cgeom": _pick(top_a4_geom),
            "A6_full_pathaudit": _pick(top_a6),
            "A6_lex_nli": _pick(top_a6_ln),
            "B5_kg2rag_adapt_k15": (
                "kg2rag",
                kg2rag_select_sentences(graph, edge_map, registry, sent_rank, encoder, 15),
                None,
            ),
        }

        for mname, (route, ev_sids, clean_frac) in method_inputs.items():
            used = [sid for sid in ev_sids if sid in smap]
            n_words = sum(len(smap[sid].text.split()) for sid in used)
            do_gen = need_qa and (mname in qa_methods)
            if not used:
                pred = "INSUFFICIENT EVIDENCE"
            elif do_gen and llm is not None:
                pred = generate_answer(q, used, smap, llm)["answer"]
            else:
                pred = ""

            em, f1 = compute_em_f1(pred, ctx["gold_answers"]) if do_gen else (None, None)
            dp, dr, df1 = compute_prf({smap[s].doc_id for s in used}, ctx["gold_docs"])
            sp, sr, sf1 = compute_prf(set(used), ctx["gold_sents"]) if has_sent_gold else (None, None, None)

            row = {
                "question_id": ctx["qid"],
                "method": mname,
                "route": route,
                "pred": pred,
                "em": em,
                "f1": f1,
                "doc_r": dr,
                "doc_f1": df1,
                "sent_f1": sf1,
                "n_sents": len(used),
                "n_words": n_words,
                "clean_path_prec": clean_frac,
                "all_gold_extracted": ctx["all_gold_extracted"],
            }
            by_method[mname].append(row)
            if need_qa:
                pred_lines.append(json.dumps(row, ensure_ascii=False))

    # Build condition summary
    edge_det: dict[str, Any] = {}
    if ey:
        edge_det = {
            "n_edges": len(ey),
            "n_bad": sum(ey),
            "A2_lex": {**_pack_auc(ey, e_lex), **_bin_metrics(ey, e_lex_bin)},
            "A3_nli": {**_pack_auc(ey, e_nli), **_bin_metrics(ey, e_nli_bin)},
            "p_C": _pack_auc(ey, e_pc),
            "A2_or_A3_bin": _bin_metrics(ey, e_both_bin),
        }

    path_det: dict[str, Any] = {}
    if py:
        path_det = {
            "n_paths": len(py),
            "n_bad": sum(py),
            "1_minus_edge_min": _pack_auc(py, p_emin),
            "1_minus_g_p": _pack_auc(py, p_gp),
            "p_c_path": _pack_auc(py, p_pc),
            "1_minus_c_min": _pack_auc(py, p_cmin),
            "1_minus_c_geom": _pack_auc(py, p_cgeom),
        }

    e4_tm: dict[str, Any] = {}
    if ctype == "E4_bridge_conflation" and e4_pos_pairs:
        pos_sc = verifier.score_pairs(e4_pos_pairs)
        pos_rows = [
            (1, min(r1, r2), sc.p_entailment, sc.p_contradiction, min(r1, r2, sc.p_entailment))
            for (r1, r2), sc in zip(e4_pos_meta, pos_sc)
        ]
        pool = tm_clean_rows + pos_rows
        ty = [r[0] for r in pool]
        e4_tm = {
            "n_clean_fwd_fwd": len(tm_clean_rows),
            "n_conflated_fwd_fwd": len(pos_rows),
            "1_minus_edge_min": _pack_auc(ty, [1.0 - r[1] for r in pool]),
            "1_minus_g_p": _pack_auc(ty, [1.0 - r[2] for r in pool]),
            "p_c_path": _pack_auc(ty, [r[3] for r in pool]),
            "1_minus_c_min": _pack_auc(ty, [1.0 - r[4] for r in pool]),
        }

    methods_out: dict[str, Any] = {}
    for mname in ALL_METHODS:
        rows = by_method[mname]
        n = max(len(rows), 1)
        sel_precs = [r["clean_path_prec"] for r in rows if r["clean_path_prec"] is not None]
        entry: dict[str, Any] = {
            "doc_r": round(sum(r["doc_r"] for r in rows) / n, 4),
            "doc_f1": round(sum(r["doc_f1"] for r in rows) / n, 4),
            "sent_f1": round(sum(r["sent_f1"] for r in rows) / n, 4) if has_sent_gold else None,
            "fallback_rate": round(sum(1 for r in rows if r["route"] == "passage_fallback") / n, 4),
            "avg_sents": round(sum(r["n_sents"] for r in rows) / n, 2),
            "avg_words": round(sum(r["n_words"] for r in rows) / n, 1),
            "verified_path_prec": round(sum(sel_precs) / len(sel_precs), 4) if sel_precs else None,
            "n_graph_path_qs": len(sel_precs),
        }
        if need_qa and (mname in qa_methods):
            entry["em"] = round(sum(r["em"] for r in rows) / n, 4)
            entry["f1"] = round(sum(r["f1"] for r in rows) / n, 4)
            entry["abstain_rate"] = round(
                sum(1 for r in rows if "INSUFFICIENT EVIDENCE" in r["pred"].upper()) / n, 4
            )
        methods_out[mname] = entry

    summary = {
        "tag": tag,
        "dataset": ds,
        "corruption_type": ctype,
        "rate": rate,
        "seed": seed,
        "has_qa": need_qa,
        "qa_methods": sorted(qa_methods) if need_qa else [],
        "thresholds": {
            "tau_lex": args.tau_lex,
            "tau_e": args.tau_e,
            "tau_c": args.tau_c,
            "tau_contra": args.tau_contra,
        },
        "total_edges": total_edges,
        "total_applied": total_applied,
        "has_cand_qs": has_cand_cnt,
        "cand_doc_full_qs": cand_doc_full,
        "edge_detection": edge_det,
        "path_detection": path_det,
        "e4_template_matched": e4_tm,
        "methods": methods_out,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if need_qa and pred_lines:
        pred_path.write_text("\n".join(pred_lines) + "\n", encoding="utf-8")

    # Compact progress line
    extra = ""
    if edge_det:
        extra = (
            f" | edge AUROC: lex={edge_det['A2_lex']['auroc']} "
            f"nli={edge_det['A3_nli']['auroc']} pC={edge_det['p_C']['auroc']}"
        )
    elif e4_tm:
        extra = (
            f" | E4-TM AUROC: emin={e4_tm['1_minus_edge_min']['auroc']} "
            f"gp={e4_tm['1_minus_g_p']['auroc']} pC={e4_tm['p_c_path']['auroc']}"
        )
    if path_det:
        extra += (
            f" | path AUROC: emin={path_det['1_minus_edge_min']['auroc']} "
            f"gp={path_det['1_minus_g_p']['auroc']} pC={path_det['p_c_path']['auroc']}"
        )
    a1p = methods_out["A1_no_audit"]["verified_path_prec"]
    a6p = methods_out["A6_full_pathaudit"]["verified_path_prec"]
    extra += f" | VPP A1={a1p} A6={a6p}"
    print(f"[DONE] {tag:40s} ({summary['elapsed_s']:5.1f}s){extra}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--split", default="dev", choices=["dev", "train"])
    parser.add_argument("--dataset", default="both", choices=["both", "hotpotqa", "musique"])
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--types", nargs="+", default=ALL_TYPES)
    parser.add_argument("--rates", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--nli-batch-size", type=int, default=32)
    parser.add_argument("--max-selected-paths", type=int, default=3)
    parser.add_argument("--max-evidence-sents", type=int, default=15)
    parser.add_argument("--fallback-sents", type=int, default=15)
    parser.add_argument("--tau-lex", type=float, default=0.25)
    parser.add_argument("--tau-e", type=float, default=0.10)
    parser.add_argument("--tau-c", type=float, default=0.35)
    parser.add_argument("--tau-contra", type=float, default=0.30)
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument(
        "--qa-methods",
        nargs="+",
        default=["A1_no_audit", "A2_struct_only", "A3_edge_nli", "A4_joint_cmin", "A6_full_pathaudit", "B5_kg2rag_adapt_k15"],
    )
    parser.add_argument("--include-clean", action="store_true", help="Also write E0_clean at the locked thresholds.")
    args = parser.parse_args()

    llm = None if args.skip_generation else LocalLLMClient(base_url=args.base_url)
    verifier = NLIVerifier(device="cpu", batch_size=args.nli_batch_size)
    encoder = CachedEncoder(DenseEncoder())
    qa_methods = set(args.qa_methods)
    datasets = ["hotpotqa", "musique"] if args.dataset == "both" else [args.dataset]

    all_summaries: list[dict[str, Any]] = []
    for ds in datasets:
        print(f"\n=== Preparing {ds} ({args.split}, n={args.n}) ===", flush=True)
        ctxs, tm_clean = prepare_dataset_context(ds, args.split, args.n, encoder, verifier, args.fallback_sents)
        print(f"Prepared {len(ctxs)} Qs | clean fwd/fwd 2-hop paths={len(tm_clean)}", flush=True)

        if args.include_clean:
            all_summaries.append(
                run_condition(ds, "E0_clean", 0.0, 0, ctxs, tm_clean, encoder, verifier, llm, qa_methods, args)
            )
        for ctype in args.types:
            for rate in args.rates:
                for seed in args.seeds:
                    all_summaries.append(
                        run_condition(ds, ctype, rate, seed, ctxs, tm_clean, encoder, verifier, llm, qa_methods, args)
                    )

    # Aggregate all saved summary_*.json files across seeds
    out_dir = Path("artifacts/corrupted_graphs")
    saved = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_dir.glob("summary_*.json"))]
    grouped: dict[tuple[str, str, float], list[dict[str, Any]]] = defaultdict(list)
    for s in saved:
        grouped[(s["dataset"], s["corruption_type"], float(s["rate"]))].append(s)

    def _ms(vals: list[float | None]) -> dict[str, float | int | None]:
        clean = [v for v in vals if v is not None]
        if not clean:
            return {"mean": None, "std": None, "n": 0}
        return {
            "mean": round(statistics.mean(clean), 4),
            "std": round(statistics.pstdev(clean), 4) if len(clean) > 1 else 0.0,
            "n": len(clean),
        }

    agg: dict[str, Any] = {}
    for (ds, ctype, rate), items in sorted(grouped.items()):
        key = f"{ds}|{ctype}|r={rate:.2f}"
        agg[key] = {
            "n_seeds": len(items),
            "seeds": [it["seed"] for it in items],
            "edge_auroc_lex": _ms([it["edge_detection"].get("A2_lex", {}).get("auroc") for it in items]),
            "edge_auroc_nli": _ms([it["edge_detection"].get("A3_nli", {}).get("auroc") for it in items]),
            "edge_auroc_pC": _ms([it["edge_detection"].get("p_C", {}).get("auroc") for it in items]),
            "path_auroc_emin": _ms([it["path_detection"].get("1_minus_edge_min", {}).get("auroc") for it in items]),
            "path_auroc_gp": _ms([it["path_detection"].get("1_minus_g_p", {}).get("auroc") for it in items]),
            "path_auroc_pC": _ms([it["path_detection"].get("p_c_path", {}).get("auroc") for it in items]),
            "e4_tm_emin": _ms([it["e4_template_matched"].get("1_minus_edge_min", {}).get("auroc") for it in items]),
            "e4_tm_gp": _ms([it["e4_template_matched"].get("1_minus_g_p", {}).get("auroc") for it in items]),
            "e4_tm_pC": _ms([it["e4_template_matched"].get("p_c_path", {}).get("auroc") for it in items]),
            "methods": {
                m: {
                    "doc_r": _ms([it["methods"][m]["doc_r"] for it in items]),
                    "doc_f1": _ms([it["methods"][m]["doc_f1"] for it in items]),
                    "sent_f1": _ms([it["methods"][m]["sent_f1"] for it in items]),
                    "fallback_rate": _ms([it["methods"][m]["fallback_rate"] for it in items]),
                    "verified_path_prec": _ms([it["methods"][m]["verified_path_prec"] for it in items]),
                    "em": _ms([it["methods"][m].get("em") for it in items]),
                    "f1": _ms([it["methods"][m].get("f1") for it in items]),
                }
                for m in ALL_METHODS
            },
        }

    agg_path = Path(f"artifacts/evaluation/corruption_summary_{args.split}_{args.n}.json")
    agg_path.parent.mkdir(parents=True, exist_ok=True)
    agg_path.write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved aggregated corruption summary -> {agg_path}")
    print(f"NLI live={verifier.calls_live} cached={verifier.calls_cached} trunc={verifier.truncated_count}")
    if llm is not None:
        print(f"LLM live={llm.calls_live} cached={llm.calls_cached} tok={llm.total_completion_tokens}")


if __name__ == "__main__":
    main()