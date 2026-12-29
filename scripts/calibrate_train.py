from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audit.edge_audit import audit_edges
from src.audit.nli_verifier import NLIVerifier
from src.audit.path_audit import audit_paths, build_composed_hypothesis
from src.graph.corruption import apply_corruption
from src.graph.entity_linking import canonical_key, link_question_entities
from src.graph.graph_builder import build_evidence_graph
from src.graph.path_search import CandidatePath, retrieve_candidate_paths
from src.retrieval.hybrid import DenseEncoder

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def safe_auc(y: list[int], s: list[float]) -> tuple[float, float]:
    if len(set(y)) < 2:
        return 0.0, 0.0
    return round(float(roc_auc_score(y, s)), 4), round(float(average_precision_score(y, s)), 4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--nli-batch-size", type=int, default=32)
    parser.add_argument("--rate", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    verifier = NLIVerifier(device=args.device, batch_size=args.nli_batch_size)
    encoder = DenseEncoder()

    # Load train_25 graphs from both datasets
    all_recs: list[dict[str, Any]] = []
    for ds in ("hotpotqa", "musique"):
        p = Path(f"artifacts/extracted_edges/train_graphs_{ds}_25.jsonl")
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        all_recs.extend(rows)

    print(f"Loaded {len(all_recs)} train graphs for calibration (device={args.device}).", flush=True)

    # 1) Score all clean edges once + synthetic E1/E2/E3/E5 corrupted edges (deduped)
    edge_labels_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    clean_edge_pool: list[dict[str, Any]] = []
    e4_pos_paths: list[dict[str, Any]] = []
    e4_neg_paths: list[dict[str, Any]] = []

    for ridx, rec in enumerate(all_recs, 1):
        docs = rec["documents"]
        raw_edges = rec["edges"]
        g_clean, reg_clean, emap_clean = build_evidence_graph(raw_edges)
        elist_clean = [emap_clean[k] for k in sorted(emap_clean)]
        ea_clean = audit_edges(elist_clean, verifier, rho=0.5, use_doc_title=True)

        for e in elist_clean:
            aud = ea_clean[e.edge_id]
            clean_edge_pool.append(
                {
                    "ds": rec["dataset"],
                    "y": 0,  # 0 = clean, 1 = corrupted
                    "type": "clean",
                    "lex_corrupt": 0.0 if (e.subject_in_title_or_sent and e.object_in_title_or_sent) else 1.0,
                    "r_score": aud.r_score,
                    "p_e": aud.p_entailment,
                    "p_c": aud.p_contradiction,
                }
            )

        for ctype in ("E1_unsupported_insertion", "E2_endpoint_rewiring", "E3_provenance_mismatch", "E5_relation_swap"):
            cedges, _, _ = apply_corruption(raw_edges, docs, ctype, rate=args.rate, seed=args.seed)
            _, _, cemap = build_evidence_graph(cedges)
            only_bad = [e for e in cemap.values() if e.is_corrupted]
            caud = audit_edges(only_bad, verifier, rho=0.5, use_doc_title=True)
            for e in only_bad:
                aud = caud[e.edge_id]
                edge_labels_by_type[ctype].append(
                    {
                        "ds": rec["dataset"],
                        "y": 1,
                        "type": ctype,
                        "lex_corrupt": 0.0 if (e.subject_in_title_or_sent and e.object_in_title_or_sent) else 1.0,
                        "r_score": aud.r_score,
                        "p_e": aud.p_entailment,
                        "p_c": aud.p_contradiction,
                    }
                )

        # Controlled E4 2-hop pairs (conflated = 1) vs actual clean 2-hop cross-doc paths (= 0)
        _, merges, meta = apply_corruption(raw_edges, docs, "E4_bridge_conflation", rate=0.10, seed=args.seed)
        for pair in meta.get("e4_pairs", []):
            e1 = emap_clean.get(pair["edge_id_1"])
            e2 = emap_clean.get(pair["edge_id_2"])
            if e1 and e2:
                hyp = build_composed_hypothesis([e1, e2], directions=["fwd", "fwd"], mask_bridges=True)
                prem = f"{e1.source_doc_title}: {e1.source_sentence} {e2.source_doc_title}: {e2.source_sentence}"
                sc = verifier.score_pairs([(prem, hyp)])[0]
                r1, r2 = ea_clean[e1.edge_id].r_score, ea_clean[e2.edge_id].r_score
                e4_pos_paths.append(
                    {
                        "y": 1,
                        "edge_min": min(r1, r2),
                        "g_p": sc.p_entailment,
                        "c_min": min(r1, r2, sc.p_entailment),
                        "c_geom": (max(1e-6, r1) * max(1e-6, r2) * max(1e-6, sc.p_entailment)) ** (1.0 / 3.0),
                        "p_c_path": sc.p_contradiction,
                    }
                )

        seeds = link_question_entities(rec["question"], reg_clean)
        cpaths, _ = retrieve_candidate_paths(
            g_clean, emap_clean, seeds, rec["question"], min_hops=2, max_hops=2, beam_width=20, max_candidate_paths=10
        )
        for cp in cpaths[:4]:
            e1, e2 = cp.edges[0], cp.edges[1]
            hyp = build_composed_hypothesis([e1, e2], directions=cp.directions, mask_bridges=True)
            prem = f"{e1.source_doc_title}: {e1.source_sentence} {e2.source_doc_title}: {e2.source_sentence}"
            sc = verifier.score_pairs([(prem, hyp)])[0]
            r1, r2 = ea_clean[e1.edge_id].r_score, ea_clean[e2.edge_id].r_score
            e4_neg_paths.append(
                {
                    "y": 0,
                    "edge_min": min(r1, r2),
                    "g_p": sc.p_entailment,
                    "c_min": min(r1, r2, sc.p_entailment),
                    "c_geom": (max(1e-6, r1) * max(1e-6, r2) * max(1e-6, sc.p_entailment)) ** (1.0 / 3.0),
                    "p_c_path": sc.p_contradiction,
                }
            )

        if ridx % 10 == 0 or ridx == len(all_recs):
            print(f"  processed {ridx:02d}/{len(all_recs)} train graphs ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"\n=== TRAIN EDGE-LEVEL DETECTION (n_clean={len(clean_edge_pool)}) ===")
    edge_summary: dict[str, Any] = {}
    for ctype, bad_rows in edge_labels_by_type.items():
        pool = clean_edge_pool + bad_rows
        y = [r["y"] for r in pool]
        auc_lex, ap_lex = safe_auc(y, [r["lex_corrupt"] for r in pool])
        auc_nli, ap_nli = safe_auc(y, [1.0 - r["r_score"] for r in pool])
        auc_pc, ap_pc = safe_auc(y, [r["p_c"] for r in pool])
        edge_summary[ctype] = {
            "n_bad": len(bad_rows),
            "A2_lex": {"auroc": auc_lex, "auprc": ap_lex},
            "A3_nli_1_minus_r": {"auroc": auc_nli, "auprc": ap_nli},
            "p_contradiction": {"auroc": auc_pc, "auprc": ap_pc},
        }
        print(
            f"  {ctype:26s} (bad={len(bad_rows):3d}) | "
            f"A2_lex AUROC={auc_lex:.4f} AP={ap_lex:.4f} | "
            f"A3_nli AUROC={auc_nli:.4f} AP={ap_nli:.4f} | "
            f"p_C AUROC={auc_pc:.4f}"
        )

    # Pooled threshold sweep for tau_e (flag corrupted if r_score < tau_e)
    pooled = clean_edge_pool + [r for rows in edge_labels_by_type.values() for r in rows]
    y_all = [r["y"] for r in pooled]
    best_tau_e, best_f1 = 0.5, -1.0
    print("\n=== TRAIN TAU_E SWEEP (pooled E1+E2+E3+E5 vs clean) ===")
    for tau in [0.10, 0.20, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        pred = [1 if r["r_score"] < tau else 0 for r in pooled]
        f1 = f1_score(y_all, pred, zero_division=0)
        prec = precision_score(y_all, pred, zero_division=0)
        rec = recall_score(y_all, pred, zero_division=0)
        fpr = sum(1 for r, p in zip(pooled, pred) if r["y"] == 0 and p == 1) / len(clean_edge_pool)
        print(f"  tau_e={tau:.2f} | F1={f1:.4f} P={prec:.4f} R={rec:.4f} FPR={fpr:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_tau_e = tau

    # E4 controlled 2-hop path detection on train
    print(f"\n=== TRAIN E4 BRIDGE-CONFLATION DETECTION (conflated={len(e4_pos_paths)}, clean={len(e4_neg_paths)}) ===")
    e4_pool = e4_pos_paths + e4_neg_paths
    y_e4 = [r["y"] for r in e4_pool]
    e4_summary: dict[str, Any] = {}
    for col in ("edge_min", "g_p", "c_min", "c_geom"):
        auc, ap = safe_auc(y_e4, [1.0 - r[col] for r in e4_pool])
        e4_summary[col] = {"auroc": auc, "auprc": ap}
        print(f"  1 - {col:10s} | AUROC={auc:.4f} AP={ap:.4f}")
    auc_pc, ap_pc = safe_auc(y_e4, [r["p_c_path"] for r in e4_pool])
    e4_summary["p_c_path"] = {"auroc": auc_pc, "auprc": ap_pc}
    print(f"  p_c_path       | AUROC={auc_pc:.4f} AP={ap_pc:.4f}")

    # Sweep tau_c on E4 for c_min
    best_tau_c, best_e4_f1 = 0.50, -1.0
    print("\n=== TRAIN TAU_C SWEEP ON E4 (c_min < tau_c) ===")
    for tau in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]:
        pred = [1 if r["c_min"] < tau else 0 for r in e4_pool]
        f1 = f1_score(y_e4, pred, zero_division=0)
        prec = precision_score(y_e4, pred, zero_division=0)
        rec = recall_score(y_e4, pred, zero_division=0)
        print(f"  tau_c={tau:.2f} | F1={f1:.4f} P={prec:.4f} R={rec:.4f}")
        if f1 > best_e4_f1:
            best_e4_f1 = f1
            best_tau_c = tau

    # Choose non-redundant tau_contra (strictly below (1 - tau_c)/1.5 for edges, default 0.30)
    max_nonredundant_edge_pc = round((1.0 - best_tau_e) / 1.5, 4)
    rec_tau_contra = round(min(0.30, max(0.10, max_nonredundant_edge_pc - 0.05)), 2)

    cfg = {
        "calibrated_on": "train_25 (hotpotqa=25, musique=25)",
        "note": "Small train calibration set (50 Qs, 3647 clean edges); report as limitation.",
        "tau_lex": 0.25,
        "rho": 0.5,
        "tau_e": best_tau_e,
        "tau_c": best_tau_c,
        "tau_contra_edge_nonredundant": rec_tau_contra,
        "max_nonredundant_edge_pc_at_tau_e": max_nonredundant_edge_pc,
        "edge_summary": edge_summary,
        "e4_summary": e4_summary,
        "nli_live": verifier.calls_live,
        "nli_cached": verifier.calls_cached,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out = Path("configs/calibrated_thresholds.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"\nSaved calibrated thresholds -> {out}")
    print(f"Selected: tau_e={best_tau_e}, tau_c={best_tau_c}, tau_contra={rec_tau_contra} (max non-redundant={max_nonredundant_edge_pc})")


if __name__ == "__main__":
    main()
