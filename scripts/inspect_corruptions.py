from __future__ import annotations

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT_DIR = Path("artifacts/corrupted_graphs")
METHODS = [
    "A1_no_audit",
    "A2_struct_only",
    "A3_edge_nli",
    "A4_joint_cmin",
    "A6_full_pathaudit",
    "A6_lex_nli",
    "B5_kg2rag_adapt_k15",
]


def _fmt(v: float | None) -> str:
    return "  —  " if v is None else f"{v:5.3f}"


def main() -> None:
    files = sorted(OUT_DIR.glob("summary_*_s42.json"))
    if not files:
        print("No seed-42 summary files found.")
        return

    print("=== EDGE DETECTION (seed=42, AUROC / AUPRC / bin F1 / FPR) ===")
    for p in files:
        s = json.loads(p.read_text(encoding="utf-8"))
        ed = s.get("edge_detection")
        if not ed:
            continue
        lx, nl, pc, bt = ed["A2_lex"], ed["A3_nli"], ed["p_C"], ed["A2_or_A3_bin"]
        print(
            f"{s['dataset']:8s} {s['corruption_type'][:2]:2s} r={s['rate']:.2f} "
            f"(bad={ed['n_bad']:4d}/{ed['n_edges']:5d}) | "
            f"lex={lx['auroc']:.3f}/{lx['auprc']:.3f} F1={lx['f1']:.3f} | "
            f"nli={nl['auroc']:.3f}/{nl['auprc']:.3f} F1={nl['f1']:.3f} FPR={nl['fpr']:.3f} | "
            f"pC={pc['auroc']:.3f}/{pc['auprc']:.3f} | "
            f"OR F1={bt['f1']:.3f} R={bt['r']:.3f} FPR={bt['fpr']:.3f}"
        )

    print("\n=== ROUTING & VPP COMPARISON AT r=0.10 AND r=0.20 (seed=42) ===")
    for ds in ("hotpotqa", "musique"):
        print(f"\n--- {ds.upper()} ---")
        for ctype in (
            "E1_unsupported_insertion",
            "E2_endpoint_rewiring",
            "E3_provenance_mismatch",
            "E4_bridge_conflation",
            "E5_relation_swap",
        ):
            for rate in (0.10, 0.20):
                fp = OUT_DIR / f"summary_{ds}_{ctype}_r{rate:.2f}_s42.json"
                if not fp.exists():
                    continue
                s = json.loads(fp.read_text(encoding="utf-8"))
                pd = s.get("path_detection", {})
                print(
                    f"  {ctype[:2]} r={rate:.2f} (bad_paths={pd.get('n_bad')}/{pd.get('n_paths')}, "
                    f"cand_doc_full={s.get('cand_doc_full_qs')}/150):"
                )
                for m in METHODS:
                    mm = s["methods"][m]
                    print(
                        f"    {m:20s} VPP={_fmt(mm['verified_path_prec'])} "
                        f"n_gp={mm['n_graph_path_qs']:3d} FB={mm['fallback_rate']*100:5.1f}% "
                        f"DocR={mm['doc_r']:.3f} DocF1={mm['doc_f1']:.3f}"
                        + (f" SentF1={mm['sent_f1']:.3f}" if mm["sent_f1"] is not None else "")
                    )


if __name__ == "__main__":
    main()