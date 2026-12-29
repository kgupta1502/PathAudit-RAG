from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.metrics import paired_bootstrap_ci

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_preds(ds: str, split: str = "dev", n: int = 150) -> dict[str, dict[str, dict[str, Any]]]:
    p = Path(f"artifacts/predictions/clean_{split}_{ds}_{n}.jsonl")
    by_m: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            by_m[r["method"]][r["question_id"]] = r
    return by_m


def random_fallback_control(
    a1: dict[str, dict[str, Any]],
    fb: dict[str, dict[str, Any]],
    target_fb_count: int,
    qids: list[str],
    metric: str,
    n_draws: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Keep A1 fallback on no-path Qs; randomly drop extra Qs from path-bearing pool to B3_k15."""
    s_path = [q for q in qids if a1[q]["route"] == "graph_path"]
    s_none = [q for q in qids if a1[q]["route"] != "graph_path"]
    k_extra = max(0, min(len(s_path), target_fb_count - len(s_none)))
    rng = random.Random(seed)
    vals = []
    for _ in range(n_draws):
        dropped = set(rng.sample(s_path, k_extra))
        total = 0.0
        for q in qids:
            total += fb[q][metric] if (q in dropped or q not in s_path) else a1[q][metric]
        vals.append(total / len(qids))
    vals.sort()
    return sum(vals) / len(vals), vals[int(0.025 * n_draws)], vals[int(0.975 * n_draws)]


def main() -> None:
    print(f"torch={torch.__version__} | cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  device={torch.cuda.get_device_name(0)}")

    summ_path = Path("artifacts/evaluation/clean_summary_dev_150.json")
    if summ_path.exists():
        summ = json.loads(summ_path.read_text(encoding="utf-8"))
        print(
            f"\nSummary counters: nli_live={summ.get('nli_calls_live')} "
            f"nli_cached={summ.get('nli_calls_cached')} "
            f"nli_trunc={summ.get('nli_truncated_total')} | "
            f"llm_live={summ.get('llm_calls_live')} "
            f"llm_cached={summ.get('llm_calls_cached')} "
            f"llm_tok={summ.get('llm_completion_tokens')}"
        )
        for ds in ("hotpotqa", "musique"):
            dinfo = summ.get("datasets", {}).get(ds, {})
            print(f"  {ds}: elapsed={dinfo.get('elapsed_s')}s | path_recall_stats={dinfo.get('path_recall_stats')}")

    for ds in ("hotpotqa", "musique"):
        by_m = load_preds(ds)
        qids = sorted(by_m["A1_no_audit"].keys())
        a1 = by_m["A1_no_audit"]
        fb = by_m["B3_hybrid_k15"]

        print(f"\n================ {ds.upper()} DEEP ANALYSIS (N={len(qids)}) ================")

        print("\n1) Selective Routing vs. Random-Fallback Control (matched FB count):")
        for m in ("A2_struct_only", "A3_edge_nli", "A4_joint_cgeom", "A4_joint_cmin"):
            k_fb = sum(1 for q in qids if by_m[m][q]["route"] == "passage_fallback")
            obs_f1 = sum(by_m[m][q]["f1"] for q in qids) / len(qids)
            rmean, rlo, rhi = random_fallback_control(a1, fb, k_fb, qids, "f1")
            obs_em = sum(by_m[m][q]["em"] for q in qids) / len(qids)
            emean, elo, ehi = random_fallback_control(a1, fb, k_fb, qids, "em")
            print(
                f"  {m:16s} FB={k_fb:3d}/{len(qids)} | "
                f"F1={obs_f1:.3f} vs rand={rmean:.3f} [{rlo:.3f},{rhi:.3f}] (diff={obs_f1-rmean:+.3f}) | "
                f"EM={obs_em:.3f} vs rand={emean:.3f} [{elo:.3f},{ehi:.3f}]"
            )

        print("\n2) Conditional Breakdown on A4_joint_cmin Routes (vs B3_hybrid_k15 on SAME Qs):")
        gp_q = [q for q in qids if by_m["A4_joint_cmin"][q]["route"] == "graph_path"]
        fb_q = [q for q in qids if by_m["A4_joint_cmin"][q]["route"] != "graph_path"]
        for label, sub in (("graph_path", gp_q), ("fallback", fb_q)):
            if not sub:
                continue
            a4_f1 = sum(by_m["A4_joint_cmin"][q]["f1"] for q in sub) / len(sub)
            b3_f1 = sum(fb[q]["f1"] for q in sub) / len(sub)
            a1_f1 = sum(a1[q]["f1"] for q in sub) / len(sub)
            avg_s = sum(by_m["A4_joint_cmin"][q]["n_sents"] for q in sub) / len(sub)
            print(
                f"  {label:12s} (n={len(sub):3d}, avg_sents={avg_s:4.1f}): "
                f"A4_F1={a4_f1:.3f} | A1_F1={a1_f1:.3f} | B3_k15_F1={b3_f1:.3f}"
            )

        print("\n3) Paired Bootstrap 95% CIs (F1 delta = A - B):")
        pairs = [
            ("A4_joint_cmin", "A1_no_audit"),
            ("A4_joint_cmin", "A2_struct_only"),
            ("A4_joint_cmin", "A3_edge_nli"),
            ("A4_joint_cmin", "A4_joint_cgeom"),
            ("A4_joint_cmin", "B3_hybrid_k6"),
            ("A4_joint_cmin", "B5_kg2rag_adapt_k15"),
            ("A4_joint_cmin", "B3_hybrid_k15"),
            ("A3_edge_nli", "A1_no_audit"),
        ]
        for ma, mb in pairs:
            va = [by_m[ma][q]["f1"] for q in qids]
            vb = [by_m[mb][q]["f1"] for q in qids]
            ci = paired_bootstrap_ci(va, vb, n_boot=2000, seed=42)
            print(
                f"  {ma:18s} - {mb:19s}: "
                f"dF1={ci['delta']:+.4f} [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}] p={ci['p_approx']:.4f}"
            )

        print("\n4) Stratification (F1):")
        key = "question_type" if ds == "hotpotqa" else "n_hops"
        buckets: dict[str, list[str]] = defaultdict(list)
        for q in qids:
            buckets[str(by_m["A4_joint_cmin"][q].get(key))].append(q)
        for bk in sorted(buckets):
            sub = buckets[bk]
            row = f"  {key}={bk:10s} (n={len(sub):3d}): "
            for m in ("B3_hybrid_k15", "B5_kg2rag_adapt_k15", "A1_no_audit", "A3_edge_nli", "A4_joint_cmin"):
                row += f"{m.split('_')[0]}={sum(by_m[m][q]['f1'] for q in sub)/len(sub):.3f}  "
            print(row)


if __name__ == "__main__":
    main()
