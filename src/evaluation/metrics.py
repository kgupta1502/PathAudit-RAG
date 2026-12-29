from __future__ import annotations

import random
import re
import string
from collections import Counter
from typing import Sequence

from sklearn.metrics import average_precision_score, roc_auc_score


def normalize_answer(s: str) -> str:
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def compute_em_f1(pred: str, golds: Sequence[str]) -> tuple[float, float]:
    p_norm = normalize_answer(pred)
    p_toks = p_norm.split()
    best_em, best_f1 = 0.0, 0.0
    for g in golds:
        g_norm = normalize_answer(g)
        if p_norm == g_norm:
            best_em = 1.0
        g_toks = g_norm.split()
        if not p_toks or not g_toks:
            f1 = float(p_toks == g_toks)
        else:
            common = sum((Counter(p_toks) & Counter(g_toks)).values())
            f1 = (2.0 * common / (len(p_toks) + len(g_toks))) if common else 0.0
        if f1 > best_f1:
            best_f1 = f1
    return best_em, round(best_f1, 6)


def compute_prf(pred_ids: set[str], gold_ids: set[str]) -> tuple[float, float, float]:
    if not gold_ids or not pred_ids:
        return 0.0, 0.0, 0.0
    tp = len(pred_ids & gold_ids)
    prec = tp / len(pred_ids)
    rec = tp / len(gold_ids)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return round(prec, 6), round(rec, 6), round(f1, 6)


def safe_auroc_auprc(y_true: Sequence[int], y_score: Sequence[float]) -> tuple[float | None, float | None]:
    if len(y_true) < 2 or len(set(y_true)) < 2:
        return None, None
    return (
        round(float(roc_auc_score(y_true, y_score)), 6),
        round(float(average_precision_score(y_true, y_score)), 6),
    )


def robustness_retention(m_corrupt: float, m_clean: float) -> float | None:
    if m_clean <= 0.0:
        return None
    return round((m_corrupt / m_clean) * 100.0, 2)


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for mean(A - B)."""
    assert len(vals_a) == len(vals_b) and len(vals_a) > 0
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    n = len(diffs)
    obs = sum(diffs) / n
    rng = random.Random(seed)
    boot = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boot.append(s)
    boot.sort()
    lo = boot[int(0.025 * n_boot)]
    hi = boot[int(0.975 * n_boot)]
    p_two = 2.0 * min(
        sum(1 for x in boot if x <= 0.0) / n_boot,
        sum(1 for x in boot if x >= 0.0) / n_boot,
    )
    return {
        "delta": round(obs, 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "p_approx": round(min(1.0, p_two), 4),
    }
