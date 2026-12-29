from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass(frozen=True)
class NLIScore:
    p_entailment: float
    p_contradiction: float
    p_neutral: float
    raw_token_len: int
    truncated: bool
    cached: bool


class NLIVerifier:
    """CPU DeBERTa NLI cross-encoder reading id2label dynamically with truncation logging."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        device: str = "cpu",
        cache_path: str | Path = "artifacts/evaluation/nli_cache.jsonl",
        batch_size: int = 8,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict[str, Any]] = {}
        self.calls_live = 0
        self.calls_cached = 0
        self.truncated_count = 0
        self._load_cache()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()

        self.max_len = int(getattr(self.model.config, "max_position_embeddings", 512))
        label_map = {str(v).lower(): int(k) for k, v in self.model.config.id2label.items()}
        for required in ("entailment", "contradiction", "neutral"):
            if required not in label_map:
                raise ValueError(f"Missing label '{required}' in id2label={self.model.config.id2label}")
        self.idx_e = label_map["entailment"]
        self.idx_c = label_map["contradiction"]
        self.idx_n = label_map["neutral"]

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        with self.cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if "key" in rec:
                        self._cache[rec["key"]] = rec
                except json.JSONDecodeError:
                    continue

    def _make_key(self, premise: str, hypothesis: str) -> str:
        raw = json.dumps({"m": self.model_name, "p": premise, "h": hypothesis}, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIScore]:
        if not pairs:
            return []
        results: list[NLIScore | None] = [None] * len(pairs)
        to_compute: dict[str, tuple[str, str]] = {}
        keys = [self._make_key(p, h) for p, h in pairs]

        for i, (k, pair) in enumerate(zip(keys, pairs)):
            if k in self._cache:
                rec = self._cache[k]
                self.calls_cached += 1
                results[i] = NLIScore(
                    p_entailment=float(rec["e"]),
                    p_contradiction=float(rec["c"]),
                    p_neutral=float(rec["n"]),
                    raw_token_len=int(rec["len"]),
                    truncated=bool(rec["trunc"]),
                    cached=True,
                )
            elif k not in to_compute:
                to_compute[k] = pair

        if to_compute:
            comp_keys = list(to_compute.keys())
            new_lines: list[str] = []
            for start in range(0, len(comp_keys), self.batch_size):
                bkeys = comp_keys[start : start + self.batch_size]
                premises = [to_compute[k][0] for k in bkeys]
                hyps = [to_compute[k][1] for k in bkeys]
                untrunc = self.tokenizer(premises, hyps, truncation=False, padding=False)
                raw_lens = [len(ids) for ids in untrunc["input_ids"]]
                enc = self.tokenizer(
                    premises,
                    hyps,
                    truncation=True,
                    max_length=self.max_len,
                    padding=True,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                with torch.no_grad():
                    probs = torch.softmax(self.model(**enc).logits, dim=-1).cpu().tolist()

                for k, prob, rlen in zip(bkeys, probs, raw_lens):
                    trunc = rlen > self.max_len
                    if trunc:
                        self.truncated_count += 1
                    self.calls_live += 1
                    rec = {
                        "key": k,
                        "e": round(float(prob[self.idx_e]), 6),
                        "c": round(float(prob[self.idx_c]), 6),
                        "n": round(float(prob[self.idx_n]), 6),
                        "len": int(rlen),
                        "trunc": trunc,
                        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                    self._cache[k] = rec
                    new_lines.append(json.dumps(rec))

            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write("\n".join(new_lines) + "\n")
                f.flush()

        for i, k in enumerate(keys):
            if results[i] is None:
                rec = self._cache[k]
                results[i] = NLIScore(
                    p_entailment=float(rec["e"]),
                    p_contradiction=float(rec["c"]),
                    p_neutral=float(rec["n"]),
                    raw_token_len=int(rec["len"]),
                    truncated=bool(rec["trunc"]),
                    cached=False,
                )
        return [r for r in results if r is not None]