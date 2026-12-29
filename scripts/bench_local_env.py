from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_hotpot


def get_ram_gb() -> dict[str, float]:
    if platform.system() == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return {
            "total_gb": round(stat.ullTotalPhys / (1024**3), 2),
            "avail_gb": round(stat.ullAvailPhys / (1024**3), 2),
        }
    return {}


def get_gpu_info() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception as exc:
        return f"unavailable ({exc})"


def bench_nli(model_name: str = "cross-encoder/nli-deberta-v3-small") -> dict[str, Any]:
    print(f"\n=== BENCH NLI (CPU): {model_name} ===")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.to("cpu")
    model.eval()
    load_s = time.perf_counter() - t0

    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    max_pos = int(getattr(model.config, "max_position_embeddings", 512))
    print(f"Loaded in {load_s:.2f}s | id2label={id2label} | max_pos={max_pos}")

    pairs = [
        ("Company A confirmed ownership of Subsidiary B.", "Company A owns Subsidiary B."),
        ("Company A sold Subsidiary B in 2019 and holds no stake.", "Company A owns Subsidiary B."),
        ("Company A announced quarterly earnings on Tuesday.", "Company A owns Subsidiary B."),
        (
            "Company A owns Subsidiary B. Subsidiary B acquired Company C in 2024.",
            "The entity owned by Company A acquired Company C.",
        ),
    ]

    def score_batch(batch: list[tuple[str, str]]) -> tuple[list[dict[str, float]], int]:
        premises = [p for p, _ in batch]
        hyps = [h for _, h in batch]
        enc_untrunc = tokenizer(premises, hyps, truncation=False, padding=False)
        n_trunc = sum(1 for ids in enc_untrunc["input_ids"] if len(ids) > max_pos)
        enc = tokenizer(premises, hyps, truncation=True, max_length=max_pos, padding=True, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, dim=-1).tolist()
        out = [{id2label[i]: round(prob[i], 4) for i in range(len(prob))} for prob in probs]
        return out, n_trunc

    sanity_scores, n_trunc = score_batch(pairs)
    for (p, h), sc in zip(pairs, sanity_scores):
        print(f"  P: {p[:60]}... | H: {h} -> {sc}")

    bench_pairs = pairs * 8  # 32 pairs
    t1 = time.perf_counter()
    for pair in bench_pairs:
        score_batch([pair])
    bs1_ms = (time.perf_counter() - t1) * 1000 / len(bench_pairs)

    t2 = time.perf_counter()
    for i in range(0, len(bench_pairs), 8):
        score_batch(bench_pairs[i : i + 8])
    bs8_ms = (time.perf_counter() - t2) * 1000 / len(bench_pairs)
    print(f"Latency: bs=1 -> {bs1_ms:.1f} ms/pair | bs=8 -> {bs8_ms:.1f} ms/pair | trunc={n_trunc}")

    return {
        "model": model_name,
        "load_s": round(load_s, 2),
        "id2label": id2label,
        "max_position_embeddings": max_pos,
        "sanity": sanity_scores,
        "ms_per_pair_bs1": round(bs1_ms, 2),
        "ms_per_pair_bs8": round(bs8_ms, 2),
    }


def bench_embeddings(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> dict[str, Any]:
    print(f"\n=== BENCH EMBEDDINGS (CPU): {model_name} ===")
    t0 = time.perf_counter()
    model = SentenceTransformer(model_name, device="cpu")
    load_s = time.perf_counter() - t0
    dim = model.get_sentence_embedding_dimension()
    max_len = model.max_seq_length
    print(f"Loaded in {load_s:.2f}s | dim={dim} | max_seq_length={max_len}")

    sentences = [f"Entity {i} was founded in City {i % 10} and acquired Firm {i + 1}." for i in range(100)]
    hp = Path("data/hotpotqa/hotpot_dev_distractor_v1.json")
    if hp.exists():
        exs, _ = load_hotpot(hp, split="distractor_dev", limit=10)
        real = [s.text for e in exs for d in e.documents for s in d.sentences][:100]
        if len(real) >= 50:
            sentences = real

    t1 = time.perf_counter()
    vecs = model.encode(sentences, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    elapsed = time.perf_counter() - t1
    rate = len(sentences) / max(elapsed, 1e-6)
    print(f"Encoded {len(sentences)} sents in {elapsed:.2f}s ({rate:.1f} sent/s) | shape={vecs.shape}")
    return {
        "model": model_name,
        "load_s": round(load_s, 2),
        "dim": int(dim),
        "max_seq_length": int(max_len),
        "sentences_per_s": round(rate, 1),
    }


def bench_llm_server(base_url: str, n_paragraphs: int = 5) -> dict[str, Any]:
    print(f"\n=== BENCH LLAMA.CPP SERVER: {base_url} ===")
    base = base_url.rstrip("/")
    try:
        mresp = requests.get(f"{base}/v1/models", timeout=5)
        mresp.raise_for_status()
        models_info = mresp.json()
        model_id = models_info["data"][0]["id"] if models_info.get("data") else "local"
        print(f"Connected. Active model: {model_id}")
    except Exception as exc:
        print(f"[SKIP] Server unreachable at {base}: {exc}")
        return {"reachable": False, "error": str(exc)}

    hp = Path("data/hotpotqa/hotpot_dev_distractor_v1.json")
    docs = []
    if hp.exists():
        exs, _ = load_hotpot(hp, split="distractor_dev", limit=3)
        for ex in exs:
            for d in ex.documents:
                if len(d.sentences) >= 2:
                    docs.append(d)
                if len(docs) >= n_paragraphs:
                    break
            if len(docs) >= n_paragraphs:
                break

    latencies: list[float] = []
    out_tokens: list[int] = []
    parse_ok = 0
    saw_think = 0
    valid_sid_triples = 0
    total_triples = 0

    for d in docs:
        sent_block = "\n".join(f"[{s.sent_id}] {s.text}" for s in d.sentences)
        valid_ids = {s.sent_id for s in d.sentences}
        prompt = (
            "Extract explicit factual triples from the sentences below. "
            "Return ONLY a JSON array of objects with exact keys: "
            "subject, relation, object, source_sentence_id, source_sentence. "
            "Do not include markdown fences or extra text.\n\n"
            f"Title: {d.title}\n{sent_block}"
        )
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 512,
        }
        t0 = time.perf_counter()
        resp = requests.post(f"{base}/v1/chat/completions", json=payload, timeout=120)
        resp.raise_for_status()
        dt = time.perf_counter() - t0
        data = resp.json()
        raw = data["choices"][0]["message"].get("content", "") or ""
        usage = data.get("usage", {})
        c_toks = int(usage.get("completion_tokens", 0))
        latencies.append(dt)
        out_tokens.append(c_toks)

        if "<think>" in raw:
            saw_think += 1
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.MULTILINE).strip()

        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                parse_ok += 1
                for item in parsed:
                    total_triples += 1
                    if isinstance(item, dict) and item.get("source_sentence_id") in valid_ids:
                        valid_sid_triples += 1
        except Exception:
            pass
        print(f"  {d.title[:35]:35s} | {dt:.2f}s | out_tok={c_toks} | raw_len={len(raw)}")

    avg_s = sum(latencies) / max(len(latencies), 1)
    tot_tok = sum(out_tokens)
    tot_s = sum(latencies)
    tok_s = tot_tok / max(tot_s, 1e-6)
    print(
        f"Summary: avg={avg_s:.2f}s/para | {tok_s:.1f} tok/s | "
        f"json_ok={parse_ok}/{len(docs)} | valid_sid={valid_sid_triples}/{total_triples} | "
        f"think_tags={saw_think}/{len(docs)}"
    )
    # Full context extraction estimate: HotpotQA (10 docs/Q) + MuSiQue (20 paras/Q) = 30 paras/Q
    est_hours = {
        f"N={n}_full_30p": round((n * 30 * avg_s) / 3600, 2) for n in (25, 100, 200, 500)
    }
    est_hours_capped = {
        f"N={n}_top10_20p": round((n * 20 * avg_s) / 3600, 2) for n in (25, 100, 200, 500)
    }
    print("Projected extraction hours (no dedup, full 10+20 paras/Q):", est_hours)
    print("Projected extraction hours (MuSiQue pre-filtered top-10, 10+10 paras/Q):", est_hours_capped)

    return {
        "reachable": True,
        "model_id": model_id,
        "n_paragraphs": len(docs),
        "avg_s_per_para": round(avg_s, 3),
        "gen_tok_per_s": round(tok_s, 1),
        "json_parse_ok": parse_ok,
        "valid_sid_triples": valid_sid_triples,
        "total_triples": total_triples,
        "saw_think_tags": saw_think,
        "est_hours_full_30p": est_hours,
        "est_hours_capped_20p": est_hours_capped,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--n-paragraphs", type=int, default=5)
    args = parser.parse_args()

    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "cuda_available_in_torch": torch.cuda.is_available(),
        "ram": get_ram_gb(),
        "gpu": get_gpu_info(),
        "nli": bench_nli(),
        "embeddings": bench_embeddings(),
        "llm_server": bench_llm_server(args.base_url, args.n_paragraphs),
    }
    out = Path("artifacts/evaluation/env_benchmark.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark report -> {out}")


if __name__ == "__main__":
    main()