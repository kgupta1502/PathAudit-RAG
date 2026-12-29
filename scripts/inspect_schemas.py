import json
from collections import Counter
from pathlib import Path
from typing import Any


def summarize_value(val: Any, max_len: int = 120) -> str:
    if isinstance(val, list):
        sample = repr(val[:2]) if val else "[]"
        if len(sample) > max_len:
            sample = sample[:max_len] + "...]"
        return f"list(len={len(val)}): {sample}"
    if isinstance(val, dict):
        return f"dict(keys={list(val.keys())})"
    s = repr(val)
    return f"{type(val).__name__}: {s[:max_len] + '...' if len(s) > max_len else s}"


def inspect_hotpot(path: Path) -> None:
    print(f"\n=== HOTPOTQA: {path} ===")
    if not path.exists():
        print("  [MISSING]")
        return
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Total records: {len(data)}")
    print("Keys & sample types (record 0):")
    for k, v in data[0].items():
        print(f"  - {k}: {summarize_value(v)}")
    print("Example context entry (first doc, first 2 sents):",
          data[0]["context"][0][0], "->", data[0]["context"][0][1][:2])
    print("Example supporting_facts:", data[0].get("supporting_facts"))
    types = Counter(row.get("type") for row in data)
    levels = Counter(row.get("level") for row in data)
    print("Question types:", dict(types), "| Levels:", dict(levels))
    n_docs = Counter(len(row["context"]) for row in data)
    print("Context doc count distribution:", dict(n_docs))


def inspect_musique(path: Path) -> None:
    print(f"\n=== MUSIQUE: {path} ===")
    if not path.exists():
        print("  [MISSING]")
        return
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    print(f"Total records: {len(rows)}")
    print("Keys & sample types (record 0):")
    for k, v in rows[0].items():
        print(f"  - {k}: {summarize_value(v)}")
    if rows[0].get("paragraphs"):
        print("Paragraph 0 keys:", list(rows[0]["paragraphs"][0].keys()))
        print("Paragraph 0 sample:", summarize_value(rows[0]["paragraphs"][0]["paragraph_text"], 180))
    if rows[0].get("question_decomposition"):
        print("Decomposition sample:", rows[0]["question_decomposition"])
    hops = Counter(len(r.get("question_decomposition", [])) for r in rows)
    answerable = Counter(r.get("answerable") for r in rows)
    n_paras = Counter(len(r.get("paragraphs", [])) for r in rows)
    print("Hop counts:", dict(sorted(hops.items())))
    print("Answerable counts:", dict(answerable))
    print("Paragraph count distribution (top 5):", n_paras.most_common(5))


if __name__ == "__main__":
    inspect_hotpot(Path("data/hotpotqa/hotpot_train_v1.1.json"))
    inspect_hotpot(Path("data/hotpotqa/hotpot_dev_distractor_v1.json"))
    inspect_musique(Path("data/musique/musique_ans_v1.0_train.jsonl"))
    inspect_musique(Path("data/musique/musique_ans_v1.0_dev.jsonl"))