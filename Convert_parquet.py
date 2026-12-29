import json
from pathlib import Path
import pyarrow.parquet as pq


def convert_shards(parquet_paths: list[Path], out_json: Path) -> None:
    records = []
    for p in parquet_paths:
        table = pq.read_table(p)
        for row in table.to_pylist():
            sf = row["supporting_facts"]
            ctx = row["context"]
            records.append({
                "_id": row["id"],
                "question": row["question"],
                "answer": row["answer"],
                "type": row["type"],
                "level": row["level"],
                "supporting_facts": [[t, int(s)] for t, s in zip(sf["title"], sf["sent_id"])],
                "context": [[t, list(sents)] for t, sents in zip(ctx["title"], ctx["sentences"])],
            })
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
    print(f"Wrote {len(records)} rows -> {out_json}")


convert_shards(
    [Path("data/hotpotqa/parquet/validation-00000-of-00001.parquet")],
    Path("data/hotpotqa/hotpot_dev_distractor_v1.json"),
)
convert_shards(
    [
        Path("data/hotpotqa/parquet/train-00000-of-00002.parquet"),
        Path("data/hotpotqa/parquet/train-00001-of-00002.parquet"),
    ],
    Path("data/hotpotqa/hotpot_train_v1.1.json"),
)