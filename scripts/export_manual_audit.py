from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audit.path_audit import build_composed_hypothesis
from src.extraction.provenance import EdgeRecord
from src.graph.corruption import apply_corruption

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EDGE_FIELDS = set(EdgeRecord.__dataclass_fields__.keys())


def to_edge_record(d: dict[str, Any]) -> EdgeRecord:
    return EdgeRecord(**{k: d[k] for k in EDGE_FIELDS if k in d})


def main() -> None:
    rng = random.Random(2026)
    edge_items: list[dict[str, Any]] = []
    path_items: list[dict[str, Any]] = []

    for ds in ("hotpotqa", "musique"):
        gpath = Path(f"artifacts/extracted_edges/dev_graphs_{ds}_150.jsonl")
        cpath = Path(f"artifacts/candidate_paths/clean_scored_dev_{ds}_150.jsonl")
        graphs = [json.loads(l) for l in gpath.read_text(encoding="utf-8").splitlines() if l.strip()]
        scored = {
            json.loads(l)["question_id"]: json.loads(l)
            for l in cpath.read_text(encoding="utf-8").splitlines()
            if l.strip()
        }

        buckets: dict[str, list[dict[str, Any]]] = {
            "clean_high_ent": [],
            "clean_neutral_or_mid": [],
            "clean_low_or_contra": [],
            "E1": [],
            "E2": [],
            "E3": [],
            "E5": [],
        }
        clean_paths_pool: list[dict[str, Any]] = []
        e4_paths_pool: list[dict[str, Any]] = []

        for rec in graphs:
            qid = rec["question_id"]
            sc = scored.get(qid, {})
            ea = sc.get("edge_audits", {})
            emap = {e["edge_id"]: e for e in rec["edges"]}

            for e in rec["edges"]:
                aud = ea.get(e["edge_id"])
                if not aud:
                    continue
                pe, pc, pn = aud["p_entailment"], aud["p_contradiction"], aud["p_neutral"]
                entry = {
                    "dataset": ds,
                    "question_id": qid,
                    "doc_title": e.get("source_doc_title", ""),
                    "source_sentence": e["source_sentence"],
                    "claim": e["claim"],
                    "origin": "clean",
                    "p_e": pe,
                    "p_c": pc,
                    "p_n": pn,
                }
                if pe >= 0.85:
                    buckets["clean_high_ent"].append(entry)
                elif pc >= 0.50 or pe < 0.25:
                    buckets["clean_low_or_contra"].append(entry)
                else:
                    buckets["clean_neutral_or_mid"].append(entry)

            for short, ctype in (
                ("E1", "E1_unsupported_insertion"),
                ("E2", "E2_endpoint_rewiring"),
                ("E3", "E3_provenance_mismatch"),
                ("E5", "E5_relation_swap"),
            ):
                cedges, _, _ = apply_corruption(rec["edges"], rec["documents"], ctype, rate=0.05, seed=42)
                for e in cedges:
                    if e.get("is_corrupted"):
                        buckets[short].append(
                            {
                                "dataset": ds,
                                "question_id": qid,
                                "doc_title": e.get("source_doc_title", ""),
                                "source_sentence": e["source_sentence"],
                                "claim": e["claim"],
                                "origin": short,
                                "p_e": None,
                                "p_c": None,
                                "p_n": None,
                            }
                        )

            for pa in sc.get("path_audits", [])[:2]:
                if pa.get("n_hops") in (2, 3):
                    smap = {s["sent_id"]: s for d in rec["documents"] for s in d["sentences"]}
                    ev = " || ".join(
                        f"[{sid} | {smap[sid]['doc_title']}] {smap[sid]['text']}"
                        for sid in pa["evidence_sent_ids"]
                        if sid in smap
                    )
                    clean_paths_pool.append(
                        {
                            "dataset": ds,
                            "question_id": qid,
                            "evidence_sentences": ev,
                            "composed_hypothesis": pa["composed_hypothesis"],
                            "origin": f"clean_{pa['n_hops']}hop",
                            "g_p": pa["g_path_entailment"],
                            "edge_min": pa["edge_only_min"],
                        }
                    )

            _, _, meta = apply_corruption(rec["edges"], rec["documents"], "E4_bridge_conflation", rate=0.05, seed=42)
            for pair in meta.get("e4_pairs", [])[:2]:
                e1 = emap.get(pair["edge_id_1"])
                e2 = emap.get(pair["edge_id_2"])
                if e1 and e2:
                    er1, er2 = to_edge_record(e1), to_edge_record(e2)
                    hyp = build_composed_hypothesis([er1, er2], directions=["fwd", "fwd"], mask_bridges=True)
                    ev = (
                        f"[{er1.source_sent_id} | {er1.source_doc_title}] {er1.source_sentence} || "
                        f"[{er2.source_sent_id} | {er2.source_doc_title}] {er2.source_sentence}"
                    )
                    e4_paths_pool.append(
                        {
                            "dataset": ds,
                            "question_id": qid,
                            "evidence_sentences": ev,
                            "composed_hypothesis": hyp,
                            "origin": "E4_conflated",
                            "g_p": None,
                            "edge_min": None,
                        }
                    )

        quotas = {
            "clean_high_ent": 30,
            "clean_neutral_or_mid": 15,
            "clean_low_or_contra": 15,
            "E1": 10,
            "E2": 10,
            "E3": 10,
            "E5": 10,
        }
        for bname, qn in quotas.items():
            pool = buckets[bname]
            rng.shuffle(pool)
            edge_items.extend(pool[:qn])

        rng.shuffle(clean_paths_pool)
        rng.shuffle(e4_paths_pool)
        path_items.extend(clean_paths_pool[:10])
        path_items.extend(e4_paths_pool[:10])

    rng.shuffle(edge_items)
    rng.shuffle(path_items)

    out_dir = Path("artifacts/evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "manual_audit_edges_blind.csv").open("w", encoding="utf-8-sig", newline="") as fcsv, \
         (out_dir / "manual_audit_edges_key.jsonl").open("w", encoding="utf-8") as fkey:
        w = csv.writer(fcsv)
        w.writerow(["item_id", "dataset", "doc_title", "source_sentence", "claim", "label (ENTAILED/CONTRADICTED/NEUTRAL)", "notes"])
        for i, it in enumerate(edge_items, 1):
            iid = f"ME{i:03d}"
            w.writerow([iid, it["dataset"], it["doc_title"], it["source_sentence"], it["claim"], "", ""])
            fkey.write(json.dumps({"item_id": iid, **it}, ensure_ascii=False) + "\n")

    with (out_dir / "manual_audit_paths_blind.csv").open("w", encoding="utf-8-sig", newline="") as fcsv, \
         (out_dir / "manual_audit_paths_key.jsonl").open("w", encoding="utf-8") as fkey:
        w = csv.writer(fcsv)
        w.writerow(["item_id", "dataset", "evidence_sentences", "composed_hypothesis", "label (VALID/INVALID_BRIDGE/INVALID_OTHER/UNGRAMMATICAL)", "notes"])
        for i, it in enumerate(path_items, 1):
            iid = f"MP{i:03d}"
            w.writerow([iid, it["dataset"], it["evidence_sentences"], it["composed_hypothesis"], "", ""])
            fkey.write(json.dumps({"item_id": iid, **it}, ensure_ascii=False) + "\n")

    print(f"Exported {len(edge_items)} blind edge pairs -> {out_dir / 'manual_audit_edges_blind.csv'}")
    print(f"Exported {len(path_items)} blind path pairs -> {out_dir / 'manual_audit_paths_blind.csv'}")
    print("Keep *_key.jsonl closed until annotation is finished!")


if __name__ == "__main__":
    main()
