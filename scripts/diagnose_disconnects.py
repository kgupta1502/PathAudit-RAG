import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.graph.entity_linking import canonical_key, link_question_entities
from src.graph.graph_builder import build_evidence_graph

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _pre_comma(name: str) -> str:
    return canonical_key(name.split(",")[0])


for ds in ("hotpotqa", "musique"):
    pred_path = Path(f"artifacts/predictions/proto_{ds}_3.jsonl")
    graph_path = Path(f"artifacts/evidence_graphs/proto_{ds}_3.jsonl")
    if not pred_path.exists() or not graph_path.exists():
        continue

    preds = {
        json.loads(line)["question_id"]: json.loads(line)
        for line in pred_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    for line in graph_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        g_rec = json.loads(line)
        qid = g_rec["question_id"]
        p_rec = preds.get(qid, {})
        if p_rec.get("route_reason") != "no_candidate_paths":
            continue

        _, reg, emap = build_evidence_graph(g_rec["edges"])
        seeds = link_question_entities(p_rec["question"], reg)
        print(f"\n[{ds.upper()}] {qid} | Q: {p_rec['question']}")
        print("  Seeds:", [(s, reg.entries[s].display_name) for s in seeds])

        keys = sorted(
            (ent.canonical_key, cid, ent.display_name)
            for cid, ent in reg.entries.items()
        )
        near = []
        for i, (k1, c1, n1) in enumerate(keys):
            pc1 = _pre_comma(n1)
            for k2, c2, n2 in keys[i + 1 :]:
                pc2 = _pre_comma(n2)
                if c1 != c2 and len(k1) >= 5 and (
                    k2.startswith(k1 + " ")
                    or (pc1 and pc1 == pc2 and len(pc1) >= 4)
                ):
                    near.append((n1, n2))

        print(f"  Nodes={len(keys)} | Edges={len(emap)} | Near-split pairs (first 12): {near[:12]}")
        for s in seeds[:4]:
            s_name = reg.entries[s].display_name
            touch = [e for e in emap.values() if e.subject_id == s or e.object_id == s]
            print(f"  Seed {s} ({s_name}) touches {len(touch)} edges:")
            for e in touch[:4]:
                print(f"    [{e.source_doc_id}] ({e.subject} | {e.relation} | {e.object})")
