from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import QuestionExample, load_hotpot, load_musique, stratified_sample
from src.extraction.local_llm import LocalLLMClient
from src.extraction.triple_extractor import extract_document_triples
from src.graph.graph_builder import build_evidence_graph, serialize_graph
from src.retrieval.hybrid import DenseEncoder, rank_documents_bm25, rank_documents_dense

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def fuse_rrf(
    bm25_ranked: list[tuple[str, float]],
    dense_ranked: list[tuple[str, float]],
    rrf_k: int = 60,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = {did: 0.0 for did, _ in bm25_ranked}
    for rank, (did, _) in enumerate(bm25_ranked, start=1):
        scores[did] = scores.get(did, 0.0) + 1.0 / (rrf_k + rank)
    for rank, (did, _) in enumerate(dense_ranked, start=1):
        scores[did] = scores.get(did, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def load_done_qids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                done.add(str(json.loads(line)["question_id"]))
            except Exception:
                continue
    return done


def extract_split(
    dataset_name: str,
    examples: list[QuestionExample],
    split_tag: str,
    out_path: Path,
    llm: LocalLLMClient,
    encoder: DenseEncoder,
    top_docs: int,
    max_extract_tokens: int,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_qids(out_path)
    t0_all = time.perf_counter()
    newly_done = 0
    parse_failed = 0
    repaired = 0
    edges_new = 0

    with out_path.open("a", encoding="utf-8") as fout:
        for idx, ex in enumerate(examples, start=1):
            if ex.question_id in done:
                if idx % 25 == 0 or idx == len(examples):
                    print(f"[{dataset_name}:{split_tag} {idx:03d}/{len(examples)}] skipped (already saved)", flush=True)
                continue

            tq0 = time.perf_counter()
            inf = ex.to_inference_dict()
            dmap = ex.document_map()

            bm25_r = rank_documents_bm25(ex.question, ex.documents)
            dense_r = rank_documents_dense(ex.question, ex.documents, encoder)
            hybrid_r = fuse_rrf(bm25_r, dense_r)

            use_k = min(top_docs, len(ex.documents))
            ext_doc_ids = [did for did, _ in hybrid_r[:use_k]]

            raw_edges: list[dict[str, Any]] = []
            diags: list[dict[str, Any]] = []
            for did in ext_doc_ids:
                triples, ddiag = extract_document_triples(
                    dmap[did],
                    llm,
                    max_tokens=max_extract_tokens,
                )
                raw_edges.extend(triples)
                diags.append(ddiag)

            _, _, edge_map = build_evidence_graph(raw_edges)
            edges_ser = serialize_graph(edge_map)

            n_pf = sum(1 for d in diags if d["parse_failed"])
            n_rp = sum(1 for d in diags if d["json_repaired"])
            parse_failed += n_pf
            repaired += n_rp
            edges_new += len(edges_ser)
            newly_done += 1

            dt = round(time.perf_counter() - tq0, 3)
            rec = {
                "dataset": inf["dataset"],
                "split": inf["split"],
                "question_id": inf["question_id"],
                "question": inf["question"],
                "documents": inf["documents"],
                "bm25_doc_ids": [did for did, _ in bm25_r],
                "dense_doc_ids": [did for did, _ in dense_r],
                "hybrid_doc_ids": [did for did, _ in hybrid_r],
                "extracted_doc_ids": ext_doc_ids,
                "edges": edges_ser,
                "extract_diags": diags,
                "elapsed_s": dt,
            }
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            fout.write(line)
            fout.flush()

            print(
                f"[{dataset_name}:{split_tag} {idx:03d}/{len(examples)}] "
                f"edges={len(edges_ser):02d} pf={n_pf} rep={n_rp} {dt:.1f}s",
                flush=True,
            )

    return {
        "dataset": dataset_name,
        "split_tag": split_tag,
        "out_path": str(out_path),
        "total_target": len(examples),
        "already_done": len(done),
        "newly_done": newly_done,
        "elapsed_new_s": round(time.perf_counter() - t0_all, 2),
        "new_parse_failed": parse_failed,
        "new_json_repaired": repaired,
        "new_edges_total": edges_new,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--split", choices=["dev", "train"], default="dev")
    parser.add_argument("--dataset", choices=["both", "hotpotqa", "musique"], default="both")
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hotpot-top-docs", type=int, default=10)
    parser.add_argument("--musique-top-docs", type=int, default=10)
    parser.add_argument("--max-extract-tokens", type=int, default=448)
    args = parser.parse_args()

    llm = LocalLLMClient(base_url=args.base_url)
    encoder = DenseEncoder()

    if args.split == "dev":
        hp_file, hp_tag = "data/hotpotqa/hotpot_dev_distractor_v1.json", "distractor_dev"
        mq_file, mq_tag = "data/musique/musique_ans_v1.0_dev.jsonl", "ans_dev"
    else:
        hp_file, hp_tag = "data/hotpotqa/hotpot_train_v1.1.json", "distractor_train"
        mq_file, mq_tag = "data/musique/musique_ans_v1.0_train.jsonl", "ans_train"

    manifest: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "python": sys.version,
        "platform": platform.platform(),
        "model": llm.model,
        "embed_model": encoder.model_name,
        "args": vars(args),
        "datasets": {},
    }

    targets: list[tuple[str, list[QuestionExample], str, int]] = []
    if args.dataset in ("both", "hotpotqa"):
        hp_all, _ = load_hotpot(hp_file, split=hp_tag)
        hp_samp = stratified_sample(hp_all, n=args.n, seed=args.seed)
        del hp_all
        gc.collect()
        targets.append(("hotpotqa", hp_samp, hp_tag, args.hotpot_top_docs))

    if args.dataset in ("both", "musique"):
        mq_all, _ = load_musique(mq_file, split=mq_tag)
        mq_samp = stratified_sample(mq_all, n=args.n, seed=args.seed)
        del mq_all
        gc.collect()
        targets.append(("musique", mq_samp, mq_tag, args.musique_top_docs))

    for ds_name, samp, stag, top_k in targets:
        out_path = Path(f"artifacts/extracted_edges/{args.split}_graphs_{ds_name}_{args.n}.jsonl")
        summary = extract_split(
            dataset_name=ds_name,
            examples=samp,
            split_tag=stag,
            out_path=out_path,
            llm=llm,
            encoder=encoder,
            top_docs=top_k,
            max_extract_tokens=args.max_extract_tokens,
        )
        summary["question_ids"] = [ex.question_id for ex in samp]
        manifest["datasets"][ds_name] = summary

    manifest["llm_calls_live"] = llm.calls_live
    manifest["llm_calls_cached"] = llm.calls_cached
    manifest["llm_completion_tokens"] = llm.total_completion_tokens

    mpath = Path(f"artifacts/extracted_edges/manifest_{args.split}_{args.n}.json")
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved manifest -> {mpath}")
    print(json.dumps({k: v for k, v in manifest.items() if k != "datasets"}, indent=2))
    for ds_name, s in manifest["datasets"].items():
        print(ds_name, {k: v for k, v in s.items() if k != "question_ids"})


if __name__ == "__main__":
    main()