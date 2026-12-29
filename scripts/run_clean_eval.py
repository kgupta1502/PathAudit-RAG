from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audit.edge_audit import EdgeAuditResult, audit_edges
from src.audit.nli_verifier import NLIVerifier
from src.audit.path_audit import PathAuditResult, audit_paths
from src.data import GoldEvaluation, SentenceRecord, load_hotpot, load_musique
from src.evaluation.metrics import compute_em_f1, compute_prf
from src.extraction.local_llm import LocalLLMClient
from src.extraction.provenance import EdgeRecord
from src.generation.answer_generator import generate_answer
from src.graph.entity_linking import EntityRegistry, link_question_entities
from src.graph.graph_builder import build_evidence_graph
from src.graph.path_search import retrieve_candidate_paths
from src.retrieval.hybrid import DenseEncoder, rank_sentences_all

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_ANAPHORA_PREFIXES = (
    "she ", "he ", "it ", "its ", "his ", "her ", "they ", "their ", "this ", "these ",
    "the film ", "the movie ", "the series ", "the show ", "the album ", "the book ",
    "the county ", "the city ", "the town ", "the company ", "the university ", "the population ",
)


def _expand_pronoun_leads(
    sids: list[str],
    smap: dict[str, SentenceRecord],
    doc_first_sid: dict[str, str],
    max_sents: int,
) -> list[str]:
    out: list[str] = []
    for sid in sids:
        srec = smap.get(sid)
        if not srec:
            continue
        if srec.sent_idx > 0 and srec.text.lower().startswith(_ANAPHORA_PREFIXES):
            lead = doc_first_sid.get(srec.doc_id)
            if lead and lead not in out and len(out) + 1 < max_sents:
                out.append(lead)
        if sid not in out and len(out) < max_sents:
            out.append(sid)
    return out


def _collect_path_sids(
    paths: list[PathAuditResult],
    smap: dict[str, SentenceRecord],
    doc_first_sid: dict[str, str],
    max_sents: int,
) -> list[str]:
    raw: list[str] = []
    for p in paths:
        for sid in p.evidence_sent_ids:
            if sid not in raw:
                raw.append(sid)
    return _expand_pronoun_leads(raw, smap, doc_first_sid, max_sents)


def kg2rag_select_sentences(
    graph: nx.MultiDiGraph,
    edge_map: dict[str, EdgeRecord],
    registry: EntityRegistry,
    sent_rank: dict[str, Any],
    encoder: DenseEncoder,
    k_budget: int,
    k_seed: int = 6,
) -> list[str]:
    """Local adaptation of KG2RAG: dense seeds -> 1-hop BFS -> MST -> DFS -> triplet cosine rerank."""
    dense_ranked: list[str] = sent_rank["dense"]
    dense_scores: dict[str, float] = sent_rank["dense_scores"]
    q_vec = sent_rank["q_vec"]
    if not dense_ranked or q_vec is None:
        return []

    seeds = set(dense_ranked[:k_seed])
    seed_nodes: set[str] = set()
    for e in edge_map.values():
        if e.source_sent_id in seeds:
            seed_nodes.add(e.subject_id)
            seed_nodes.add(e.object_id)

    if not seed_nodes:
        return dense_ranked[:k_budget]

    # 1-hop BFS expansion: all edges incident to at least one seed node
    u_graph = nx.Graph()
    for e in edge_map.values():
        if e.subject_id in seed_nodes or e.object_id in seed_nodes:
            w = float(dense_scores.get(e.source_sent_id, 0.0))
            if u_graph.has_edge(e.subject_id, e.object_id):
                if w > u_graph[e.subject_id][e.object_id]["weight"]:
                    u_graph[e.subject_id][e.object_id].update(weight=w, edge=e)
            else:
                u_graph.add_edge(e.subject_id, e.object_id, weight=w, edge=e)

    if u_graph.number_of_edges() == 0:
        return dense_ranked[:k_budget]

    msts: list[nx.Graph] = []
    conc_texts: list[str] = []
    for comp in nx.connected_components(u_graph):
        sub = u_graph.subgraph(comp)
        if sub.number_of_edges() == 0:
            continue
        mst = nx.maximum_spanning_tree(sub, weight="weight")
        triplets = []
        for _, _, data in sorted(mst.edges(data=True), key=lambda x: (-x[2]["weight"], x[2]["edge"].edge_id)):
            ed: EdgeRecord = data["edge"]
            triplets.append(f"{ed.subject} {ed.relation} {ed.object}")
        msts.append(mst)
        conc_texts.append(" ; ".join(triplets))

    if not msts:
        return dense_ranked[:k_budget]

    t_vecs = encoder.encode(conc_texts)
    t_scores = (t_vecs @ q_vec).tolist()
    order = sorted(range(len(msts)), key=lambda i: (-t_scores[i], i))

    chosen: list[str] = []
    for i in order:
        mst = msts[i]
        best_u = max(mst.edges(data=True), key=lambda x: x[2]["weight"])[0]
        for u, v in nx.dfs_edges(mst, source=best_u):
            sid = mst[u][v]["edge"].source_sent_id
            if sid not in chosen:
                chosen.append(sid)
                if len(chosen) >= k_budget:
                    return chosen

    # If graph expansion yielded fewer than k_budget sentences, top up from seed dense sentences
    for sid in dense_ranked[:k_seed]:
        if sid not in chosen:
            chosen.append(sid)
            if len(chosen) >= k_budget:
                break
    return chosen


def _load_gold_map(dataset: str, split: str) -> dict[str, GoldEvaluation]:
    if dataset == "hotpotqa":
        p = "data/hotpotqa/hotpot_dev_distractor_v1.json" if split == "dev" else "data/hotpotqa/hotpot_train_v1.1.json"
        exs, _ = load_hotpot(p, split=f"distractor_{split}")
    else:
        p = "data/musique/musique_ans_v1.0_dev.jsonl" if split == "dev" else "data/musique/musique_ans_v1.0_train.jsonl"
        exs, _ = load_musique(p, split=f"ans_{split}")
    return {e.question_id: e.gold for e in exs}


def _aggregate(rows: list[dict[str, Any]], has_sent_gold: bool) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    n = len(rows)
    out: dict[str, Any] = {
        "n": n,
        "em": round(sum(r["em"] for r in rows) / n, 4),
        "f1": round(sum(r["f1"] for r in rows) / n, 4),
        "doc_p": round(sum(r["doc_p"] for r in rows) / n, 4),
        "doc_r": round(sum(r["doc_r"] for r in rows) / n, 4),
        "doc_f1": round(sum(r["doc_f1"] for r in rows) / n, 4),
        "fallback_rate": round(sum(1 for r in rows if r["route"] == "passage_fallback") / n, 4),
        "abstain_rate": round(sum(1 for r in rows if "INSUFFICIENT EVIDENCE" in r["pred"].upper()) / n, 4),
        "avg_sents": round(sum(r["n_sents"] for r in rows) / n, 2),
        "avg_words": round(sum(r["n_words"] for r in rows) / n, 1),
    }
    if has_sent_gold:
        out["sent_p"] = round(sum(r["sent_p"] for r in rows) / n, 4)
        out["sent_r"] = round(sum(r["sent_r"] for r in rows) / n, 4)
        out["sent_f1"] = round(sum(r["sent_f1"] for r in rows) / n, 4)
    return out


def run_dataset(
    ds: str,
    args: argparse.Namespace,
    llm: LocalLLMClient | None,
    verifier: NLIVerifier,
    encoder: DenseEncoder,
) -> dict[str, Any]:
    gpath = Path(f"artifacts/extracted_edges/{args.split}_graphs_{ds}_{args.n}.jsonl")
    if not gpath.exists():
        raise FileNotFoundError(f"Missing extracted graph file: {gpath}")
    records = [json.loads(line) for line in gpath.read_text(encoding="utf-8").splitlines() if line.strip()]
    gold_map = _load_gold_map(ds, args.split)
    has_sent_gold = ds == "hotpotqa"

    pred_out = Path(f"artifacts/predictions/clean_{args.split}_{ds}_{args.n}.jsonl")
    cache_out = Path(f"artifacts/candidate_paths/clean_scored_{args.split}_{ds}_{args.n}.jsonl")
    pred_out.parent.mkdir(parents=True, exist_ok=True)
    cache_out.parent.mkdir(parents=True, exist_ok=True)

    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    path_recall_stats = {"cand_doc_full": 0, "cand_sent_full": 0, "has_cand": 0}
    pred_lines: list[str] = []
    cache_lines: list[str] = []
    t0 = time.perf_counter()

    for idx, rec in enumerate(records, start=1):
        qid = rec["question_id"]
        q = rec["question"]
        gold = gold_map[qid]
        gold_answers = [gold.answer] + list(gold.answer_aliases)
        gold_docs = set(gold.supporting_doc_ids)
        gold_sents = set(gold.supporting_sent_ids)
        all_gold_extracted = gold_docs.issubset(set(rec["extracted_doc_ids"]))

        smap: dict[str, SentenceRecord] = {}
        doc_first_sid: dict[str, str] = {}
        sent_pairs: list[tuple[str, str]] = []
        for d in rec["documents"]:
            if d["sentences"]:
                doc_first_sid[d["doc_id"]] = d["sentences"][0]["sent_id"]
            for s in d["sentences"]:
                srec = SentenceRecord(
                    sent_id=s["sent_id"],
                    doc_id=s["doc_id"],
                    doc_title=s["doc_title"],
                    sent_idx=int(s["sent_idx"]),
                    text=s["text"],
                    raw_text=s["text"],
                )
                smap[srec.sent_id] = srec
                sent_pairs.append((srec.sent_id, f"{srec.doc_title}: {srec.text}"))

        sent_rank = rank_sentences_all(q, sent_pairs, encoder)
        fb_sids = sent_rank["hybrid"][: args.fallback_sents]

        graph, registry, edge_map = build_evidence_graph(rec["edges"])
        seeds = link_question_entities(q, registry)
        cand_paths, pdiag = retrieve_candidate_paths(
            graph,
            edge_map,
            seeds,
            q,
            min_hops=2,
            max_hops=4,
            beam_width=40,
            max_candidate_paths=20,
        )

        if cand_paths:
            path_recall_stats["has_cand"] += 1
            if any(gold_docs.issubset({e.source_doc_id for e in p.edges}) for p in cand_paths):
                path_recall_stats["cand_doc_full"] += 1
            if has_sent_gold and any(gold_sents.issubset({e.source_sent_id for e in p.edges}) for p in cand_paths):
                path_recall_stats["cand_sent_full"] += 1

        edge_list = [edge_map[eid] for eid in sorted(edge_map.keys())]
        edge_audits = audit_edges(edge_list, verifier, rho=0.5, use_doc_title=True)
        path_audits = audit_paths(cand_paths, edge_audits, q, verifier, encoder, use_doc_title=True)
        path_by_id = {p.path_id: p for p in cand_paths}

        # Structural check per audited path
        struct_ok = []
        for pa in path_audits:
            cp = path_by_id[pa.path_id]
            if (
                pa.query_relevance_lex >= args.tau_lex
                and all(e.subject_in_title_or_sent and e.object_in_title_or_sent for e in cp.edges)
            ):
                struct_ok.append(pa)

        rel_ok = [pa for pa in path_audits if pa.query_relevance_lex >= args.tau_lex]
        edge_ok = sorted(
            [pa for pa in rel_ok if pa.edge_only_min >= args.tau_e],
            key=lambda x: (-x.query_relevance_combined, -x.edge_only_min, x.path_id),
        )
        joint_cmin_ok = sorted(
            [pa for pa in rel_ok if pa.c_min >= args.tau_c],
            key=lambda x: (-x.final_score_geom, x.path_id),
        )
        joint_cgeom_ok = sorted(
            [pa for pa in rel_ok if pa.c_geom >= args.tau_c],
            key=lambda x: (-x.final_score_geom, x.path_id),
        )
        full_ok = []
        for pa in joint_cmin_ok:
            cp = path_by_id[pa.path_id]
            if all(edge_audits[e.edge_id].p_contradiction < args.tau_contra for e in cp.edges) and pa.p_path_contradiction < args.tau_contra:
                full_ok.append(pa)

        top_rel = sorted(path_audits, key=lambda x: (-x.query_relevance_combined, x.path_id))[: args.max_selected_paths]

        def _pick(sel: list[PathAuditResult], allow_fallback: bool) -> tuple[str, list[str]]:
            if sel:
                return "graph_path", _collect_path_sids(sel[: args.max_selected_paths], smap, doc_first_sid, args.max_evidence_sents)
            if allow_fallback:
                return "passage_fallback", fb_sids
            return "abstain_no_path", []

        method_inputs: dict[str, tuple[str, list[str]]] = {
            "B1_bm25_k6": ("retrieval", sent_rank["bm25"][:6]),
            "B1_bm25_k15": ("retrieval", sent_rank["bm25"][:15]),
            "B2_dense_k6": ("retrieval", sent_rank["dense"][:6]),
            "B2_dense_k15": ("retrieval", sent_rank["dense"][:15]),
            "B3_hybrid_k6": ("retrieval", sent_rank["hybrid"][:6]),
            "B3_hybrid_k15": ("retrieval", sent_rank["hybrid"][:15]),
            "B5_kg2rag_adapt_k6": ("kg2rag", kg2rag_select_sentences(graph, edge_map, registry, sent_rank, encoder, 6)),
            "B5_kg2rag_adapt_k15": ("kg2rag", kg2rag_select_sentences(graph, edge_map, registry, sent_rank, encoder, 15)),
            "A1_no_audit": _pick(top_rel, allow_fallback=True),
            "A2_struct_only": _pick(struct_ok, allow_fallback=True),
            "A3_edge_nli": _pick(edge_ok, allow_fallback=True),
            "A4_joint_cmin": _pick(joint_cmin_ok, allow_fallback=True),
            "A4_joint_cgeom": _pick(joint_cgeom_ok, allow_fallback=True),
            "A5_no_fallback": _pick(full_ok, allow_fallback=False),
            "A6_full_pathaudit": _pick(full_ok, allow_fallback=True),
        }

        for mname, (route, ev_sids) in method_inputs.items():
            used_sids = [sid for sid in ev_sids if sid in smap]
            n_words = sum(len(smap[sid].text.split()) for sid in used_sids)
            if not used_sids:
                pred = "INSUFFICIENT EVIDENCE"
            elif args.skip_generation or llm is None:
                pred = ""
            else:
                pred = generate_answer(q, used_sids, smap, llm)["answer"]

            em, f1 = compute_em_f1(pred, gold_answers) if not args.skip_generation else (0.0, 0.0)
            used_docs = {smap[sid].doc_id for sid in used_sids}
            dp, dr, df1 = compute_prf(used_docs, gold_docs)
            sp, sr, sf1 = compute_prf(set(used_sids), gold_sents) if has_sent_gold else (0.0, 0.0, 0.0)

            row = {
                "dataset": ds,
                "split": args.split,
                "question_id": qid,
                "method": mname,
                "route": route,
                "pred": pred,
                "gold": gold.answer,
                "em": em,
                "f1": f1,
                "doc_p": dp,
                "doc_r": dr,
                "doc_f1": df1,
                "sent_p": sp if has_sent_gold else None,
                "sent_r": sr if has_sent_gold else None,
                "sent_f1": sf1 if has_sent_gold else None,
                "n_sents": len(used_sids),
                "n_words": n_words,
                "used_sent_ids": used_sids,
                "all_gold_extracted": all_gold_extracted,
                "n_hops": gold.n_hops,
                "question_type": gold.question_type,
            }
            by_method[mname].append(row)
            pred_lines.append(json.dumps(row, ensure_ascii=False))

        cache_lines.append(
            json.dumps(
                {
                    "question_id": qid,
                    "n_edges": len(edge_list),
                    "path_diag": pdiag,
                    "edge_audits": {k: asdict(v) for k, v in edge_audits.items()},
                    "path_audits": [asdict(pa) for pa in path_audits],
                },
                ensure_ascii=False,
            )
        )

        if idx % 15 == 0 or idx == len(records):
            print(f"[{ds}:{args.split} {idx:03d}/{len(records)}] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    pred_out.write_text("\n".join(pred_lines) + "\n", encoding="utf-8")
    cache_out.write_text("\n".join(cache_lines) + "\n", encoding="utf-8")

    summary_methods = {}
    summary_oracle = {}
    for mname in method_inputs:
        mrows = by_method[mname]
        summary_methods[mname] = _aggregate(mrows, has_sent_gold)
        summary_oracle[mname] = _aggregate([r for r in mrows if r["all_gold_extracted"]], has_sent_gold)

    return {
        "dataset": ds,
        "n_questions": len(records),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "path_recall_stats": path_recall_stats,
        "methods_all": summary_methods,
        "methods_all_gold_extracted": summary_oracle,
    }


def _print_table(title: str, methods: dict[str, dict[str, Any]], has_sent: bool) -> None:
    print(f"\n=== {title} ===")
    hdr = f"{'Method':22s} {'N':>4s} {'EM':>6s} {'F1':>6s} {'DocR':>6s} {'DocF1':>6s}"
    if has_sent:
        hdr += f" {'SentF1':>6s}"
    hdr += f" {'FB%':>6s} {'Abs%':>6s} {'Sents':>5s} {'Words':>6s}"
    print(hdr)
    for m, s in methods.items():
        if s.get("n", 0) == 0:
            continue
        line = f"{m:22s} {s['n']:4d} {s['em']:6.3f} {s['f1']:6.3f} {s['doc_r']:6.3f} {s['doc_f1']:6.3f}"
        if has_sent:
            line += f" {s['sent_f1']:6.3f}"
        line += f" {s['fallback_rate']*100:5.1f}% {s['abstain_rate']*100:5.1f}% {s['avg_sents']:5.1f} {s['avg_words']:6.1f}"
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--split", choices=["dev", "train"], default="dev")
    parser.add_argument("--dataset", choices=["both", "hotpotqa", "musique"], default="both")
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--nli-batch-size", type=int, default=16)
    parser.add_argument("--max-selected-paths", type=int, default=3)
    parser.add_argument("--max-evidence-sents", type=int, default=15)
    parser.add_argument("--fallback-sents", type=int, default=15)
    parser.add_argument("--tau-lex", type=float, default=0.25)
    parser.add_argument("--tau-e", type=float, default=0.35)
    parser.add_argument("--tau-c", type=float, default=0.35)
    parser.add_argument("--tau-contra", type=float, default=0.70)
    parser.add_argument("--skip-generation", action="store_true")
    args = parser.parse_args()

    llm = None if args.skip_generation else LocalLLMClient(base_url=args.base_url)
    verifier = NLIVerifier(batch_size=args.nli_batch_size)
    encoder = DenseEncoder()

    datasets = ["hotpotqa", "musique"] if args.dataset == "both" else [args.dataset]
    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "args": vars(args),
        "datasets": {},
    }
    for ds in datasets:
        res = run_dataset(ds, args, llm, verifier, encoder)
        report["datasets"][ds] = res
        has_sent = ds == "hotpotqa"
        _print_table(f"{ds.upper()} ({args.split}, ALL)", res["methods_all"], has_sent)
        if ds == "musique":
            _print_table(f"{ds.upper()} ({args.split}, ALL-GOLD-EXTRACTED)", res["methods_all_gold_extracted"], has_sent)

    report["nli_calls_live"] = verifier.calls_live
    report["nli_calls_cached"] = verifier.calls_cached
    report["nli_truncated_total"] = verifier.truncated_count
    if llm is not None:
        report["llm_calls_live"] = llm.calls_live
        report["llm_calls_cached"] = llm.calls_cached
        report["llm_completion_tokens"] = llm.total_completion_tokens

    out = Path(f"artifacts/evaluation/clean_summary_{args.split}_{args.n}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved summary -> {out}")


if __name__ == "__main__":
    main()
