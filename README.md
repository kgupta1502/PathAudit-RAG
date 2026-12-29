# PathAudit-RAG

PathAudit-RAG is a local, zero-API empirical study of verification and error propagation in multi-hop graph retrieval-augmented generation (GraphRAG). Instead of trusting extracted knowledge graph (KG) triples and multi-hop paths at face value, the pipeline audits each edge against its exact source sentence and audits each composed multi-hop path against the combined evidence sentences using a lightweight CPU natural language inference (NLI) cross-encoder. When no candidate path passes verification, the system falls back to sentence-level hybrid retrieval.

The repository is built to answer a practical diagnostic question: under clean inputs and under controlled KG/provenance corruptions, where do simple lexical checks already work, where does edge-level NLI become necessary, and where does composed path-level NLI add signal beyond edge-level verification?

## Project Status

- Completed: Dataset loaders and no-leakage unit tests, local hardware benchmarking, 25-question train prototype, clean dev graph extraction (`N=150` per dataset), train threshold calibration, clean (`E0`) baseline and ablation evaluation, and Phase 5A corruption sweep (detection and routing across 3 seeds and 3 corruption rates).
- In progress: Phase 5B downstream QA generation on corrupted graphs and Robustness Retention scoring.
- Pending: Manual validation of exported blind CSVs (200 edge pairs and 40 path pairs), paired bootstrap CIs and plots over corrupted runs, final error analysis, and manuscript drafting.

Note on double-blind review: This repository should remain private until anonymous review concludes.

## What the Pipeline Does

1. Document selection and sentence normalization: Splits documents into sentences with abbreviation handling and assigns deterministic document and sentence IDs (`doc_id`, `sent_id`). HotpotQA keeps all 10 distractor paragraphs; MuSiQue pre-filters 20 paragraphs down to the top 12 using Hybrid Reciprocal Rank Fusion (BM25 plus dense embeddings).
2. Provenance-linked triple extraction: Prompts a local `Qwen3-4B` model with JSON schema enforcement to extract up to 8 concise `(s, r, o, sid)` triples per document. Python deterministically binds the exact original sentence text and document title from `sent_map[sid]` rather than asking the LLM to copy quotes. Junk/boolean entities and invalid sentence IDs are filtered out.
3. Evidence graph and path search: Builds a directed labeled multigraph (`networkx.MultiDiGraph`) using exact normalized entity keys (no fuzzy merging). Candidate 2- to 4-hop paths are found with deterministic bidirectional beam search that requires distinct source sentences and at least two distinct documents while preserving each edge's original direction.
4. Two-level NLI auditing (CPU only):
   - Edge audit: Verifies each edge claim against `doc_title: source_sentence` with `cross-encoder/nli-deberta-v3-small`, computing `r_score = clamp(p_entailment - 0.5 * p_contradiction, 1e-6, 1.0)`.
   - Path audit: Builds a direction-faithful, bridge-masked composed hypothesis for each candidate path and scores it against the concatenated unique evidence sentences (`g_path_entailment`, `p_path_contradiction`). Aggregates scores with `c_min` and `c_geom`.
5. Routing and generation: Candidate paths passing lexical relevance and NLI thresholds guide short answer generation with the local LLM (with lead-sentence expansion when a cited sentence starts with an unresolved pronoun). Questions with no surviving path fall back to top-15 sentence-level Hybrid retrieval.

## Controlled Corruption Suite (E0 to E5)

All corruptions operate on deep copies of the extracted clean graphs without mutating source documents:

- `E0_clean`: Uncorrupted extracted graphs.
- `E1_unsupported_insertion`: Inserts fabricated triples linking graph entities that do not appear in the cited sentence or title.
- `E2_endpoint_rewiring`: Replaces an edge's subject or object with a different graph entity absent from the cited sentence or title.
- `E3_provenance_mismatch`: Reassigns an edge's citation to a sentence from a different document that does not mention either endpoint.
- `E4_bridge_conflation`: Forces two distinct cross-document entities onto one shared node ID while keeping every individual edge intact and locally supported by its own sentence.
- `E5_relation_swap`: Keeps both endpoints inside the source sentence (so lexical grounding stays high) and corrupts semantics by either reversing an asymmetric edge's direction or swapping its predicate.

## Hardware, Models, and Environment

Measured locally on a single laptop:

- OS and runtime: Windows 11, Python `3.14.7`, PyTorch `2.16.0+cpu` (`cuda_available=False` for NLI and embeddings).
- GPU and RAM: NVIDIA GeForce RTX 4050 Laptop GPU (`6141 MiB` VRAM), 16 GB system RAM.
- Local LLM: `ggml-org/Qwen3-4B-GGUF:Q4_K_M` served via `llama.exe serve` (build `b13719`, `--port 8080 -c 4096 -np 1 -ngl 99 --reasoning off`). Measured benchmark throughput: `52.7 tok/s` overall (`3097 MiB` VRAM used when loaded).
- NLI cross-encoder (CPU): `cross-encoder/nli-deberta-v3-small` (`id2label={0: contradiction, 1: entailment, 2: neutral}`, `max_pos=512`).
- Embedding model (CPU): `sentence-transformers/all-MiniLM-L6-v2` (`dim=384`, `max_seq_length=256`).

## Datasets and Graph Extraction Summary

Full splits loaded for verification: HotpotQA `distractor_dev` (`7,405` rows) and MuSiQue-Ans `ans_dev` (`2,417` rows). Evaluation samples were drawn with `stratified_sample(..., n=150, seed=42)`. Calibration used `n=25` per dataset from the respective training splits (`train_25`, `3,647` clean edges total).

Dev graph extraction (`N=150` per dataset, `max_extract_tokens=448`, `3,284` live LLM calls and `11` cached calls, `947,346` completion tokens, `20,275.16s` total wall-clock time):

| Dataset | Docs extracted | Total edges | Edges/Q | Parse failures | JSON repairs | Grounding (sent) | Grounding (title+sent) | Extraction Doc Recall | All gold docs found |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HotpotQA (`distractor_dev`) | All 10 | 10,388 | 69.3 | 0 | 29 | 0.5754 | 0.9652 | 1.0000 | 150/150 |
| MuSiQue (`ans_dev`) | Top 12 (Hybrid) | 11,636 | 77.6 | 0 | 21 | 0.6895 | 0.9469 | 0.8217 | 88/150 |

MuSiQue extraction recall is lower than HotpotQA because the dev split contains a larger share of 3- and 4-hop questions and extracts top 12 of 20 paragraphs. Evaluation scripts report both the full `N=150` set and the `N=88` subset where all supporting documents were extracted.

## Preliminary Results So Far

### Clean (`E0`) Evaluation (`N=150` per dataset)

Thresholds in `scripts/run_clean_eval.py` were provisional (`tau_lex=0.25`, `tau_e=0.35`, `tau_c=0.35`, `tau_contra=0.70`). At `tau_contra=0.70`, `A6_full_pathaudit` was mathematically redundant with `A4_joint_cmin`, so Phase 5A lowered `tau_contra` to `0.30` and locked `tau_e=0.10` from `train_25` calibration (retaining `tau_c=0.35` rather than the E4-class-imbalance peak `0.95`).

| Method | HotpotQA EM | HotpotQA F1 | HotpotQA SentF1 | HotpotQA FB% | HotpotQA Words | MuSiQue EM | MuSiQue F1 | MuSiQue FB% | MuSiQue Words |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `B1_bm25_k6` | 0.373 | 0.490 | 0.383 | 0.0% | 138.6 | 0.080 | 0.121 | 0.0% | 148.0 |
| `B1_bm25_k15` | 0.480 | 0.581 | 0.238 | 0.0% | 355.2 | 0.120 | 0.165 | 0.0% | 385.2 |
| `B2_dense_k6` | 0.320 | 0.415 | 0.350 | 0.0% | 130.0 | 0.093 | 0.141 | 0.0% | 136.4 |
| `B2_dense_k15` | 0.440 | 0.555 | 0.220 | 0.0% | 328.3 | 0.120 | 0.174 | 0.0% | 344.7 |
| `B3_hybrid_k6` | 0.387 | 0.503 | 0.389 | 0.0% | 136.2 | 0.120 | 0.154 | 0.0% | 146.3 |
| `B3_hybrid_k15` | 0.507 | 0.604 | 0.241 | 0.0% | 341.4 | 0.133 | 0.186 | 0.0% | 375.2 |
| `B5_kg2rag_adapt_k6` | 0.333 | 0.426 | 0.332 | 0.0% | 130.8 | 0.113 | 0.157 | 0.0% | 143.0 |
| `B5_kg2rag_adapt_k15` | 0.453 | 0.542 | 0.270 | 0.0% | 267.7 | 0.133 | 0.205 | 0.0% | 263.9 |
| `A1_no_audit` | 0.373 | 0.460 | 0.360 | 20.0% | 151.8 | 0.093 | 0.131 | 38.0% | 202.3 |
| `A2_struct_only` | 0.420 | 0.520 | 0.390 | 30.0% | 170.3 | 0.100 | 0.157 | 64.0% | 272.7 |
| `A3_edge_nli` | 0.433 | 0.532 | 0.371 | 34.7% | 184.5 | 0.120 | 0.182 | 67.3% | 279.3 |
| `A4_joint_cmin` | 0.447 | 0.545 | 0.395 | 40.7% | 193.5 | 0.113 | 0.171 | 73.3% | 293.9 |
| `A4_joint_cgeom` | 0.433 | 0.530 | 0.389 | 33.3% | 176.2 | 0.113 | 0.173 | 68.7% | 283.6 |
| `A5_no_fallback` | 0.247 | 0.294 | 0.297 | 0.0% | 51.5 | 0.027 | 0.054 | 0.0% | 23.5 |

Key clean findings from paired bootstrap (2,000 draws) and matched-fallback controls:

- On HotpotQA, `A4_joint_cmin` beats `A1_no_audit` (`+0.0844` F1, 95% CI `[+0.0183, +0.1511]`, `p=0.0030`) and matches `B5_kg2rag_adapt_k15` (`+0.0022` F1, `p=0.9500`) using 28% fewer words (`193.5` vs `267.7`) and higher `SentF1` (`0.395` vs `0.270`). It remains below `B3_hybrid_k15` (`-0.0597` F1, `p=0.0900`).
- Selective routing matters on HotpotQA: at 61/150 fallbacks, `A4_joint_cmin` reaches `0.545` F1 compared to `0.498` (`[0.462, 0.533]`) under matched-count random fallback.
- On clean graphs, `A4_joint_cmin` does not significantly outperform `A3_edge_nli` (`+0.0128` F1 on HotpotQA, `p=0.6050`; `-0.0111` F1 on MuSiQue, `p=0.3460`).
- On the MuSiQue `N=88` all-gold-extracted subset, `B5_kg2rag_adapt_k15` scores `0.282` F1, `B3_hybrid_k15` scores `0.271`, `A3_edge_nli` scores `0.263`, and `A4_joint_cmin` scores `0.244`.

### Phase 5A Corruption Sweep (3-Seed Means at `rate=0.20`, `dev_150`)

Ran across rates `{0.05, 0.10, 0.20}` and seeds `{42, 123, 2026}` (`92` summary JSONs saved, `136,244` live NLI calls, `693,195` cached calls, `54` truncated inputs). Full numbers across all rates and seeds are in `artifacts/evaluation/corruption_summary_dev_150.json`.

Edge-level detection AUROC (`E1`, `E2`, `E3`, `E5`) and Verified Path Precision (`VPP`) at `rate=0.20`:

| Corruption (`r=0.20`) | Dataset | `A2_lex` AUROC | `A3_nli` (`1-r`) AUROC | `p_C` AUROC | `VPP` `A1_no_audit` | `VPP` `A6_full_pathaudit` |
| --- | --- | --- | --- | --- | --- | --- |
| `E1_unsupported_insertion` | HotpotQA | 0.983 | 0.969 | 0.945 | 0.257 | 0.986 |
| `E1_unsupported_insertion` | MuSiQue | 0.973 | 0.965 | 0.946 | 0.126 | 0.977 |
| `E2_endpoint_rewiring` | HotpotQA | 0.983 | 0.956 | 0.883 | 0.211 | 0.912 |
| `E2_endpoint_rewiring` | MuSiQue | 0.973 | 0.951 | 0.894 | 0.124 | 0.736 |
| `E3_provenance_mismatch` | HotpotQA | 0.983 | 0.968 | 0.938 | 0.319 | 0.985 |
| `E3_provenance_mismatch` | MuSiQue | 0.974 | 0.966 | 0.934 | 0.250 | 0.974 |
| `E5_relation_swap` | HotpotQA | 0.500 | 0.743 | 0.744 | 0.531 | 0.755 |
| `E5_relation_swap` | MuSiQue | 0.501 | 0.743 | 0.752 | 0.581 | 0.763 |

Path-level detection AUROC on compositional `E4_bridge_conflation` at `rate=0.20` (3-seed means; `TM` denotes the template-matched `fwd/fwd` 2-hop probe):

| Dataset | `TM` `1-edge_min` | `TM` `1-g_p` | `TM` `p_c_path` | Retrieved `1-edge_min` | Retrieved `1-g_p` | Retrieved `p_c_path` | `VPP` `A1` | `VPP` `A6` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HotpotQA | 0.554 | 0.644 | 0.678 | 0.584 | 0.673 | 0.663 | 0.231 | 0.369 |
| MuSiQue | 0.428 | 0.514 | 0.581 | 0.537 | 0.617 | 0.633 | 0.140 | 0.217 |

Takeaway from Phase 5A:

- On entity-absent corruptions (`E1` to `E3`), deterministic lexical grounding already reaches `0.973` to `0.983` AUROC, slightly ahead of edge NLI. This also clarifies why structural/fuzzy rechecks (such as in GroundRAG, Findings of EMNLP 2026) are strong for anchoring errors.
- On semantics-breaking `E5_relation_swap`, lexical grounding drops to random chance (`0.500` to `0.501`), while edge NLI recovers `0.743` (`p_C`: `0.744` to `0.752`).
- On compositional `E4_bridge_conflation`, path-level contradiction (`p_c_path`) outperforms edge-only `1-edge_min` across all 18 `(dataset, rate, seed)` runs on both the template-matched probe and retrieved candidate paths. Zero-shot local path NLI still leaves substantial headroom (`0.581` to `0.678` AUROC).
- `VPP` is computed only over questions that stay on `graph_path`, so fallback counts must be read alongside it (`scripts/inspect_corruptions.py`).

## Repository Layout

- `src/data/`: HotpotQA and MuSiQue loaders plus sentence splitting (`normalize.py`, `load_hotpot.py`, `load_musique.py`).
- `src/extraction/`: Local `llama.cpp` client with JSONL caching (`local_llm.py`), provenance validation and verbalization (`provenance.py`), and schema-constrained triple extraction (`triple_extractor.py`).
- `src/graph/`: Entity registry (`entity_linking.py`), multigraph builder (`graph_builder.py`), bidirectional cross-document beam search (`path_search.py`), and corruption suite `E1` to `E5` (`corruption.py`).
- `src/retrieval/`: BM25, dense, and Hybrid RRF retrieval at document and sentence level (`hybrid.py`).
- `src/audit/`: CPU NLI verifier (`nli_verifier.py`), edge auditing (`edge_audit.py`), and composed path auditing (`path_audit.py`).
- `src/generation/`: Evidence-only short answer generation (`answer_generator.py`).
- `src/evaluation/`: EM, F1, P/R/F1, AUROC/AUPRC, Robustness Retention, and paired bootstrap CI helpers (`metrics.py`).
- `scripts/`: Benchmarking, extraction, evaluation, calibration, corruption sweep, inspection, and blind audit export scripts.
- `tests/`: Unit tests for data loaders and leakage checks (`test_data.py`), provenance/search (`test_prototype_unit.py`), and corruptions (`test_corruption.py`).
- `configs/calibrated_thresholds.json`: Threshold sweep results from `train_25`.
- `artifacts/`: Tracked JSON summaries, manifests, and blind audit CSVs.

Excluded from Git via `.gitignore`: `.venv/`, `data/` (raw HotpotQA and MuSiQue files), `*.gguf` model weights, `reference_repos/`, append-only LLM/NLI caches (`llm_cache.jsonl`, `nli_cache.jsonl`), extracted graph JSONLs (`artifacts/extracted_edges/*.jsonl`), duplicate read-only backups (`backup_immutable/`), large per-question prediction/path dumps, and private manual-audit answer keys (`manual_audit_*_key.jsonl`).

## Reproducing the Setup

1. Install Python dependencies inside a virtual environment:

```bat
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
