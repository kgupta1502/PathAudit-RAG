from __future__ import annotations

import copy
import random
from typing import Any

from src.extraction.provenance import build_edge_claim, entity_in_text, is_junk_entity
from src.graph.entity_linking import canonical_key


def _sent_lookup(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for d in documents:
        for s in d["sentences"]:
            out.append(s)
    return out


def _ctx(title: str, sentence: str) -> str:
    return f"{title}. {sentence}" if title else sentence


def apply_corruption(
    edges: list[dict[str, Any]],
    documents: list[dict[str, Any]],
    corruption_type: str,
    rate: float,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    """
    Deterministically corrupt a copy of clean edges without touching source documents.
    Returns: (corrupted_edges, alias_merges_for_E4, metadata).
    corruption_type in {'E0_clean', 'E1_unsupported_insertion', 'E2_endpoint_rewiring',
                        'E3_provenance_mismatch', 'E4_bridge_conflation'}.
    """
    out = [copy.deepcopy(e) for e in edges]
    for e in out:
        e["is_corrupted"] = False
        e["corruption_type"] = None

    n_clean = len(out)
    if corruption_type == "E0_clean" or rate <= 0.0 or n_clean == 0:
        return out, {}, {"type": "E0_clean", "rate": rate, "seed": seed, "n_target": 0, "n_applied": 0}

    rng = random.Random(f"{corruption_type}:{seed}:{rate}:{n_clean}")
    n_target = max(1, round(rate * n_clean))
    all_sents = _sent_lookup(documents)

    # Collect unique non-junk entities and relations in this question's graph
    ent_by_key: dict[str, str] = {}
    relations: set[str] = set()
    existing_triples: set[tuple[str, str, str]] = set()
    for e in out:
        for name in (e["subject"], e["object"]):
            if not is_junk_entity(name):
                ent_by_key.setdefault(canonical_key(name), name)
        relations.add(e["relation"])
        existing_triples.add((canonical_key(e["subject"]), e["relation"], canonical_key(e["object"])))

    ent_keys = sorted(k for k in ent_by_key if len(k) >= 3)
    rel_list = sorted(relations)
    alias_merges: dict[str, str] = {}
    applied = 0
    extra: dict[str, Any] = {}

    if corruption_type == "E1_unsupported_insertion":
        attempts = 0
        max_attempts = n_target * 40
        next_idx = 1
        while applied < n_target and attempts < max_attempts and len(ent_keys) >= 2 and all_sents and rel_list:
            attempts += 1
            ks, ko = rng.sample(ent_keys, 2)
            rel = rng.choice(rel_list)
            if (ks, rel, ko) in existing_triples:
                continue
            srec = rng.choice(all_sents)
            ctx = _ctx(srec["doc_title"], srec["text"])
            subj, obj = ent_by_key[ks], ent_by_key[ko]
            if entity_in_text(subj, ctx) or entity_in_text(obj, ctx):
                continue

            existing_triples.add((ks, rel, ko))
            out.append(
                {
                    "edge_id": f"E1_{seed}_{next_idx:04d}",
                    "subject": subj,
                    "subject_id": "",
                    "relation": rel,
                    "object": obj,
                    "object_id": "",
                    "claim": build_edge_claim(subj, rel, obj),
                    "source_doc_id": srec["doc_id"],
                    "source_doc_title": srec["doc_title"],
                    "source_sent_id": srec["sent_id"],
                    "source_sentence": srec["text"],
                    "subject_grounded": False,
                    "object_grounded": False,
                    "subject_in_title_or_sent": False,
                    "object_in_title_or_sent": False,
                    "is_corrupted": True,
                    "corruption_type": corruption_type,
                }
            )
            next_idx += 1
            applied += 1

    elif corruption_type == "E2_endpoint_rewiring":
        indices = list(range(n_clean))
        rng.shuffle(indices)
        for idx in indices:
            if applied >= n_target:
                break
            e = out[idx]
            ctx = _ctx(e.get("source_doc_title", ""), e["source_sentence"])
            ks = canonical_key(e["subject"])
            ko = canonical_key(e["object"])
            replace_obj = rng.random() < 0.5
            cands = list(ent_keys)
            rng.shuffle(cands)
            chosen_key: str | None = None
            for ck in cands:
                if ck in (ks, ko):
                    continue
                cname = ent_by_key[ck]
                if entity_in_text(cname, ctx):
                    continue
                new_triple = (ks, e["relation"], ck) if replace_obj else (ck, e["relation"], ko)
                if new_triple in existing_triples:
                    continue
                chosen_key = ck
                break
            if chosen_key is None:
                continue

            cname = ent_by_key[chosen_key]
            if replace_obj:
                e["orig_object"] = e["object"]
                e["object"] = cname
                existing_triples.add((ks, e["relation"], chosen_key))
            else:
                e["orig_subject"] = e["subject"]
                e["subject"] = cname
                existing_triples.add((chosen_key, e["relation"], ko))
            e["claim"] = build_edge_claim(e["subject"], e["relation"], e["object"])
            e["subject_grounded"] = entity_in_text(e["subject"], e["source_sentence"])
            e["object_grounded"] = entity_in_text(e["object"], e["source_sentence"])
            e["subject_in_title_or_sent"] = entity_in_text(e["subject"], ctx)
            e["object_in_title_or_sent"] = entity_in_text(e["object"], ctx)
            e["is_corrupted"] = True
            e["corruption_type"] = corruption_type
            applied += 1

    elif corruption_type == "E3_provenance_mismatch":
        indices = list(range(n_clean))
        rng.shuffle(indices)
        for idx in indices:
            if applied >= n_target:
                break
            e = out[idx]
            cross_sents = [s for s in all_sents if s["doc_id"] != e["source_doc_id"]]
            rng.shuffle(cross_sents)
            chosen: dict[str, Any] | None = None
            for srec in cross_sents:
                ctx = _ctx(srec["doc_title"], srec["text"])
                if not entity_in_text(e["subject"], ctx) and not entity_in_text(e["object"], ctx):
                    chosen = srec
                    break
            if chosen is None:
                continue

            e["orig_source_sent_id"] = e["source_sent_id"]
            e["source_doc_id"] = chosen["doc_id"]
            e["source_doc_title"] = chosen["doc_title"]
            e["source_sent_id"] = chosen["sent_id"]
            e["source_sentence"] = chosen["text"]
            e["subject_grounded"] = False
            e["object_grounded"] = False
            e["subject_in_title_or_sent"] = False
            e["object_in_title_or_sent"] = False
            e["is_corrupted"] = True
            e["corruption_type"] = corruption_type
            applied += 1

    elif corruption_type == "E4_bridge_conflation":
        # Merge two DISTINCT cross-document entities onto one node ID while keeping
        # both edges individually true and locally supported by their source sentences.
        n_pairs_target = max(1, round(rate * max(1, n_clean // 2)))
        n_target = n_pairs_target
        pairs_meta: list[dict[str, Any]] = []
        used_keys: set[str] = set()
        shuffled = list(range(n_clean))
        rng.shuffle(shuffled)
        for i in shuffled:
            if applied >= n_pairs_target:
                break
            e1 = out[i]
            b1 = e1["object"]
            kb1 = canonical_key(b1)
            if not kb1 or len(kb1) < 3 or kb1 in used_keys:
                continue
            ctx1 = _ctx(e1.get("source_doc_title", ""), e1["source_sentence"])

            candidates_j = [j for j in range(n_clean) if out[j]["source_doc_id"] != e1["source_doc_id"]]
            rng.shuffle(candidates_j)
            for j in candidates_j:
                e2 = out[j]
                b2 = e2["subject"]
                kb2 = canonical_key(b2)
                if not kb2 or len(kb2) < 3 or kb2 == kb1 or kb2 in used_keys:
                    continue
                if kb2 == canonical_key(e1["subject"]) or kb1 == canonical_key(e2["object"]):
                    continue
                ctx2 = _ctx(e2.get("source_doc_title", ""), e2["source_sentence"])
                # Ensure b1 and b2 do not co-occur in each other's source sentence
                if entity_in_text(b2, ctx1) or entity_in_text(b1, ctx2):
                    continue
                alias_merges[kb2] = b1
                used_keys.update({kb1, kb2})
                pairs_meta.append(
                    {
                        "edge_id_1": e1["edge_id"],
                        "edge_id_2": e2["edge_id"],
                        "bridge_1": b1,
                        "bridge_2": b2,
                        "doc_1": e1["source_doc_id"],
                        "doc_2": e2["source_doc_id"],
                    }
                )
                applied += 1
                break
        extra["e4_pairs"] = pairs_meta
    elif corruption_type == "E5_relation_swap":
        # Keep BOTH subject and object in the source sentence (so lexical grounding A2 stays high),
        # and corrupt semantics by reversing endpoints (on asymmetric relations) or swapping the predicate.
        symmetric = {
            "borders", "shares border with", "spouse", "married to", "married",
            "same as", "rivalry with", "related to", "sibling", "brother", "sister",
            "co-star", "partner", "opposite", "near", "adjacent to",
        }
        indices = list(range(n_clean))
        rng.shuffle(indices)
        for idx in indices:
            if applied >= n_target:
                break
            e = out[idx]
            ks = canonical_key(e["subject"])
            ko = canonical_key(e["object"])
            rel = e["relation"]
            did_swap = False

            if rel not in symmetric and rng.random() < 0.5 and (ko, rel, ks) not in existing_triples:
                e["orig_subject"], e["orig_object"] = e["subject"], e["object"]
                e["subject"], e["object"] = e["object"], e["subject"]
                e["subject_grounded"], e["object_grounded"] = e["object_grounded"], e["subject_grounded"]
                e["subject_in_title_or_sent"], e["object_in_title_or_sent"] = (
                    e["object_in_title_or_sent"],
                    e["subject_in_title_or_sent"],
                )
                e["e5_mode"] = "direction_flip"
                existing_triples.add((ko, rel, ks))
                did_swap = True
            else:
                cand_rels = [r for r in rel_list if r != rel and (ks, r, ko) not in existing_triples]
                if cand_rels:
                    new_rel = rng.choice(cand_rels)
                    e["orig_relation"] = rel
                    e["relation"] = new_rel
                    e["e5_mode"] = "predicate_swap"
                    existing_triples.add((ks, new_rel, ko))
                    did_swap = True

            if not did_swap:
                continue
            e["claim"] = build_edge_claim(e["subject"], e["relation"], e["object"])
            e["is_corrupted"] = True
            e["corruption_type"] = corruption_type
            applied += 1
    else:
        raise ValueError(f"Unknown corruption_type: {corruption_type}")

    meta = {
        "type": corruption_type,
        "rate": rate,
        "seed": seed,
        "n_clean": n_clean,
        "n_target": n_target,
        "n_applied": applied,
        **extra,
    }
    return out, alias_merges, meta


def path_crosses_conflated_bridge(
    edges: list[Any],
    directions: list[str],
    alias_merges: dict[str, str],
) -> bool:
    """True iff two adjacent edges share a merged node via distinct canonical surface keys."""
    if not alias_merges or len(edges) < 2:
        return False
    for i in range(len(edges) - 1):
        e_prev, e_next = edges[i], edges[i + 1]
        surf_prev = e_prev.object if directions[i] == "fwd" else e_prev.subject
        surf_next = e_next.subject if directions[i + 1] == "fwd" else e_next.object
        if canonical_key(surf_prev) != canonical_key(surf_next):
            return True
    return False
