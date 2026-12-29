from __future__ import annotations

from dataclasses import asdict
from typing import Any

import networkx as nx

from src.extraction.provenance import EdgeRecord, is_junk_entity
from src.graph.entity_linking import EntityRegistry, canonical_key


def build_evidence_graph(
    raw_edges: list[dict[str, Any]],
    alias_merges: dict[str, str] | None = None,
) -> tuple[nx.MultiDiGraph, EntityRegistry, dict[str, EdgeRecord]]:
    """Build directed labeled multigraph preserving exact sentence and title provenance."""
    graph = nx.MultiDiGraph()
    registry = EntityRegistry()
    edge_map: dict[str, EdgeRecord] = {}
    seen_keys: set[tuple[str, str, str, str]] = set()
    merges = alias_merges or {}

    for item in raw_edges:
        if is_junk_entity(item["subject"]) or is_junk_entity(item["object"]):
            continue
        s_key = canonical_key(item["subject"])
        o_key = canonical_key(item["object"])
        subj_id = registry.register(merges.get(s_key, item["subject"]))
        obj_id = registry.register(merges.get(o_key, item["object"]))
        if subj_id == obj_id:
            continue

        dedup = (subj_id, item["relation"], obj_id, item["source_sent_id"])
        if dedup in seen_keys:
            continue
        seen_keys.add(dedup)

        raw_eid = item.get("edge_id")
        eid = (
            raw_eid
            if isinstance(raw_eid, str) and raw_eid and raw_eid not in edge_map
            else f"R{len(edge_map) + 1:05d}"
        )
        rec = EdgeRecord(
            edge_id=eid,
            subject=item["subject"],
            subject_id=subj_id,
            relation=item["relation"],
            object=item["object"],
            object_id=obj_id,
            claim=item["claim"],
            source_doc_id=item["source_doc_id"],
            source_doc_title=str(item.get("source_doc_title", "")),
            source_sent_id=item["source_sent_id"],
            source_sentence=item["source_sentence"],
            subject_grounded=bool(item.get("subject_grounded", False)),
            object_grounded=bool(item.get("object_grounded", False)),
            subject_in_title_or_sent=bool(item.get("subject_in_title_or_sent", False)),
            object_in_title_or_sent=bool(item.get("object_in_title_or_sent", False)),
            is_corrupted=bool(item.get("is_corrupted", False)),
            corruption_type=item.get("corruption_type"),
        )

        for nid in (subj_id, obj_id):
            ent = registry.entries[nid]
            graph.add_node(nid, label=ent.display_name, canonical_key=ent.canonical_key)

        graph.add_edge(subj_id, obj_id, key=eid, **asdict(rec))
        edge_map[eid] = rec

    return graph, registry, edge_map


def serialize_graph(edge_map: dict[str, EdgeRecord]) -> list[dict[str, Any]]:
    return [asdict(edge_map[eid]) for eid in sorted(edge_map.keys())]