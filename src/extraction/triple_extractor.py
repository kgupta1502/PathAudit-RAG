from __future__ import annotations

import json
from collections import Counter
from typing import Any

from json_repair import repair_json

from src.data.normalize import DocumentRecord
from src.extraction.local_llm import LocalLLMClient
from src.extraction.provenance import validate_raw_triple

TRIPLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "triples": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "s": {"type": "string"},
                    "r": {"type": "string"},
                    "o": {"type": "string"},
                    "sid": {"type": "string"},
                },
                "required": ["s", "r", "o", "sid"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["triples"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "Extract up to 8 explicit, high-value factual triples from numbered sentences. "
    "Use the full document title to resolve pronouns ('he', 'she', 'it', 'the film', 'its'). "
    "Keep subject and object concise (1-5 words; exact entity names, dates, numbers, locations, or works — never full clauses). "
    "Use short predicates (e.g., 'directed by', 'body double for', 'born in', 'located in', 'borders', 'owned by', 'spouse', 'acquired', 'joined'). "
    "Skip minor trivia unless no other facts exist. Do not invent facts. Output valid JSON matching the schema."
)


def extract_document_triples(
    doc: DocumentRecord,
    llm: LocalLLMClient,
    max_triples_per_doc: int = 8,
    max_tokens: int = 448,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract compact, schema-validated triples for one document with deterministic sentence binding."""
    sent_map = {s.sent_id: s for s in doc.sentences}
    sent_block = "\n".join(f"[{s.sent_id}] {s.text}" for s in doc.sentences)
    user_prompt = (
        f"Title: {doc.title}\n"
        f"Sentences:\n{sent_block}\n\n"
        "Return JSON: {\"triples\": [{\"s\": ..., \"r\": ..., \"o\": ..., \"sid\": ...}]}"
    )

    resp = llm.chat(
        user_prompt=user_prompt,
        system_prompt=SYSTEM_PROMPT,
        temperature=0.0,
        max_tokens=max_tokens,
        json_schema=TRIPLE_SCHEMA,
        schema_name="doc_triples",
        extra_key=f"doc_v2:{doc.title}",
        retries=2,
    )

    diag: dict[str, Any] = {
        "doc_id": doc.doc_id,
        "cached": resp.cached,
        "latency_s": round(resp.latency_s, 4),
        "completion_tokens": resp.completion_tokens,
        "finish_reason": resp.finish_reason,
        "used_schema": resp.used_schema,
        "json_repaired": False,
        "parse_failed": False,
        "truncated_items": 0,
        "accepted": 0,
        "rejected": {},
        "llm_error": resp.error,
    }

    if resp.error or not resp.content:
        diag["parse_failed"] = True
        return [], diag

    parsed: Any = None
    try:
        parsed = json.loads(resp.content)
    except json.JSONDecodeError:
        try:
            repaired = repair_json(resp.content)
            parsed = json.loads(repaired)
            diag["json_repaired"] = True
        except Exception:
            diag["parse_failed"] = True
            return [], diag

    raw_val = parsed.get("triples") if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
    raw_items = raw_val if isinstance(raw_val, list) else []
    if len(raw_items) > max_triples_per_doc:
        diag["truncated_items"] = len(raw_items) - max_triples_per_doc
        raw_items = raw_items[:max_triples_per_doc]

    accepted: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    rej_counts: Counter[str] = Counter()

    for item in raw_items:
        validated, err = validate_raw_triple(item, sent_map)
        if err or validated is None:
            rej_counts[err or "unknown"] += 1
            continue
        dedup_key = (
            validated["subject"].lower(),
            validated["relation"],
            validated["object"].lower(),
            validated["source_sent_id"],
        )
        if dedup_key in seen:
            rej_counts["duplicate"] += 1
            continue
        seen.add(dedup_key)
        accepted.append(validated)

    diag["accepted"] = len(accepted)
    diag["rejected"] = dict(rej_counts)
    return accepted, diag