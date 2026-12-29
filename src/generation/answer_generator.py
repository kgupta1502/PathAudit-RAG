from __future__ import annotations

from typing import Any

from src.data.normalize import SentenceRecord
from src.extraction.local_llm import LocalLLMClient

ANSWER_SYSTEM_PROMPT = (
    "Answer the question using ONLY the provided evidence sentences. "
    "Return ONLY the shortest exact answer (entity name, date, number, term, or yes/no). "
    "Never output a full sentence, explanation, citations, or standalone pronouns ('he', 'she', 'it'). "
    "If the provided evidence does not contain the answer, output exactly: INSUFFICIENT EVIDENCE"
)


def generate_answer(
    question: str,
    evidence_sent_ids: list[str],
    sent_map: dict[str, SentenceRecord],
    llm: LocalLLMClient,
    max_tokens: int = 48,
) -> dict[str, Any]:
    ordered_ids = sorted(set(evidence_sent_ids))
    lines = [
        f"[{sid} | {sent_map[sid].doc_title}] {sent_map[sid].text}"
        for sid in evidence_sent_ids
        if sid in sent_map
    ]
    user_prompt = "Evidence:\n" + "\n".join(lines) + f"\n\nQuestion: {question}\nAnswer:"

    resp = llm.chat(
        user_prompt=user_prompt,
        system_prompt=ANSWER_SYSTEM_PROMPT,
        temperature=0.0,
        max_tokens=max_tokens,
        json_schema=None,
        extra_key=f"ans_v2:{','.join(ordered_ids)}",
        retries=1,
    )
    ans = resp.content.strip().splitlines()[0].strip() if resp.content.strip() else ""
    return {
        "answer": ans,
        "cached": resp.cached,
        "latency_s": round(resp.latency_s, 4),
        "completion_tokens": resp.completion_tokens,
        "error": resp.error,
        "used_sent_ids": [sid for sid in evidence_sent_ids if sid in sent_map],
    }