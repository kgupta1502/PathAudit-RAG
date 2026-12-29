from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src.data.normalize import SentenceRecord

_STOP = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "by", "and", "or", "is", "was", "as"}
_WORD_RE = re.compile(r"[a-z0-9]+")

_NOUN_RELATIONS = {
    "director", "writer", "screenwriter", "producer", "spouse", "wife", "husband",
    "father", "mother", "parent", "child", "founder", "author", "performer",
    "owner", "capital", "nationality", "genre", "country", "occupation", "language",
    "publisher", "stadium", "conference", "winner", "location", "alma mater",
    "composer", "creator", "developer", "headquarters", "successor", "predecessor",
    "member", "leader", "president", "coach", "label", "network", "birthplace",
    "deathplace", "year", "date", "born", "died", "administrative seat",
}
_PREP_ENDINGS = (" by", " in", " at", " of", " on", " to", " from", " with", " for", " as", " into")
_COPULA_STARTS = ("is ", "was ", "are ", "were ", "has ", "have ", "had ")
_HAS_ALNUM_RE = re.compile(r"[a-z0-9]", flags=re.IGNORECASE)
_JUNK_ENTITIES = {"true", "false", "null", "none", "n/a", "na"}
_NOUN_PREP_RELATIONS = {
    "rivalry with", "relationship with", "connection with",
    "border with", "partnership with", "affiliation with",
}
_ING_STOP = {
    "bring", "cling", "fling", "sling", "sting", "swing", "wring",
    "thing", "string", "spring", "during",
}


def normalize_relation_text(rel: str) -> str:
    return re.sub(r"\s+", " ", (rel or "").strip().strip(".,;:")).lower()


def verbalize_relation(rel: str) -> str:
    """Convert short KG predicate into a deterministic verb phrase for NLI hypotheses."""
    r = normalize_relation_text(rel)
    if not r:
        return "is related to"
    if r.startswith(_COPULA_STARTS):
        return r
    if r in _NOUN_RELATIONS:
        if r in {"born", "died"}:
            return f"was {r} in"
        return f"has {r}"
    if r.endswith(_PREP_ENDINGS) and not r.endswith("ed") and r.split()[0].endswith(("ed", "en", "wn", "rn", "lt")):
        return f"is {r}"
    if r == "screenplay by":
        return "has screenplay by"
    if r in _NOUN_PREP_RELATIONS:
        return f"has a {r}"
    if len(r.split()) == 1 and len(r) > 4 and r.endswith("ing") and r not in _ING_STOP:
        return f"is {r}"
    return r


def build_edge_claim(subject: str, relation: str, obj: str) -> str:
    return f"{subject.strip()} {verbalize_relation(relation)} {obj.strip()}."


def _tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if len(t) > 1 and t not in _STOP}


def entity_in_text(entity: str, text: str) -> bool:
    ent_low = entity.lower().strip()
    txt_low = text.lower()
    if not ent_low:
        return False
    if ent_low in txt_low:
        return True
    et = _tokens(ent_low)
    if not et:
        return False
    return len(et & _tokens(txt_low)) / len(et) >= 0.5


@dataclass(frozen=True)
class EdgeRecord:
    edge_id: str
    subject: str
    subject_id: str
    relation: str
    object: str
    object_id: str
    claim: str
    source_doc_id: str
    source_sent_id: str
    source_sentence: str
    subject_grounded: bool
    object_grounded: bool
    source_doc_title: str = ""
    subject_in_title_or_sent: bool = False
    object_in_title_or_sent: bool = False
    is_corrupted: bool = False
    corruption_type: str | None = None


def is_junk_entity(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    if not _HAS_ALNUM_RE.search(t):
        return True
    return t.lower() in _JUNK_ENTITIES


def validate_raw_triple(
    raw: dict[str, Any],
    sent_map: dict[str, SentenceRecord],
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate field types and bind exact original source sentence + doc title from sent_map."""
    if not isinstance(raw, dict):
        return None, "not_dict"
    raw_s, raw_r, raw_o, raw_sid = raw.get("s"), raw.get("r"), raw.get("o"), raw.get("sid")
    if not all(isinstance(v, str) for v in (raw_s, raw_r, raw_o, raw_sid)):
        return None, "invalid_field_type"

    subj = raw_s.strip()
    rel = normalize_relation_text(raw_r)
    obj = raw_o.strip()
    sid = raw_sid.strip()

    if not subj or not rel or not obj or not sid:
        return None, "empty_field"
    if subj.lower() == obj.lower():
        return None, "self_loop"
    if is_junk_entity(subj) or is_junk_entity(obj):
        return None, "junk_entity"
    if sid not in sent_map:
        return None, "invalid_sent_id"

    srec = sent_map[sid]
    ctx_with_title = f"{srec.doc_title}. {srec.text}"
    return (
        {
            "subject": subj,
            "relation": rel,
            "object": obj,
            "claim": build_edge_claim(subj, rel, obj),
            "source_doc_id": srec.doc_id,
            "source_doc_title": srec.doc_title,
            "source_sent_id": srec.sent_id,
            "source_sentence": srec.text,
            "subject_grounded": entity_in_text(subj, srec.text),
            "object_grounded": entity_in_text(obj, srec.text),
            "subject_in_title_or_sent": entity_in_text(subj, ctx_with_title),
            "object_in_title_or_sent": entity_in_text(obj, ctx_with_title),
        },
        None,
    )