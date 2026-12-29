from __future__ import annotations

import re
from dataclasses import dataclass, field

_ART_RE = re.compile(r"^(?:the|a|an)\s+", flags=re.IGNORECASE)
_PUNCT_RE = re.compile(r"[^a-z0-9\s]")
_WS_RE = re.compile(r"\s+")
_STOP = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "by", "and", "or",
    "who", "what", "when", "where", "which", "whom", "whose", "was", "were",
    "is", "are", "did", "does", "do", "that", "from", "with", "same", "both",
}


def canonical_key(name: str) -> str:
    """Deterministic key without fuzzy merging."""
    s = (name or "").lower().strip()
    s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    s = _ART_RE.sub("", s).strip()
    return s


def content_tokens(text: str) -> set[str]:
    return {t for t in canonical_key(text).split() if len(t) > 1 and t not in _STOP}


@dataclass
class EntityEntry:
    canonical_id: str
    canonical_key: str
    display_name: str
    aliases: set[str] = field(default_factory=set)


class EntityRegistry:
    def __init__(self) -> None:
        self._key_to_id: dict[str, str] = {}
        self.entries: dict[str, EntityEntry] = {}

    def register(self, surface: str) -> str:
        clean_surface = surface.strip()
        key = canonical_key(clean_surface) or clean_surface.lower()
        if key not in self._key_to_id:
            cid = f"E{len(self._key_to_id) + 1:04d}"
            self._key_to_id[key] = cid
            self.entries[cid] = EntityEntry(
                canonical_id=cid,
                canonical_key=key,
                display_name=clean_surface,
                aliases={clean_surface},
            )
        else:
            cid = self._key_to_id[key]
            self.entries[cid].aliases.add(clean_surface)
        return cid


def link_question_entities(
    question: str,
    registry: EntityRegistry,
    max_seeds: int = 8,
) -> list[str]:
    """Exact normalized phrase hits first, then lexical overlap fallback."""
    q_norm = f" {canonical_key(question)} "
    q_toks = content_tokens(question)

    exact: list[tuple[int, str]] = []
    overlap: list[tuple[float, str]] = []
    for cid, entry in registry.entries.items():
        if len(entry.canonical_key) >= 2 and f" {entry.canonical_key} " in q_norm:
            exact.append((len(entry.canonical_key), cid))
        elif q_toks:
            ntoks = content_tokens(entry.canonical_key)
            inter = len(q_toks & ntoks)
            if inter >= 1:
                overlap.append((inter / max(len(ntoks), 1), cid))

    exact.sort(key=lambda x: (-x[0], x[1]))
    seeds = [cid for _, cid in exact[:max_seeds]]

    if len(seeds) < 2:
        overlap.sort(key=lambda x: (-x[0], x[1]))
        for _, cid in overlap:
            if cid not in seeds:
                seeds.append(cid)
            if len(seeds) >= min(max_seeds, 6):
                break
    return seeds