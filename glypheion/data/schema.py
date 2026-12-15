"""Normalized inscription schema for Linear A and Linear B corpora."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class InscriptionRecord:
    """Normalized representation of a single Aegean script inscription."""

    inscription_id: str
    script: str  # "linear_a" or "linear_b"
    source: str
    site: str = ""
    scribe_hand: str = ""
    raw_unicode_glyphs: list[str] = field(default_factory=list)
    transliterated_tokens: list[str] = field(default_factory=list)
    logograms: list[str] = field(default_factory=list)
    numerals: list[str] = field(default_factory=list)
    image_path: str = ""
    damage_mask: list[bool] = field(default_factory=list)
    lines: list[list[str]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a Parquet/JSONL-compatible dictionary."""
        return asdict(self)
