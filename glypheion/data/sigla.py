"""SigLA & pyaegean paleographic metadata loader for Linear A.

Integrates Cambridge/INRIA SigLA decoded corpus (`sigla_db.json`, 802 documents with
per-position certainty, erasure, hidden, and sign-role tags) and `ryanpavlicek/pyaegean`
sign inventory metadata into GLYPHEION's Phase 3 discovery modules.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_SIGLA_PATH = Path("data/raw/plasma_ai_kaphtor/data/linear-a/sigla_db.json")
DEFAULT_PYAEGEAN_SIGNS_PATH = Path(
    "data/raw/ryanpavlicek_pyaegean/src/aegean/data/bundled/lineara/signs.json"
)


def _norm_sigla_label(sign_entry: dict[str, Any]) -> str:
    phon = sign_entry.get("phon")
    if phon:
        return str(phon).strip().upper()
    code = sign_entry.get("code") or sign_entry.get("sign_id") or ""
    s = str(code).strip().upper()
    if s.startswith("AB") and s[2:].isdigit():
        return f"*{int(s[2:])}"
    if s.startswith("A") and s[1:].isdigit():
        return f"*{int(s[1:])}"
    return s


def load_sigla_index(
    sigla_path: Path = DEFAULT_SIGLA_PATH,
    pyaegean_signs_path: Path = DEFAULT_PYAEGEAN_SIGNS_PATH,
) -> dict[str, Any]:
    """Load SigLA per-document certainty/erasure/role flags and pyaegean sign metadata."""
    doc_by_corpus_id: dict[str, dict[str, Any]] = {}
    role_counts: dict[str, Counter[str]] = defaultdict(Counter)
    certain_counts: Counter[str] = Counter()
    total_counts: Counter[str] = Counter()
    sign_sites: dict[str, set[str]] = defaultdict(set)

    total_positions = 0
    uncertain_positions = 0
    erased_positions = 0
    unread_positions = 0

    if sigla_path.exists():
        raw = json.loads(sigla_path.read_text(encoding="utf-8"))
        documents = raw.get("documents") or {}
        for _sigla_id, doc in documents.items():
            corpus_key = str(doc.get("corpus_key") or doc.get("corpus_id") or "").strip()
            site = str(doc.get("site") or "").strip()
            positions = doc.get("positions") or []

            uncertain_labels: set[str] = set()
            erased_labels: set[str] = set()
            pos_details: list[dict[str, Any]] = []

            for pos in positions:
                total_positions += 1
                is_read = bool(pos.get("read", True))
                is_certain = bool(pos.get("certain", True))
                is_erased = bool(pos.get("erased", False))
                is_hidden = bool(pos.get("hidden", False))
                role = str(pos.get("role") or "unknown")

                if not is_read:
                    unread_positions += 1
                if not is_certain:
                    uncertain_positions += 1
                if is_erased:
                    erased_positions += 1

                signs = pos.get("signs") or []
                labels = [_norm_sigla_label(se) for se in signs if se]
                for lbl in labels:
                    if not lbl:
                        continue
                    total_counts[lbl] += 1
                    role_counts[lbl][role] += 1
                    if site:
                        sign_sites[lbl].add(site)
                    if is_certain and is_read and not is_erased and not is_hidden:
                        certain_counts[lbl] += 1
                    if not is_certain or not is_read:
                        uncertain_labels.add(lbl)
                    if is_erased or is_hidden:
                        erased_labels.add(lbl)

                pos_details.append(
                    {
                        "labels": labels,
                        "read": is_read,
                        "certain": is_certain,
                        "erased": is_erased,
                        "hidden": is_hidden,
                        "role": role,
                    }
                )

            if corpus_key:
                doc_by_corpus_id[corpus_key] = {
                    "sigla_id": doc.get("sigla_id", corpus_key),
                    "site": site,
                    "period": str(doc.get("period") or ""),
                    "support": str(doc.get("support") or ""),
                    "uncertain_labels": sorted(uncertain_labels),
                    "erased_labels": sorted(erased_labels),
                    "n_positions": len(positions),
                    "n_flagged": sum(
                        1
                        for p in pos_details
                        if (not p["read"]) or (not p["certain"]) or p["erased"] or p["hidden"]
                    ),
                    "positions": pos_details,
                }

    # Merge pyaegean sign metadata (Linear B lineage & alt glyphs)
    pyaegean_meta: dict[str, dict[str, Any]] = {}
    if pyaegean_signs_path.exists():
        p_signs = json.loads(pyaegean_signs_path.read_text(encoding="utf-8"))
        if isinstance(p_signs, list):
            for entry in p_signs:
                lbl = str(entry.get("label") or "").strip().upper()
                if lbl:
                    pyaegean_meta[lbl] = {
                        "glyph": entry.get("glyph", ""),
                        "shared_with_linear_b": bool(entry.get("sharedWithLinearB", False)),
                        "linear_a_only": bool(entry.get("linearAOnly", False)),
                        "confidence": entry.get("confidence"),
                    }

    sign_profiles: dict[str, dict[str, Any]] = {}
    all_labels = set(total_counts.keys()) | set(pyaegean_meta.keys())
    for lbl in sorted(all_labels):
        tot = total_counts[lbl]
        dom_role = role_counts[lbl].most_common(1)[0][0] if role_counts[lbl] else "unknown"
        cert_rate = (certain_counts[lbl] / tot) if tot > 0 else 1.0
        pm = pyaegean_meta.get(lbl, {})
        sign_profiles[lbl] = {
            "sigla_role": dom_role,
            "sigla_role_counts": dict(role_counts[lbl]),
            "sigla_total": int(tot),
            "sigla_certainty_rate": round(float(cert_rate), 4),
            "sigla_sites": sorted(sign_sites[lbl]),
            "shared_with_linear_b": pm.get("shared_with_linear_b"),
            "linear_a_only": pm.get("linear_a_only"),
        }

    return {
        "stats": {
            "sigla_documents": len(doc_by_corpus_id),
            "sigla_positions_audited": total_positions,
            "sigla_uncertain_positions": uncertain_positions,
            "sigla_erased_positions": erased_positions,
            "sigla_unread_positions": unread_positions,
            "pyaegean_signs_loaded": len(pyaegean_meta),
        },
        "doc_by_corpus_id": doc_by_corpus_id,
        "sign_profiles": sign_profiles,
    }
