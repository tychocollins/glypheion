"""Phase 1: Automated Open-Corpus Ingestion for Linear A & Linear B.

Fetches and normalizes machine-readable Aegean script corpora directly from public
GitHub repositories into canonical Parquet and JSONL datasets:
- Linear B (Ground-Truth Control):
    * mwenge/linearb.xyz (LinearBInscriptions.js + facsimiles)
    * InsiderPhD/Linear-B-Dataset (supplementary tablet/word CSVs)
- Linear A (Undeciphered Target):
    * mwenge/lineara.xyz (LinearAInscriptions.js + 3,400+ images + glyph bounding boxes)
    * plasma-ai/kaphtor (Apache-2.0 reconciled 1,719-inscription corpus & sign registry)
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from glypheion.data.schema import InscriptionRecord

REPO_SPECS: dict[str, str] = {
    "mwenge_lineara_xyz": "https://github.com/mwenge/lineara.xyz",
    "mwenge_linearb_xyz": "https://github.com/mwenge/linearb.xyz",
    "insiderphd_linear_b": "https://github.com/InsiderPhD/Linear-B-Dataset",
    "plasma_ai_kaphtor": "https://github.com/plasma-ai/kaphtor",
}

# Unicode codepoint ranges for Aegean scripts
LINEAR_B_SYLLABARY_RANGE = (0x10000, 0x1005F)
LINEAR_B_IDEOGRAM_RANGE = (0x10080, 0x100FF)
AEGEAN_NUMBER_RANGE = (0x10100, 0x1013F)
LINEAR_A_RANGE = (0x10600, 0x1077F)

# Damage / lacuna markers in mwenge & GORILA transcriptions
DAMAGE_CHARS = {"[", "]", "𐝫", "…", "†", "?", "⟦", "⟧"}
FRACTION_CHARS = {"¹", "²", "³", "⁴", "⁵", "⁶", "⁷", "⁸", "⁹", "⁰", "⁄", "½", "¼", "¾", "⅓", "⅔", "⅕", "⅙", "⅛"}
LINEA_FRACTION_RANGE = (0x10740, 0x10767)

NUMERAL_RE = re.compile(r"^[\d.,]+$|^[\d¹²³⁴⁵⁶⁷⁸⁹⁰⁄½¼¾⅓⅔⅕⅙⅛]+$")
LINEAR_A_LOGOGRAM_RE = re.compile(
    r"^(VIN|GRA|OLE|OLIV|FIC|CYP|NI|OVIS|BOS|SUS|CAP|VIR|MUL|HORD|FAR|TELA|LANA|AES|AUR|ARG|VAS|"
    r"\*\d+[A-Z0-9+]*|AB\d+|A\d{3}[a-z]?)$"
)
LINEAR_B_LOGOGRAM_RE = re.compile(
    r"^(VIR|MUL|OVIS|CAP|SUS|BOS|EQU|CERV|GRA|HORD|OLIV|VIN|OLE|NI|FIC|CYP|AROM|TELA|LANA|"
    r"AES|AUR|ARG|ROTA|CUR|BIG|CAPS|GALEA|TUN|PUG|HAS|SAG|EQU|ZE|MO|L|M|N|P|Q|T|V|S|Z|"
    r"\*\d+[A-Z0-9+]*)$"
)
SYLLABLE_TOKEN_RE = re.compile(r"^[a-zA-Z0-9*₂₃₄₅₆₇₈₉'()+/\[\]?-]+$")


def parse_js_map(path: Path) -> dict[str, dict[str, Any]]:
    """Parse a `var inscriptions = new Map([...])` JavaScript file into a Python dict."""
    text = path.read_text(encoding="utf-8")
    idx = text.index("new Map(")
    start = text.index("[", idx)
    raw = text[start:]
    raw = re.sub(r"\\u\{([0-9a-fA-F]+)\}", lambda m: chr(int(m.group(1), 16)), raw)
    raw = re.sub(r",(\s*[\]\}])", r"\1", raw)
    entries, _ = json.JSONDecoder().raw_decode(raw)
    return dict(entries)


def parse_js_const_object(path: Path) -> dict[str, Any]:
    """Parse a `const coordinates = { ... }` JavaScript file into a Python dict."""
    text = path.read_text(encoding="utf-8")
    start = text.index("{")
    raw = text[start:]
    raw = re.sub(r"\\u\{([0-9a-fA-F]+)\}", lambda m: chr(int(m.group(1), 16)), raw)
    raw = re.sub(r",(\s*[\]\}])", r"\1", raw)
    obj, _ = json.JSONDecoder().raw_decode(raw)
    return obj


def ensure_repos(raw_dir: Path, skip_clone: bool = False) -> dict[str, Path]:
    """Ensure all four public repositories are present locally under `raw_dir`."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, url in REPO_SPECS.items():
        target = raw_dir / name
        if not target.exists():
            if skip_clone:
                raise FileNotFoundError(
                    f"Missing repository {target}. Run without --skip-clone to fetch from {url}."
                )
            subprocess.run(
                ["git", "clone", "--depth", "1", url, str(target)],
                check=True,
            )
        paths[name] = target
    return paths


def _is_in_range(ch: str, bounds: tuple[int, int]) -> bool:
    cp = ord(ch)
    return bounds[0] <= cp <= bounds[1]


def _extract_unicode_glyphs(text: str, script: str) -> list[str]:
    glyphs: list[str] = []
    for ch in text:
        cp = ord(ch)
        if script == "linear_a":
            if LINEAR_A_RANGE[0] <= cp <= LINEAR_A_RANGE[1] or AEGEAN_NUMBER_RANGE[0] <= cp <= AEGEAN_NUMBER_RANGE[1]:
                glyphs.append(ch)
        else:
            if (
                LINEAR_B_SYLLABARY_RANGE[0] <= cp <= LINEAR_B_SYLLABARY_RANGE[1]
                or LINEAR_B_IDEOGRAM_RANGE[0] <= cp <= LINEAR_B_IDEOGRAM_RANGE[1]
                or AEGEAN_NUMBER_RANGE[0] <= cp <= AEGEAN_NUMBER_RANGE[1]
            ):
                glyphs.append(ch)
    return glyphs


def _is_numeral_token(tok: str) -> bool:
    cleaned = tok.strip().strip("[]()")
    if not cleaned:
        return False
    if NUMERAL_RE.match(cleaned):
        return True
    if any(ch in FRACTION_CHARS for ch in cleaned):
        return True
    return all(_is_in_range(ch, AEGEAN_NUMBER_RANGE) or _is_in_range(ch, LINEA_FRACTION_RANGE) for ch in cleaned)


def _is_damaged_token(raw_word: str, translit: str) -> bool:
    combined = f"{raw_word} {translit}"
    if any(ch in DAMAGE_CHARS for ch in combined):
        return True
    low = translit.lower().strip()
    return low in {"vest.", "vest", "vac.", "vac", "vacat", "deest", "lacuna", "..."}


def _clean_token(tok: str) -> str:
    return tok.strip().replace("\r", "")


def _split_lines(words: list[str]) -> list[list[str]]:
    lines: list[list[str]] = []
    current: list[str] = []
    for w in words:
        if w in {"\n", "\r\n"}:
            if current:
                lines.append(current)
                current = []
        elif w.strip() and w.strip() not in {"\r", "𐄁", "·"}:
            current.append(w.strip())
    if current:
        lines.append(current)
    return lines


def _pick_image_path(entry: dict[str, Any], repo_dir: Path) -> str:
    for field in ("facsimileImages", "images"):
        imgs = entry.get(field) or []
        for rel in imgs:
            candidate = repo_dir / rel
            if candidate.exists():
                return str(candidate)
    return ""


def ingest_linear_b(
    mwenge_lb_dir: Path,
    insiderphd_dir: Path,
) -> tuple[list[InscriptionRecord], dict[str, Any]]:
    """Parse Linear B inscriptions from mwenge/linearb.xyz and cross-check InsiderPhD CSVs."""
    raw_map = parse_js_map(mwenge_lb_dir / "LinearBInscriptions.js")
    records: list[InscriptionRecord] = []

    unique_syllabograms: set[str] = set()
    unique_unicode: set[str] = set()
    total_damaged = 0
    images_found = 0

    for ins_id, entry in raw_map.items():
        translit_raw: list[str] = entry.get("transliteratedWords") or []
        words_raw: list[str] = entry.get("words") or []
        transcription = entry.get("transcription") or ""

        raw_glyphs = _extract_unicode_glyphs(transcription, "linear_b")
        unique_unicode.update(raw_glyphs)

        tokens: list[str] = []
        logograms: list[str] = []
        numerals: list[str] = []
        damage_mask: list[bool] = []
        line_tokens: list[str] = []

        max_len = max(len(translit_raw), len(words_raw))
        for i in range(max_len):
            tw = _clean_token(translit_raw[i]) if i < len(translit_raw) else ""
            rw = _clean_token(words_raw[i]) if i < len(words_raw) else ""

            if tw == "\n" or rw == "\n" or (i < len(translit_raw) and translit_raw[i] == "\n"):
                line_tokens.append("\n")
                continue
            if not tw or tw in {"𐄁", "/", "|", ","}:
                continue

            damaged = _is_damaged_token(rw, tw)
            if tw in {"[", "]", "vest.", "vest", "vac.", "vac", "vacat"}:
                # Track lacuna token explicitly
                tokens.append("[DAMAGED]")
                damage_mask.append(True)
                total_damaged += 1
                line_tokens.append("[DAMAGED]")
                continue

            if _is_numeral_token(tw):
                numerals.append(tw)
                tokens.append(tw)
                damage_mask.append(damaged)
                if damaged:
                    total_damaged += 1
                line_tokens.append(tw)
                continue

            stripped = tw.strip("[]().,;:")
            if LINEAR_B_LOGOGRAM_RE.match(stripped) or (stripped.isupper() and len(stripped) >= 2 and "-" not in stripped):
                logograms.append(stripped)
            elif "-" in stripped or (stripped.islower() and stripped.isalpha()):
                for syl in stripped.split("-"):
                    s_clean = syl.strip("[]()?.,;:")
                    if s_clean and re.match(r"^[a-z0-9*₂₃₄₅₆₇₈₉]+$", s_clean):
                        unique_syllabograms.add(s_clean)

            tokens.append(tw)
            damage_mask.append(damaged)
            if damaged:
                total_damaged += 1
            line_tokens.append(tw)

        img_path = _pick_image_path(entry, mwenge_lb_dir)
        if img_path:
            images_found += 1

        records.append(
            InscriptionRecord(
                inscription_id=ins_id,
                script="linear_b",
                source="mwenge/linearb.xyz",
                site=str(entry.get("site") or ""),
                scribe_hand=str(entry.get("scribe") or ""),
                raw_unicode_glyphs=raw_glyphs,
                transliterated_tokens=tokens,
                logograms=logograms,
                numerals=numerals,
                image_path=img_path,
                damage_mask=damage_mask,
                lines=_split_lines(line_tokens),
                metadata={
                    "label": entry.get("label", ""),
                    "context": entry.get("context", ""),
                    "findspot": entry.get("findspot", ""),
                },
            )
        )

    # Cross-check InsiderPhD Linear-B-Dataset CSV stats
    insider_tablets = 0
    insider_words = 0
    insider_inflections = 0
    tablets_csv = insiderphd_dir / "tablet-sets" / "tablets.csv"
    if tablets_csv.exists():
        with tablets_csv.open(encoding="utf-8") as fh:
            insider_tablets = sum(1 for _ in csv.reader(fh, delimiter=";")) - 1
    words_csv = insiderphd_dir / "word-sets" / "words.csv"
    if words_csv.exists():
        with words_csv.open(encoding="utf-8") as fh:
            insider_words = sum(1 for _ in csv.reader(fh, delimiter=";")) - 1
    infl_csv = insiderphd_dir / "word-sets" / "inflection.csv"
    if infl_csv.exists():
        with infl_csv.open(encoding="utf-8") as fh:
            insider_inflections = sum(1 for _ in csv.reader(fh, delimiter=";")) - 1

    stats = {
        "inscriptions": len(records),
        "unique_syllabograms": len(unique_syllabograms),
        "unique_unicode_glyphs": len(unique_unicode),
        "total_tokens": sum(len(r.transliterated_tokens) for r in records),
        "damaged_tokens": total_damaged,
        "images_available": images_found,
        "sites": dict(Counter(r.site for r in records if r.site).most_common(10)),
        "insiderphd_cross_check": {
            "tablets_csv_rows": insider_tablets,
            "words_csv_rows": insider_words,
            "inflection_csv_rows": insider_inflections,
        },
    }
    return records, stats


def ingest_linear_a(
    mwenge_la_dir: Path,
    kaphtor_dir: Path,
) -> tuple[list[InscriptionRecord], dict[str, Any], dict[str, Any]]:
    """Parse Linear A inscriptions from mwenge/lineara.xyz & reconcile with plasma-ai/kaphtor."""
    raw_map = parse_js_map(mwenge_la_dir / "LinearAInscriptions.js")
    kaphtor_corpus_path = kaphtor_dir / "data" / "linear-a" / "corpus.json"
    kaphtor_corpus: dict[str, Any] = (
        json.loads(kaphtor_corpus_path.read_text(encoding="utf-8"))
        if kaphtor_corpus_path.exists()
        else {}
    )
    kaphtor_reg_path = kaphtor_dir / "data" / "linear-a" / "sign-registry.json"
    kaphtor_registry: dict[str, Any] = (
        json.loads(kaphtor_reg_path.read_text(encoding="utf-8"))
        if kaphtor_reg_path.exists()
        else {}
    )

    records: list[InscriptionRecord] = []
    unique_signs: set[str] = set()
    unique_unicode: set[str] = set()
    total_damaged = 0
    images_found = 0
    kaphtor_matched = 0

    for ins_id, entry in raw_map.items():
        k_entry = kaphtor_corpus.get(ins_id)
        if k_entry is not None:
            kaphtor_matched += 1

        translit_raw: list[str] = entry.get("transliteratedWords") or []
        words_raw: list[str] = entry.get("words") or []
        transcription = entry.get("transcription") or entry.get("parsedInscription") or ""

        raw_glyphs = _extract_unicode_glyphs(transcription, "linear_a")
        unique_unicode.update(raw_glyphs)

        tokens: list[str] = []
        logograms: list[str] = []
        numerals: list[str] = []
        damage_mask: list[bool] = []
        line_tokens: list[str] = []

        max_len = max(len(translit_raw), len(words_raw))
        for i in range(max_len):
            tw_raw = translit_raw[i] if i < len(translit_raw) else ""
            rw_raw = words_raw[i] if i < len(words_raw) else ""

            if tw_raw == "\n" or rw_raw == "\n":
                line_tokens.append("\n")
                continue

            tw = _clean_token(tw_raw)
            rw = _clean_token(rw_raw)
            if not tw or tw in {"𐄁", "·"}:
                continue

            damaged = _is_damaged_token(rw, tw)
            if tw in {"[", "]", "𐝫", "…", "lacuna"}:
                tokens.append("[DAMAGED]")
                damage_mask.append(True)
                total_damaged += 1
                line_tokens.append("[DAMAGED]")
                continue

            if _is_numeral_token(tw):
                numerals.append(tw)
                tokens.append(tw)
                damage_mask.append(damaged)
                if damaged:
                    total_damaged += 1
                line_tokens.append(tw)
                continue

            stripped = tw.strip("[]().,;:")
            if LINEAR_A_LOGOGRAM_RE.match(stripped):
                logograms.append(stripped)

            # Collect individual sign IDs (hyphen-delimited syllabograms / *NNN signs)
            for part in stripped.split("-"):
                p = part.strip("[]()?.,;:")
                if p and not _is_numeral_token(p):
                    unique_signs.add(p)

            tokens.append(tw)
            damage_mask.append(damaged)
            if damaged:
                total_damaged += 1
            line_tokens.append(tw)

        img_path = _pick_image_path(entry, mwenge_la_dir)
        if img_path:
            images_found += 1

        meta: dict[str, Any] = {
            "context": entry.get("context", ""),
            "findspot": entry.get("findspot", ""),
            "support": entry.get("support", ""),
            "in_kaphtor": k_entry is not None,
        }
        if k_entry is not None:
            meta["kaphtor_provenance"] = k_entry.get("source_provenance", "")
            meta["gorila_volume"] = k_entry.get("gorila_volume")

        # Also capture inscription photo if available alongside facsimile
        ins_imgs = entry.get("images") or []
        if ins_imgs:
            cand = mwenge_la_dir / ins_imgs[0]
            if cand.exists():
                meta["inscription_image_path"] = str(cand)

        records.append(
            InscriptionRecord(
                inscription_id=ins_id,
                script="linear_a",
                source="mwenge/lineara.xyz+plasma-ai/kaphtor",
                site=str(entry.get("site") or (k_entry.get("site", "") if k_entry else "")),
                scribe_hand=str(entry.get("scribe") or (k_entry.get("scribe", "") if k_entry else "")),
                raw_unicode_glyphs=raw_glyphs,
                transliterated_tokens=tokens,
                logograms=logograms,
                numerals=numerals,
                image_path=img_path,
                damage_mask=damage_mask,
                lines=_split_lines(line_tokens),
                metadata=meta,
            )
        )

    # Parse glyph bounding-box image map from mwenge/lineara.xyz
    glyph_boxes: dict[str, Any] = {}
    items_im_path = mwenge_la_dir / "items_image_map.js"
    if items_im_path.exists():
        glyph_boxes = parse_js_const_object(items_im_path)

    all_images_on_disk = list((mwenge_la_dir / "images").glob("*.jpg")) + list(
        (mwenge_la_dir / "images").glob("*.png")
    )

    kaphtor_signs = kaphtor_registry.get("signs", [])
    kaphtor_sign_count = len(kaphtor_signs) if isinstance(kaphtor_signs, (list, dict)) else 0

    stats = {
        "inscriptions": len(records),
        "unique_signs": len(unique_signs),
        "unique_unicode_glyphs": len(unique_unicode),
        "total_tokens": sum(len(r.transliterated_tokens) for r in records),
        "damaged_tokens": total_damaged,
        "inscriptions_with_images": images_found,
        "total_image_files": len(all_images_on_disk),
        "mapped_glyph_images": len(glyph_boxes),
        "sites": dict(Counter(r.site for r in records if r.site).most_common(10)),
        "kaphtor_cross_check": {
            "kaphtor_inscriptions": len(kaphtor_corpus),
            "reconciled_overlap": kaphtor_matched,
            "kaphtor_sign_registry_entries": kaphtor_sign_count,
        },
    }
    return records, stats, glyph_boxes


def save_corpus(records: list[InscriptionRecord], out_dir: Path, stem: str) -> tuple[Path, Path]:
    """Write normalized records to both Parquet and JSONL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{stem}.jsonl"
    parquet_path = out_dir / f"{stem}.parquet"

    rows = [r.to_dict() for r in records]
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Convert nested metadata dict to JSON string for clean Arrow/Parquet serialization
    parquet_rows = []
    for row in rows:
        pr = dict(row)
        pr["metadata"] = json.dumps(pr["metadata"], ensure_ascii=False)
        pr["lines"] = json.dumps(pr["lines"], ensure_ascii=False)
        parquet_rows.append(pr)

    df = pd.DataFrame(parquet_rows)
    df.to_parquet(parquet_path, index=False)
    return parquet_path, jsonl_path


def load_corpus_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load normalized JSONL corpus records."""
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def run_ingestion(
    data_dir: Path = Path("data"),
    skip_clone: bool = False,
) -> dict[str, Any]:
    """Execute full Phase 1 ingestion for Linear B and Linear A."""
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    repos = ensure_repos(raw_dir, skip_clone=skip_clone)

    lb_records, lb_stats = ingest_linear_b(
        repos["mwenge_linearb_xyz"],
        repos["insiderphd_linear_b"],
    )
    save_corpus(lb_records, processed_dir, "linear_b")

    la_records, la_stats, glyph_boxes = ingest_linear_a(
        repos["mwenge_lineara_xyz"],
        repos["plasma_ai_kaphtor"],
    )
    save_corpus(la_records, processed_dir, "linear_a")

    boxes_path = processed_dir / "linear_a_glyph_boxes.json"
    boxes_path.write_text(json.dumps(glyph_boxes, ensure_ascii=False), encoding="utf-8")

    summary = {
        "linear_b": lb_stats,
        "linear_a": la_stats,
    }
    stats_path = processed_dir / "corpus_stats.json"
    stats_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
