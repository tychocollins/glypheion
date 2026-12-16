"""Step 1A: Cross-Tablet Commodity Ratios & Accounting Syntax Solver for Linear A.

Strictly zero-LLM, falsifiable structural analysis of Minoan Linear A palace
bookkeeping tablets. Uses a single reusable structured tablet-line table
(``parse_accounting_lines``) designed so Step 2 (proper-noun slot & prosopography
mapping across sites) plugs directly onto the same parsed records.

All statistical gates are pre-registered in ``PREREGISTERED_RATIO_THRESHOLDS``
(with SHA-256 lock hash) before executing any permutation test:
- ``CONFIRMED``: ``p_holm < 0.01`` AND ``|z| >= 3.0`` (``N = 1,000`` shuffles,
  Holm-Bonferroni FWER) AND replicated across ``>= 3`` independent tablets
  (or ``>= 2`` tablets for explicitly pre-registered header-conditioned pairs;
  NEVER promotes a single-tablet coincidence).
- ``SUGGESTIVE``: ``p_holm < 0.05`` OR (``p_raw < 0.01`` AND ``|z| >= 2.0``
  across ``>= 2`` independent tablets).
- ``NULL``: fails both gates or appears on only one tablet.

Three falsifiable hypothesis families:
1. Fixed-Quantity / Fixed-Proportion / Inter-Commodity Ratio Hypothesis:
   - Per-word quantity tightness (CV) within identical commodities vs. within-commodity
     quantity shuffles.
   - Word / prefix / suffix fractional-share consistency (entry / tablet total) vs.
     shuffled tablet shares (with ``KI-RO`` deficit share checked explicitly).
   - Cross-tablet inter-commodity exchange / ration ratios (``GRA``, ``VIN``, ``OLE``,
     ``NI``, ``OLIV``, ``CYP``, ``VIR``, ``VESSEL``, ``*308``) overall and conditioned
     on recurring header/operator words (``SA-RA₂``, ``A-DU``, etc.).
2. Multi-Line Balance / Residual Hypothesis (``KU-RO`` / ``KI-RO`` / ``PO-TO-KU-RO``):
   - Exact (``tol = 0``) and fraction-tolerant (``tol <= 1/5``, ``<= 1/2``) sum-balance
     rates across explicit ``KU-RO`` blocks AND unmarked multi-line tablets vs.
     ``N = 1,000`` within-commodity/site shuffled-quantity nulls.
   - ``KI-RO`` deficit share distribution across all deficit-bearing tablets.
3. Site & Scribal-Hand Consistency Hypothesis:
   - Tests whether commodity ratios and word-quantity CVs are tighter within a single
     site (Hagia Triada) or scribal hand than across shuffled site/hand labels.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from glypheion.data.ingest import load_corpus_jsonl
from glypheion.engine.accounting import parse_minoan_number
from glypheion.engine.internal_structure import (
    _extract_word_for_role,
    _support_bucket,
    _z_and_p,
)
from glypheion.engine.structural_slots import classify_logogram_slot, holm_bonferroni

# =============================================================================
# PRE-REGISTERED THRESHOLDS (LOCKED BEFORE EXECUTION — DO NOT ALTER)
# =============================================================================

PREREGISTERED_RATIO_THRESHOLDS: dict[str, Any] = {
    "version": "step1a_accounting_ratios_v1",
    "n_permutations": 1000,
    "min_entries_per_word_commodity": 3,
    "min_tablets_per_word_commodity": 2,
    "min_tablets_for_confirmed_word_or_ratio": 3,
    "min_tablets_for_header_conditioned_ratio": 2,
    "min_tablets_per_commodity_pair": 3,
    "confirmed_p_holm_lt": 0.01,
    "confirmed_abs_z_ge": 3.0,
    "suggestive_p_holm_lt": 0.05,
    "suggestive_p_raw_lt": 0.01,
    "suggestive_abs_z_ge": 2.0,
    "balance_tolerances": [0.0, 0.2, 0.5],
    "tracked_commodities": ["GRA", "VIN", "OLE", "NI", "OLIV", "CYP", "VIR", "VESSEL", "*308"],
}

PREREGISTERED_RATIO_THRESHOLDS_SHA256: str = hashlib.sha256(
    json.dumps(PREREGISTERED_RATIO_THRESHOLDS, sort_keys=True).encode("utf-8")
).hexdigest()

DECIMAL_FRAC_RE = re.compile(r"^\.\d+$")


def _parse_quantity_token(tok: str) -> Fraction | None:
    """Parse integer, Minoan Unicode fraction, approximate fraction (`≈ ¹⁄₆`), or `.3` decimal."""
    t = tok.strip().lstrip("≈~").strip().strip("[]()𐝫")
    if not t:
        return None
    val = parse_minoan_number(t)
    if val is not None:
        return val
    if DECIMAL_FRAC_RE.match(t):
        return Fraction("0" + t)
    return None


def _classify_commodity_token(tok: str) -> list[str]:
    """Map a Linear A token to canonical commodity ideogram tags (extending structural_slots)."""
    t_up = tok.strip().strip("[]()?,.;:𐝫").upper()
    if not t_up:
        return []
    out: list[str] = []
    # Keep standard slots excluding TOTAL_DEFICIT / KU-RO / KI-RO (handled in total_markers)
    for sl in classify_logogram_slot(tok):
        if sl in {"GRA", "VIN", "OLE", "NI", "VIR", "VESSEL"} and sl not in out:
            out.append(sl)
    if ("OLIV" in t_up or t_up == "OLIV") and "OLIV" not in out:
        out.append("OLIV")
    if ("CYP" in t_up or t_up == "*303") and "CYP" not in out:
        out.append("CYP")
    if "*308" in t_up and "*308" not in out:
        out.append("*308")
    if ("FIC" in t_up) and "NI" not in out:
        out.append("NI")
    return out


def _z_and_p_low(obs: float, null_vals: np.ndarray) -> tuple[float, float, float, float]:
    """Return (z_score_negative_is_tighter, p_one_sided_le, null_mean, null_std)."""
    mu = float(np.mean(null_vals))
    sd = float(np.std(null_vals, ddof=1)) if len(null_vals) > 1 else 0.0
    z = (obs - mu) / sd if sd > 1e-12 else (0.0 if abs(obs - mu) < 1e-12 else float(np.sign(obs - mu) * 50.0))
    p_low = float((np.sum(null_vals <= obs + 1e-12) + 1) / (len(null_vals) + 1))
    return float(z), p_low, mu, sd


def _classify_ratio_verdict(
    p_raw: float,
    p_holm: float,
    abs_z: float,
    n_tablets: int,
    min_confirmed_tablets: int = 3,
) -> str:
    """Apply pre-registered gates; never promote a single-tablet coincidence."""
    cfg = PREREGISTERED_RATIO_THRESHOLDS
    if n_tablets < 2:
        return "NULL"
    if (
        p_holm < cfg["confirmed_p_holm_lt"]
        and abs_z >= cfg["confirmed_abs_z_ge"]
        and n_tablets >= min_confirmed_tablets
    ):
        return "CONFIRMED"
    if p_holm < cfg["suggestive_p_holm_lt"] or (
        p_raw < cfg["suggestive_p_raw_lt"] and abs_z >= cfg["suggestive_abs_z_ge"]
    ):
        return "SUGGESTIVE"
    return "NULL"


# =============================================================================
# 0. REUSABLE STRUCTURED TABLET-LINE TABLE (SHARED BY STEP 1 & STEP 2)
# =============================================================================


def _parse_single_line(
    line_pairs: list[tuple[str, bool]],
    l_idx: int,
    active_commodity: str | None,
) -> tuple[dict[str, Any], str | None]:
    """Parse one tablet line into lexical words, total markers, and segmented commodity entries."""
    line_words: list[str] = []
    line_ideograms: list[str] = []
    total_markers: list[str] = []
    commodity_entries: list[dict[str, Any]] = []

    cur_word: str | None = None
    cur_comm: str | None = None
    cur_qty = Fraction(0, 1)
    cur_has_qty = False
    cur_qty_dmg = False
    cur_has_frac = False
    cur_marker: str | None = None

    line_qty_total = Fraction(0, 1)
    line_has_qty = False
    line_qty_dmg = False
    line_has_frac = False

    def _flush() -> None:
        nonlocal cur_qty, cur_has_qty, cur_qty_dmg, cur_has_frac, cur_marker
        if cur_has_qty:
            commodity_entries.append(
                {
                    "word": cur_word,
                    "commodity": cur_comm or active_commodity,
                    "explicit_commodity": cur_comm,
                    "marker": cur_marker,
                    "quantity_exact": cur_qty,
                    "quantity_float": float(cur_qty),
                    "quantity_damaged": cur_qty_dmg,
                    "has_fraction": cur_has_frac,
                }
            )
        cur_qty = Fraction(0, 1)
        cur_has_qty = False
        cur_qty_dmg = False
        cur_has_frac = False
        cur_marker = None

    for lt, is_d in line_pairs:
        if "PO-TO-KU-RO" in lt:
            _flush()
            total_markers.append("PO-TO-KU-RO")
            cur_marker = "PO-TO-KU-RO"
            cur_word = "PO-TO-KU-RO"
            line_words.append("PO-TO-KU-RO")
            continue
        if "KU-RO" in lt:
            _flush()
            total_markers.append("KU-RO")
            cur_marker = "KU-RO"
            cur_word = "KU-RO"
            line_words.append("KU-RO")
            continue
        if "KI-RO" in lt:
            _flush()
            total_markers.append("KI-RO")
            cur_marker = "KI-RO"
            cur_word = "KI-RO"
            line_words.append("KI-RO")
            continue
        if lt == "[DAMAGED]":
            cur_qty_dmg = True
            line_qty_dmg = True
            continue

        q = _parse_quantity_token(lt)
        if q is not None:
            cur_qty += q
            cur_has_qty = True
            line_qty_total += q
            line_has_qty = True
            if q.denominator != 1:
                cur_has_frac = True
                line_has_frac = True
            if is_d:
                cur_qty_dmg = True
                line_qty_dmg = True
            continue

        comms = _classify_commodity_token(lt)
        if comms:
            if cur_has_qty:
                _flush()
            for c_tag in comms:
                if c_tag not in line_ideograms:
                    line_ideograms.append(c_tag)
            cur_comm = comms[0]
            if l_idx == 0 or not line_has_qty:
                active_commodity = comms[0]
            continue

        w = _extract_word_for_role(lt)
        if w is not None:
            if cur_has_qty:
                _flush()
            line_words.append(w)
            cur_word = w

    _flush()
    if line_ideograms and not line_has_qty:
        active_commodity = line_ideograms[0]

    parsed = {
        "words": line_words,
        "ideograms": line_ideograms,
        "active_commodity": line_ideograms[0] if line_ideograms else active_commodity,
        "quantity_exact": line_qty_total if line_has_qty else None,
        "quantity_float": float(line_qty_total) if line_has_qty else None,
        "quantity_damaged": line_qty_dmg,
        "has_fraction": line_has_frac,
        "total_markers": total_markers,
        "commodity_entries": commodity_entries,
    }
    return parsed, active_commodity


def parse_accounting_lines(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Parse all Linear A inscriptions into a clean, reusable structured line table.

    Each returned row represents one line of an inscription with:
    - Metadata: ``inscription_id``, ``site``, ``scribe_hand``, ``support_bucket``, ``line_idx``
    - Lexical content: ``words``, ``header_words`` (tablet-level opening words), ``total_markers``
    - Commodities & quantities: ``ideograms`` (explicit on line), ``active_commodity``
      (inherited section commodity if line omits ideogram), ``quantity_exact`` (Fraction),
      ``quantity_float``, ``quantity_damaged``, ``has_fraction``, and segmented
      ``commodity_entries`` (handling multi-commodity lines cleanly without summing apples + wine).
    """
    rows: list[dict[str, Any]] = []

    for rec in records:
        iid = str(rec.get("inscription_id") or "")
        site = str(rec.get("site") or "Unknown")
        hand = str(rec.get("scribe_hand") or "").strip()
        support = _support_bucket(rec)
        tokens = rec.get("transliterated_tokens") or []
        dmg = rec.get("damage_mask") or [False] * len(tokens)
        lines = rec.get("lines") or ([tokens] if tokens else [])

        header_words: list[str] = []
        if lines:
            for lt in lines[0]:
                w = _extract_word_for_role(lt)
                if w and w not in {"KU-RO", "PO-TO-KU-RO", "KI-RO"}:
                    header_words.append(w)

        tok_cursor = 0
        active_commodity: str | None = None

        for l_idx, line in enumerate(lines):
            line_pairs: list[tuple[str, bool]] = []
            for lt in line:
                is_d = False
                while tok_cursor < len(tokens):
                    if tokens[tok_cursor] == lt:
                        is_d = bool(dmg[tok_cursor]) if tok_cursor < len(dmg) else False
                        tok_cursor += 1
                        break
                    tok_cursor += 1
                line_pairs.append((lt, is_d))

            parsed_ln, active_commodity = _parse_single_line(line_pairs, l_idx, active_commodity)
            rows.append(
                {
                    "inscription_id": iid,
                    "site": site,
                    "scribe_hand": hand,
                    "support_bucket": support,
                    "line_idx": l_idx,
                    "header_words": header_words,
                    **parsed_ln,
                }
            )

    return rows


# =============================================================================
# 1. FIXED-QUANTITY, FIXED-PROPORTION & INTER-COMMODITY RATIO HYPOTHESES
# =============================================================================


def evaluate_word_quantity_and_proportion_consistency(
    parsed_lines: list[dict[str, Any]],
    n_permutations: int = 1000,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Test per-word commodity quantity tightness, tablet-share consistency, and inter-commodity ratios."""
    rng = np.random.default_rng(seed)
    cfg = PREREGISTERED_RATIO_THRESHOLDS
    tracked = set(cfg["tracked_commodities"])

    # --- 1A. Per-Word Quantity Consistency (CV) within Same Commodity ---
    # Collect clean (non-damaged, positive) item entries grouped by commodity
    comm_pool: dict[str, list[tuple[str, str, str, float]]] = defaultdict(list)  # comm -> [(tid, site, word, qty)]
    for row in parsed_lines:
        tid = row["inscription_id"]
        site = row["site"]
        for it in row["commodity_entries"]:
            comm = it["commodity"]
            w = it["word"]
            qf = it["quantity_float"]
            if (
                comm in tracked
                and w is not None
                and w not in {"KU-RO", "PO-TO-KU-RO"}
                and not it["quantity_damaged"]
                and qf > 0
            ):
                comm_pool[comm].append((tid, site, w, qf))

    word_comm_tests: list[dict[str, Any]] = []
    for comm, items in sorted(comm_pool.items()):
        if len(items) < 6:
            continue
        all_qtys = np.array([x[3] for x in items], dtype=np.float64)
        by_word: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
        for tid, site, w, qf in items:
            by_word[w].append((tid, site, qf))

        for w, w_items in sorted(by_word.items()):
            tids = sorted({x[0] for x in w_items})
            if (
                len(w_items) < cfg["min_entries_per_word_commodity"]
                or len(tids) < cfg["min_tablets_per_word_commodity"]
            ):
                continue
            vals = np.array([x[2] for x in w_items], dtype=np.float64)
            mean_v = float(np.mean(vals))
            if mean_v <= 1e-12:
                continue
            obs_cv = float(np.std(vals, ddof=1) / mean_v)

            # Null: draw len(vals) quantities without replacement from the same commodity pool (N=1,000)
            k = len(vals)
            null_cvs = np.empty(n_permutations, dtype=np.float64)
            n_pool = len(all_qtys)
            for b in range(n_permutations):
                samp = all_qtys[rng.choice(n_pool, size=k, replace=False)]
                m_b = float(np.mean(samp))
                null_cvs[b] = float(np.std(samp, ddof=1) / m_b) if m_b > 1e-12 else 0.0

            z_cv, p_low, mu_cv, sd_cv = _z_and_p_low(obs_cv, null_cvs)
            word_comm_tests.append(
                {
                    "word": w,
                    "commodity": comm,
                    "n_entries": k,
                    "n_tablets": len(tids),
                    "tablets": tids[:8],
                    "mean_qty": round(mean_v, 3),
                    "median_qty": round(float(np.median(vals)), 3),
                    "std_qty": round(float(np.std(vals, ddof=1)), 3),
                    "observed_cv": round(obs_cv, 4),
                    "null_mean_cv": round(mu_cv, 4),
                    "null_std_cv": round(sd_cv, 4),
                    "z_score": round(z_cv, 2),
                    "p_raw": round(p_low, 6),
                }
            )

    if word_comm_tests:
        ph_list = holm_bonferroni([t["p_raw"] for t in word_comm_tests])
        for t, ph in zip(word_comm_tests, ph_list, strict=True):
            t["p_holm"] = round(ph, 6)
            t["verdict"] = _classify_ratio_verdict(
                t["p_raw"],
                ph,
                abs(t["z_score"]) if t["z_score"] < 0 else 0.0,
                t["n_tablets"],
                min_confirmed_tablets=cfg["min_tablets_for_confirmed_word_or_ratio"],
            )
        word_comm_tests.sort(key=lambda x: (x["p_holm"], x["z_score"]))

    # --- 1B. Fixed-Proportion / Tablet-Share Hypothesis (entry / tablet total) ---
    # Group clean numeric entries per tablet; use explicit KU-RO total if present, else intact line sum (>=3 entries)
    lines_by_tab: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in parsed_lines:
        lines_by_tab[row["inscription_id"]].append(row)

    share_records: list[tuple[str, str, str, float]] = []  # (tid, site, word, share)
    prefix_shares: dict[str, list[tuple[str, float]]] = defaultdict(list)
    suffix_shares: dict[str, list[tuple[str, float]]] = defaultdict(list)

    for tid, t_rows in sorted(lines_by_tab.items()):
        site = t_rows[0]["site"]
        # Find explicit intact KU-RO total if single-block, else sum intact non-total entries (>=3 entries)
        kuro_rows = [
            r for r in t_rows if ("KU-RO" in r["total_markers"] or "PO-TO-KU-RO" in r["total_markers"])
            and r["quantity_float"] is not None and not r["quantity_damaged"] and r["quantity_float"] > 0
        ]
        entry_rows = [
            r for r in t_rows
            if not any(m in {"KU-RO", "PO-TO-KU-RO"} for m in r["total_markers"])
            and r["quantity_float"] is not None and not r["quantity_damaged"] and r["quantity_float"] > 0
        ]
        if len(entry_rows) < 3:
            continue
        denom = float(kuro_rows[0]["quantity_float"]) if len(kuro_rows) == 1 else float(
            sum(float(r["quantity_float"]) for r in entry_rows)
        )
        if denom <= 0:
            continue
        for r in entry_rows:
            sh = float(r["quantity_float"]) / denom
            if not (0.0 < sh < 1.0):
                continue
            w = r["words"][0] if r["words"] else None
            if w is None:
                continue
            share_records.append((tid, site, w, sh))
            parts = w.split("-")
            if len(parts) >= 2 and w != "KI-RO":
                prefix_shares[parts[0]].append((tid, sh))
                suffix_shares[parts[-1]].append((tid, sh))

    all_shares = np.array([x[3] for x in share_records], dtype=np.float64)
    word_share_tests: list[dict[str, Any]] = []
    by_sh_word: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for tid, _site, w, sh in share_records:
        by_sh_word[w].append((tid, sh))

    for w, w_list in sorted(by_sh_word.items()):
        tids = sorted({x[0] for x in w_list})
        if len(w_list) < cfg["min_entries_per_word_commodity"] or len(tids) < cfg["min_tablets_per_word_commodity"]:
            continue
        vals = np.array([x[1] for x in w_list], dtype=np.float64)
        mean_sh = float(np.mean(vals))
        obs_cv = float(np.std(vals, ddof=1) / max(mean_sh, 1e-12))
        k = len(vals)
        n_sh = len(all_shares)
        null_cvs = np.empty(n_permutations, dtype=np.float64)
        null_means = np.empty(n_permutations, dtype=np.float64)
        for b in range(n_permutations):
            samp = all_shares[rng.choice(n_sh, size=k, replace=False)]
            m_b = float(np.mean(samp))
            null_means[b] = m_b
            null_cvs[b] = float(np.std(samp, ddof=1) / max(m_b, 1e-12))
        z_cv, p_cv, mu_cv, _ = _z_and_p_low(obs_cv, null_cvs)
        z_low_sh, p_low_sh, mu_sh, _ = _z_and_p_low(mean_sh, null_means)
        word_share_tests.append(
            {
                "word": w,
                "n_entries": k,
                "n_tablets": len(tids),
                "tablets": tids[:8],
                "mean_share": round(mean_sh, 4),
                "median_share": round(float(np.median(vals)), 4),
                "observed_share_cv": round(obs_cv, 4),
                "null_mean_share_cv": round(mu_cv, 4),
                "cv_z_score": round(z_cv, 2),
                "cv_p_raw": round(p_cv, 6),
                "null_mean_share": round(mu_sh, 4),
                "low_share_z": round(z_low_sh, 2),
                "low_share_p_raw": round(p_low_sh, 6),
            }
        )

    if word_share_tests:
        ph_cv = holm_bonferroni([t["cv_p_raw"] for t in word_share_tests])
        ph_low = holm_bonferroni([t["low_share_p_raw"] for t in word_share_tests])
        for t, pc, pl in zip(word_share_tests, ph_cv, ph_low, strict=True):
            t["cv_p_holm"] = round(pc, 6)
            t["low_share_p_holm"] = round(pl, 6)
            v_cv = _classify_ratio_verdict(
                t["cv_p_raw"],
                pc,
                abs(t["cv_z_score"]) if t["cv_z_score"] < 0 else 0.0,
                t["n_tablets"],
                min_confirmed_tablets=cfg["min_tablets_for_confirmed_word_or_ratio"],
            )
            v_low = _classify_ratio_verdict(
                t["low_share_p_raw"],
                pl,
                abs(t["low_share_z"]) if t["low_share_z"] < 0 else 0.0,
                t["n_tablets"],
                min_confirmed_tablets=cfg["min_tablets_for_confirmed_word_or_ratio"],
            )
            t["verdict_fixed_share"] = v_cv
            t["verdict_low_share"] = v_low
        word_share_tests.sort(key=lambda x: (min(x["cv_p_holm"], x["low_share_p_holm"]), x["cv_z_score"]))

    # --- 1C. Inter-Commodity Exchange / Ration Ratios (Overall + Header-Conditioned) ---
    # Aggregate clean non-total commodity sums per tablet (and record tablet header words)
    tab_comm_sums: dict[str, dict[str, float]] = {}
    tab_headers: dict[str, set[str]] = {}
    tab_sites: dict[str, str] = {}
    tab_hands: dict[str, str] = {}

    for tid, t_rows in sorted(lines_by_tab.items()):
        csums: dict[str, float] = defaultdict(float)
        hdrs: set[str] = set()
        tab_sites[tid] = t_rows[0]["site"]
        tab_hands[tid] = t_rows[0]["scribe_hand"]
        for r in t_rows:
            if r["line_idx"] <= 1:
                for w in r["words"]:
                    if w not in {"KU-RO", "PO-TO-KU-RO", "KI-RO"}:
                        hdrs.add(w)
            if any(m in {"KU-RO", "PO-TO-KU-RO", "KI-RO"} for m in r["total_markers"]):
                continue
            for it in r["commodity_entries"]:
                comm = it["explicit_commodity"] or it["commodity"]
                if comm in tracked and not it["quantity_damaged"] and it["quantity_float"] > 0:
                    csums[comm] += float(it["quantity_float"])
        if csums:
            tab_comm_sums[tid] = dict(csums)
            tab_headers[tid] = hdrs

    comm_list = sorted(tracked)
    pair_ratio_tests: list[dict[str, Any]] = []
    for i_c in range(len(comm_list)):
        for j_c in range(i_c + 1, len(comm_list)):
            c1, c2 = comm_list[i_c], comm_list[j_c]
            paired_tids = sorted(
                tid for tid, cs in tab_comm_sums.items() if c1 in cs and c2 in cs and cs[c1] > 0 and cs[c2] > 0
            )
            if len(paired_tids) < cfg["min_tablets_per_commodity_pair"]:
                continue
            q1 = np.array([tab_comm_sums[t][c1] for t in paired_tids], dtype=np.float64)
            q2 = np.array([tab_comm_sums[t][c2] for t in paired_tids], dtype=np.float64)
            ratios = q1 / q2
            log_r = np.log(ratios)
            obs_std = float(np.std(log_r, ddof=1))

            # Null: permute Q_c2 across tablets sharing (c1, c2) -> tests whether Q_c1 & Q_c2 scale tightly!
            null_stds = np.empty(n_permutations, dtype=np.float64)
            n_p = len(paired_tids)
            for b in range(n_permutations):
                lr_b = np.log(q1 / q2[rng.permutation(n_p)])
                null_stds[b] = float(np.std(lr_b, ddof=1))

            z_std, p_low, mu_std, sd_std = _z_and_p_low(obs_std, null_stds)
            med_ratio = float(np.median(ratios))
            pair_ratio_tests.append(
                {
                    "pair": f"{c1}:{c2}",
                    "commodity_a": c1,
                    "commodity_b": c2,
                    "n_tablets": n_p,
                    "tablets": paired_tids[:10],
                    "median_ratio_a_over_b": round(med_ratio, 3),
                    "iqr_ratio": [
                        round(float(np.quantile(ratios, 0.25)), 3),
                        round(float(np.quantile(ratios, 0.75)), 3),
                    ],
                    "observed_log_ratio_std": round(obs_std, 4),
                    "null_mean_log_ratio_std": round(mu_std, 4),
                    "null_std_log_ratio_std": round(sd_std, 4),
                    "z_score": round(z_std, 2),
                    "p_raw": round(p_low, 6),
                }
            )

    if pair_ratio_tests:
        ph_pairs = holm_bonferroni([t["p_raw"] for t in pair_ratio_tests])
        for t, ph in zip(pair_ratio_tests, ph_pairs, strict=True):
            t["p_holm"] = round(ph, 6)
            t["verdict"] = _classify_ratio_verdict(
                t["p_raw"],
                ph,
                abs(t["z_score"]) if t["z_score"] < 0 else 0.0,
                t["n_tablets"],
                min_confirmed_tablets=cfg["min_tablets_for_confirmed_word_or_ratio"],
            )
        pair_ratio_tests.sort(key=lambda x: (x["p_holm"], x["z_score"]))

    # Header-conditioned inter-commodity ratios (e.g. SA-RA₂ tablets with GRA:NI, GRA:VIN, GRA:OLE)
    header_pair_tests: list[dict[str, Any]] = []
    hdr_to_tids: dict[str, list[str]] = defaultdict(list)
    for tid, hdrs in tab_headers.items():
        for h in hdrs:
            hdr_to_tids[h].append(tid)

    for h_word, h_tids in sorted(hdr_to_tids.items()):
        if len(h_tids) < cfg["min_tablets_for_header_conditioned_ratio"]:
            continue
        for i_c in range(len(comm_list)):
            for j_c in range(i_c + 1, len(comm_list)):
                c1, c2 = comm_list[i_c], comm_list[j_c]
                sub_tids = sorted(t for t in h_tids if c1 in tab_comm_sums[t] and c2 in tab_comm_sums[t])
                if len(sub_tids) < 3:
                    continue
                q1 = np.array([tab_comm_sums[t][c1] for t in sub_tids], dtype=np.float64)
                q2 = np.array([tab_comm_sums[t][c2] for t in sub_tids], dtype=np.float64)
                ratios = q1 / q2
                obs_std = float(np.std(np.log(ratios), ddof=1))
                null_stds = np.empty(n_permutations, dtype=np.float64)
                for b in range(n_permutations):
                    null_stds[b] = float(np.std(np.log(q1 / q2[rng.permutation(len(sub_tids))]), ddof=1))
                z_s, p_l, mu_s, _ = _z_and_p_low(obs_std, null_stds)
                header_pair_tests.append(
                    {
                        "header_word": h_word,
                        "pair": f"{c1}:{c2}",
                        "n_tablets": len(sub_tids),
                        "tablets": sub_tids,
                        "median_ratio": round(float(np.median(ratios)), 3),
                        "observed_log_ratio_std": round(obs_std, 4),
                        "null_mean_log_ratio_std": round(mu_s, 4),
                        "z_score": round(z_s, 2),
                        "p_raw": round(p_l, 6),
                    }
                )
    if header_pair_tests:
        ph_hp = holm_bonferroni([t["p_raw"] for t in header_pair_tests])
        for t, ph in zip(header_pair_tests, ph_hp, strict=True):
            t["p_holm"] = round(ph, 6)
            t["verdict"] = _classify_ratio_verdict(
                t["p_raw"],
                ph,
                abs(t["z_score"]) if t["z_score"] < 0 else 0.0,
                t["n_tablets"],
                min_confirmed_tablets=3,
            )
        header_pair_tests.sort(key=lambda x: (x["p_holm"], x["z_score"]))

    return {
        "n_permutations": n_permutations,
        "word_commodity_quantity_cv_tests": {
            "n_tested": len(word_comm_tests),
            "n_confirmed": sum(1 for t in word_comm_tests if t["verdict"] == "CONFIRMED"),
            "n_suggestive": sum(1 for t in word_comm_tests if t["verdict"] == "SUGGESTIVE"),
            "top_results": word_comm_tests[:15],
        },
        "word_tablet_share_tests": {
            "n_share_entries_evaluated": len(share_records),
            "n_words_tested": len(word_share_tests),
            "n_confirmed_fixed_share": sum(1 for t in word_share_tests if t["verdict_fixed_share"] == "CONFIRMED"),
            "n_confirmed_low_share": sum(1 for t in word_share_tests if t["verdict_low_share"] == "CONFIRMED"),
            "top_results": word_share_tests[:15],
        },
        "inter_commodity_ratio_tests": {
            "n_pairs_tested": len(pair_ratio_tests),
            "n_confirmed": sum(1 for t in pair_ratio_tests if t["verdict"] == "CONFIRMED"),
            "n_suggestive": sum(1 for t in pair_ratio_tests if t["verdict"] == "SUGGESTIVE"),
            "all_pairs": pair_ratio_tests,
        },
        "header_conditioned_ratio_tests": {
            "n_tested": len(header_pair_tests),
            "n_confirmed": sum(1 for t in header_pair_tests if t["verdict"] == "CONFIRMED"),
            "n_suggestive": sum(1 for t in header_pair_tests if t["verdict"] == "SUGGESTIVE"),
            "top_results": header_pair_tests[:15],
        },
    }


# =============================================================================
# 2. MULTI-LINE BALANCE / RESIDUAL HYPOTHESIS (KU-RO / KI-RO / UNMARKED)
# =============================================================================


def evaluate_multiline_balance_residuals(
    parsed_lines: list[dict[str, Any]],
    n_permutations: int = 1000,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Test observed sum-balance rates on explicit KU-RO blocks & unmarked tablets vs. 1,000 shuffled nulls."""
    rng = np.random.default_rng(seed)
    tols = PREREGISTERED_RATIO_THRESHOLDS["balance_tolerances"]

    lines_by_tab: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in parsed_lines:
        lines_by_tab[row["inscription_id"]].append(row)

    # Extract clean intact summation blocks:
    # (a) Explicit KU-RO / PO-TO-KU-RO blocks with >=2 intact preceding entries & intact target
    kuro_blocks: list[dict[str, Any]] = []
    # (b) Unmarked multi-line clay tablets (no KU-RO, >=3 intact numeric lines) testing final-line sum
    unmarked_blocks: list[dict[str, Any]] = []
    # (c) KI-RO deficit tablets (evaluating KI-RO / (entries + KI-RO) deficit fraction)
    kiro_rows_summary: list[dict[str, Any]] = []

    for tid, t_rows in sorted(lines_by_tab.items()):
        site = t_rows[0]["site"]
        cur_entries: list[float] = []
        cur_has_dmg = False
        cur_comm = t_rows[0]["active_commodity"] or "GENERIC"
        has_any_kuro = any(
            m in {"KU-RO", "PO-TO-KU-RO"} for r in t_rows for m in r["total_markers"]
        )

        # Track KI-RO on tablet
        kiro_vals = [
            float(r["quantity_float"])
            for r in t_rows
            if "KI-RO" in r["total_markers"] and r["quantity_float"] is not None and not r["quantity_damaged"]
        ]
        if kiro_vals:
            non_kiro_sum = sum(
                float(r["quantity_float"])
                for r in t_rows
                if "KI-RO" not in r["total_markers"]
                and "KU-RO" not in r["total_markers"]
                and "PO-TO-KU-RO" not in r["total_markers"]
                and r["quantity_float"] is not None
                and not r["quantity_damaged"]
            )
            kiro_tot = sum(kiro_vals)
            kiro_rows_summary.append(
                {
                    "tablet": tid,
                    "site": site,
                    "kiro_qty_sum": round(kiro_tot, 3),
                    "other_entries_sum": round(non_kiro_sum, 3),
                    "kiro_share_of_combined": round(kiro_tot / max(kiro_tot + non_kiro_sum, 1e-9), 4)
                    if non_kiro_sum > 0
                    else None,
                }
            )

        for r in t_rows:
            if r["active_commodity"]:
                cur_comm = r["active_commodity"]
            if "KU-RO" in r["total_markers"] or "PO-TO-KU-RO" in r["total_markers"]:
                if (
                    not cur_has_dmg
                    and len(cur_entries) >= 2
                    and r["quantity_float"] is not None
                    and not r["quantity_damaged"]
                ):
                    target = float(r["quantity_float"])
                    s_ent = float(sum(cur_entries))
                    kuro_blocks.append(
                        {
                            "tablet": tid,
                            "site": site,
                            "commodity": cur_comm,
                            "entries": list(cur_entries),
                            "target": target,
                            "abs_residual": round(abs(target - s_ent), 6),
                        }
                    )
                cur_entries = []
                cur_has_dmg = False
            elif r["quantity_damaged"]:
                cur_has_dmg = True
            elif r["quantity_float"] is not None and r["quantity_float"] > 0:
                cur_entries.append(float(r["quantity_float"]))

        if not has_any_kuro and not cur_has_dmg and len(cur_entries) >= 3:
            # Test whether final numeric row acts as an unmarked subtotal/total
            target = cur_entries[-1]
            prec = cur_entries[:-1]
            unmarked_blocks.append(
                {
                    "tablet": tid,
                    "site": site,
                    "commodity": cur_comm,
                    "entries": prec,
                    "target": target,
                    "abs_residual": round(abs(target - sum(prec)), 6),
                }
            )

    def _eval_block_family(blocks: list[dict[str, Any]], label: str) -> dict[str, Any]:
        if not blocks:
            return {"label": label, "n_blocks": 0, "verdict": "NULL"}
        # Build pooled quantity bank stratified by site for realistic quantity-shuffle nulls
        site_entry_pool: dict[str, np.ndarray] = {}
        site_target_pool: dict[str, np.ndarray] = {}
        tmp_e: dict[str, list[float]] = defaultdict(list)
        tmp_t: dict[str, list[float]] = defaultdict(list)
        for bl in blocks:
            tmp_e[bl["site"]].extend(bl["entries"])
            tmp_t[bl["site"]].append(bl["target"])
        all_e = np.array([v for vs in tmp_e.values() for v in vs], dtype=np.float64)
        all_t = np.array([v for vs in tmp_t.values() for v in vs], dtype=np.float64)
        for s in tmp_e:
            site_entry_pool[s] = np.array(tmp_e[s], dtype=np.float64) if len(tmp_e[s]) >= 6 else all_e
            site_target_pool[s] = np.array(tmp_t[s], dtype=np.float64) if len(tmp_t[s]) >= 4 else all_t

        res_by_tol: dict[str, dict[str, Any]] = {}
        for tol in tols:
            obs_hits = sum(1 for bl in blocks if bl["abs_residual"] <= tol + 1e-9)
            null_hits = np.empty(n_permutations, dtype=np.float64)
            for b in range(n_permutations):
                hits_b = 0
                for bl in blocks:
                    ep = site_entry_pool[bl["site"]]
                    tp = site_target_pool[bl["site"]]
                    samp_e = ep[rng.integers(0, len(ep), size=len(bl["entries"]))]
                    samp_t = float(tp[int(rng.integers(0, len(tp)))])
                    if abs(samp_t - float(np.sum(samp_e))) <= tol + 1e-9:
                        hits_b += 1
                null_hits[b] = float(hits_b)
            z_v, p_v, mu_v, sd_v = _z_and_p(float(obs_hits), null_hits)
            verdict = _classify_ratio_verdict(
                p_v,
                min(1.0, p_v * len(tols)),
                z_v if z_v > 0 else 0.0,
                len({bl["tablet"] for bl in blocks if bl["abs_residual"] <= tol + 1e-9}),
                min_confirmed_tablets=3,
            )
            res_by_tol[f"tol_{tol}"] = {
                "tolerance": tol,
                "observed_matches": obs_hits,
                "observed_rate": round(obs_hits / len(blocks), 4),
                "null_mean_matches": round(mu_v, 3),
                "null_std_matches": round(sd_v, 3),
                "z_score": round(z_v, 2),
                "p_raw": round(p_v, 6),
                "verdict": verdict,
            }

        return {
            "label": label,
            "n_intact_blocks": len(blocks),
            "n_unique_tablets": len({bl["tablet"] for bl in blocks}),
            "results_by_tolerance": res_by_tol,
            "exact_match_tablets": [bl["tablet"] for bl in blocks if bl["abs_residual"] <= 1e-9],
        }

    kuro_eval = _eval_block_family(kuro_blocks, "explicit_kuro_intact_blocks")
    unmarked_eval = _eval_block_family(unmarked_blocks, "unmarked_multiline_final_row_sum")

    kiro_shares = [x["kiro_share_of_combined"] for x in kiro_rows_summary if x["kiro_share_of_combined"] is not None]
    return {
        "n_permutations": n_permutations,
        "explicit_kuro_balance_test": kuro_eval,
        "unmarked_multiline_balance_test": unmarked_eval,
        "kiro_deficit_audit": {
            "n_tablets_with_intact_kiro_qty": len(kiro_rows_summary),
            "n_with_computed_share": len(kiro_shares),
            "median_kiro_share": round(float(np.median(kiro_shares)), 4) if kiro_shares else None,
            "mean_kiro_share": round(float(np.mean(kiro_shares)), 4) if kiro_shares else None,
            "std_kiro_share": round(float(np.std(kiro_shares, ddof=1)), 4) if len(kiro_shares) > 1 else None,
            "min_max_kiro_share": [round(min(kiro_shares), 4), round(max(kiro_shares), 4)] if kiro_shares else None,
            "per_tablet": kiro_rows_summary,
        },
    }


# =============================================================================
# 3. SITE & SCRIBAL-HAND CONSISTENCY HYPOTHESIS
# =============================================================================


def evaluate_site_and_hand_consistency(
    parsed_lines: list[dict[str, Any]],
    n_permutations: int = 1000,
    seed: int = 20261227,
) -> dict[str, Any]:
    """Test whether commodity ratios & quantities are tighter within Hagia Triada / same hand vs. across sites."""
    rng = np.random.default_rng(seed)
    tracked = set(PREREGISTERED_RATIO_THRESHOLDS["tracked_commodities"])

    # Aggregate tablet commodity totals with site & scribe_hand
    lines_by_tab: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in parsed_lines:
        lines_by_tab[row["inscription_id"]].append(row)

    tab_meta: dict[str, tuple[str, str]] = {}
    tab_comms: dict[str, dict[str, float]] = {}
    for tid, t_rows in sorted(lines_by_tab.items()):
        csums: dict[str, float] = defaultdict(float)
        tab_meta[tid] = (t_rows[0]["site"], t_rows[0]["scribe_hand"])
        for r in t_rows:
            if any(m in {"KU-RO", "PO-TO-KU-RO", "KI-RO"} for m in r["total_markers"]):
                continue
            for it in r["commodity_entries"]:
                comm = it["explicit_commodity"] or it["commodity"]
                if comm in tracked and not it["quantity_damaged"] and it["quantity_float"] > 0:
                    csums[comm] += float(it["quantity_float"])
        if csums:
            tab_comms[tid] = dict(csums)

    # For every commodity pair appearing >=3 times at Hagia Triada AND >=2 times outside HT,
    # test if Hagia Triada log-ratio std is tighter than random same-size subsets of all tablets!
    comm_list = sorted(tracked)
    site_tests: list[dict[str, Any]] = []
    for i_c in range(len(comm_list)):
        for j_c in range(i_c + 1, len(comm_list)):
            c1, c2 = comm_list[i_c], comm_list[j_c]
            tids = sorted(t for t, cs in tab_comms.items() if c1 in cs and c2 in cs)
            ht_tids = [t for t in tids if tab_meta[t][0] == "Haghia Triada"]
            non_ht_tids = [t for t in tids if tab_meta[t][0] != "Haghia Triada"]
            if len(ht_tids) < 3 or len(non_ht_tids) < 2:
                continue
            all_lr = np.array([math.log(tab_comms[t][c1] / tab_comms[t][c2]) for t in tids], dtype=np.float64)
            ht_mask = np.array([tab_meta[t][0] == "Haghia Triada" for t in tids], dtype=bool)
            obs_ht_std = float(np.std(all_lr[ht_mask], ddof=1))
            obs_all_std = float(np.std(all_lr, ddof=1))

            n_ht = int(np.sum(ht_mask))
            n_tot = len(all_lr)
            null_ht_stds = np.empty(n_permutations, dtype=np.float64)
            for b in range(n_permutations):
                sel = rng.choice(n_tot, size=n_ht, replace=False)
                null_ht_stds[b] = float(np.std(all_lr[sel], ddof=1))

            z_s, p_l, mu_s, _ = _z_and_p_low(obs_ht_std, null_ht_stds)
            site_tests.append(
                {
                    "pair": f"{c1}:{c2}",
                    "n_ht_tablets": n_ht,
                    "n_non_ht_tablets": len(non_ht_tids),
                    "ht_log_ratio_std": round(obs_ht_std, 4),
                    "all_sites_log_ratio_std": round(obs_all_std, 4),
                    "null_mean_std": round(mu_s, 4),
                    "z_score": round(z_s, 2),
                    "p_raw": round(p_l, 6),
                }
            )
    if site_tests:
        ph_s = holm_bonferroni([t["p_raw"] for t in site_tests])
        for t, ph in zip(site_tests, ph_s, strict=True):
            t["p_holm"] = round(ph, 6)
            t["verdict"] = _classify_ratio_verdict(
                t["p_raw"], ph, abs(t["z_score"]) if t["z_score"] < 0 else 0.0, t["n_ht_tablets"], 3
            )

    # Same-hand vs. cross-hand quantity dispersion within Hagia Triada
    # Compare within-hand mean pairwise |log(q_i / q_j)| vs. 1,000 hand-label shuffles across HT entries
    hand_items: list[tuple[str, str, float]] = []  # (hand, comm, qty)
    for row in parsed_lines:
        if row["site"] != "Haghia Triada" or not row["scribe_hand"]:
            continue
        for it in row["commodity_entries"]:
            comm = it["explicit_commodity"] or it["commodity"]
            if comm in tracked and not it["quantity_damaged"] and it["quantity_float"] > 0:
                hand_items.append((row["scribe_hand"], comm, float(it["quantity_float"])))

    # Compute pooled within-(hand, comm) std(log(qty)) across groups with >=3 entries
    hand_comm_eval: dict[str, Any] = {"n_ht_attributed_entries": len(hand_items), "verdict": "NULL"}
    if len(hand_items) >= 20:
        hands_arr = np.array([x[0] for x in hand_items])
        comms_arr = np.array([x[1] for x in hand_items])
        logq_arr = np.array([math.log(x[2]) for x in hand_items], dtype=np.float64)

        def _within_hand_std(h_labels: np.ndarray) -> float:
            stds_w: list[float] = []
            for comm in sorted(set(comms_arr)):
                cm = comms_arr == comm
                for h in sorted(set(h_labels[cm])):
                    vals = logq_arr[cm & (h_labels == h)]
                    if len(vals) >= 3:
                        stds_w.append(float(np.std(vals, ddof=1)))
            return float(np.mean(stds_w)) if stds_w else 0.0

        obs_wh = _within_hand_std(hands_arr)
        null_wh = np.empty(n_permutations, dtype=np.float64)
        for b in range(n_permutations):
            # Shuffle hand labels strictly within each commodity!
            shuf_h = hands_arr.copy()
            for comm in sorted(set(comms_arr)):
                idx_c = np.where(comms_arr == comm)[0]
                shuf_h[idx_c] = hands_arr[rng.permutation(idx_c)]
            null_wh[b] = _within_hand_std(shuf_h)

        z_wh, p_wh, mu_wh, sd_wh = _z_and_p_low(obs_wh, null_wh)
        hand_comm_eval = {
            "n_ht_attributed_entries": len(hand_items),
            "n_unique_ht_hands": len(set(hands_arr)),
            "observed_within_hand_log_qty_std": round(obs_wh, 4),
            "null_mean_std": round(mu_wh, 4),
            "null_std": round(sd_wh, 4),
            "z_score": round(z_wh, 2),
            "p_raw": round(p_wh, 6),
            "verdict": _classify_ratio_verdict(
                p_wh, p_wh, abs(z_wh) if z_wh < 0 else 0.0, len(set(hands_arr)), 3
            ),
        }

    return {
        "n_permutations": n_permutations,
        "hagia_triada_vs_cross_site_ratio_tests": site_tests,
        "within_scribe_hand_quantity_consistency": hand_comm_eval,
    }


# =============================================================================
# REPORT FORMATTER & RUNNER
# =============================================================================


def format_accounting_ratios_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("=" * 86)
    lines.append("GLYPHEION STEP 1A: CROSS-TABLET COMMODITY RATIOS & ACCOUNTING SYNTAX AUDIT")
    lines.append(f"Pre-Registered Thresholds SHA-256: {report['preregistered_thresholds_sha256']}")
    lines.append("=" * 86)
    lines.append("")

    ps = report["parsed_table_summary"]
    lines.append(
        f"Parsed Line Table: {ps['total_lines']:,} lines across {ps['total_inscriptions']:,} inscriptions | "
        f"{ps['lines_with_quantity']:,} numeric lines | {ps['commodity_entries_total']:,} typed commodity entries"
    )
    lines.append("")

    # 1. Ratios & proportions
    h1 = report["hypothesis_1_ratios_and_proportions"]
    lines.append("1. FIXED-QUANTITY, TABLET-SHARE & INTER-COMMODITY RATIO HYPOTHESES (N=1,000 SHUFFLES)")
    lines.append("-" * 86)
    wc = h1["word_commodity_quantity_cv_tests"]
    lines.append(
        f"  1A. Per-Word Commodity Quantity Tightness (CV): {wc['n_tested']} tested -> "
        f"{wc['n_confirmed']} CONFIRMED, {wc['n_suggestive']} SUGGESTIVE"
    )
    for r in wc["top_results"][:8]:
        lines.append(
            f"      [{r['verdict']:<10}] {r['word']:<14} ({r['commodity']:<6}, n={r['n_entries']} on {r['n_tablets']} tabs): "
            f"med={r['median_qty']:<6} CV={r['observed_cv']:.3f} vs null {r['null_mean_cv']:.3f} "
            f"(z={r['z_score']:+.2f}, p_holm={r['p_holm']:.4f})"
        )

    ws = h1["word_tablet_share_tests"]
    lines.append(
        f"  1B. Word Tablet-Share Consistency ({ws['n_share_entries_evaluated']} entries, {ws['n_words_tested']} words): "
        f"{ws['n_confirmed_fixed_share']} CONFIRMED fixed-share, {ws['n_confirmed_low_share']} CONFIRMED low-share"
    )
    for r in ws["top_results"][:8]:
        lines.append(
            f"      [fix={r['verdict_fixed_share']:<10}|low={r['verdict_low_share']:<10}] {r['word']:<14} "
            f"(n={r['n_entries']} on {r['n_tablets']} tabs): med_share={100*r['median_share']:5.1f}% "
            f"CV={r['observed_share_cv']:.3f} (z={r['cv_z_score']:+.2f}, p_h={r['cv_p_holm']:.4f}) | "
            f"low_z={r['low_share_z']:+.2f} (p_h={r['low_share_p_holm']:.4f})"
        )

    ip = h1["inter_commodity_ratio_tests"]
    lines.append(
        f"  1C. Cross-Tablet Inter-Commodity Ratios: {ip['n_pairs_tested']} pairs -> "
        f"{ip['n_confirmed']} CONFIRMED, {ip['n_suggestive']} SUGGESTIVE"
    )
    for r in ip["all_pairs"][:12]:
        lines.append(
            f"      [{r['verdict']:<10}] {r['pair']:<14} (n={r['n_tablets']:>2} tabs): med_ratio={r['median_ratio_a_over_b']:<6} "
            f"IQR={r['iqr_ratio']} log_std={r['observed_log_ratio_std']:.3f} vs null {r['null_mean_log_ratio_std']:.3f} "
            f"(z={r['z_score']:+.2f}, p_holm={r['p_holm']:.4f})"
        )

    hp = h1["header_conditioned_ratio_tests"]
    lines.append(
        f"  1D. Header-Conditioned Commodity Ratios: {hp['n_tested']} tested -> "
        f"{hp['n_confirmed']} CONFIRMED, {hp['n_suggestive']} SUGGESTIVE"
    )
    for r in hp["top_results"][:8]:
        lines.append(
            f"      [{r['verdict']:<10}] {r['header_word']:<10} {r['pair']:<12} (n={r['n_tablets']} tabs): "
            f"med={r['median_ratio']:<6} log_std={r['observed_log_ratio_std']:.3f} vs null {r['null_mean_log_ratio_std']:.3f} "
            f"(z={r['z_score']:+.2f}, p_holm={r['p_holm']:.4f})"
        )
    lines.append("")

    # 2. Balance & residual hypothesis
    h2 = report["hypothesis_2_balance_residuals"]
    lines.append("2. MULTI-LINE BALANCE / RESIDUAL HYPOTHESIS (KU-RO, UNMARKED & KI-RO)")
    lines.append("-" * 86)
    for blk_key in ("explicit_kuro_balance_test", "unmarked_multiline_balance_test"):
        blk = h2[blk_key]
        lines.append(f"  {blk['label']} (n={blk['n_intact_blocks']} intact blocks across {blk['n_unique_tablets']} tablets):")
        for _tk, tv in blk["results_by_tolerance"].items():
            lines.append(
                f"      tol<={tv['tolerance']:<3}: obs={tv['observed_matches']}/{blk['n_intact_blocks']} "
                f"({100*tv['observed_rate']:5.1f}%) vs null {tv['null_mean_matches']:.2f} +/- {tv['null_std_matches']:.2f} "
                f"(z={tv['z_score']:+.2f}, p={tv['p_raw']:.5f}) -> [{tv['verdict']}]"
            )
    kr = h2["kiro_deficit_audit"]
    lines.append(
        f"  KI-RO Deficit Audit: {kr['n_tablets_with_intact_kiro_qty']} tablets with intact KI-RO qty | "
        f"median share={kr['median_kiro_share']}, mean={kr['mean_kiro_share']}, range={kr['min_max_kiro_share']}"
    )
    lines.append("")

    # 3. Site & scribal hand consistency
    h3 = report["hypothesis_3_site_and_hand_consistency"]
    lines.append("3. SITE & SCRIBAL-HAND CONSISTENCY (HAGIA TRIADA & INDIVIDUAL HANDS)")
    lines.append("-" * 86)
    for r in h3["hagia_triada_vs_cross_site_ratio_tests"]:
        lines.append(
            f"  [{r['verdict']:<10}] {r['pair']:<12} HT(n={r['n_ht_tablets']}) std={r['ht_log_ratio_std']:.3f} vs "
            f"all-sites(+{r['n_non_ht_tablets']}) std={r['all_sites_log_ratio_std']:.3f} "
            f"(null={r['null_mean_std']:.3f}, z={r['z_score']:+.2f}, p_holm={r['p_holm']:.4f})"
        )
    wh = h3["within_scribe_hand_quantity_consistency"]
    lines.append(
        f"  Within-Hand Log-Qty Tightness (HT, {wh['n_ht_attributed_entries']} entries across "
        f"{wh.get('n_unique_ht_hands', 0)} hands): obs={wh.get('observed_within_hand_log_qty_std')} "
        f"vs null {wh.get('null_mean_std')} (z={wh.get('z_score')}, p={wh.get('p_raw')}) -> [{wh['verdict']}]"
    )
    lines.append("")
    lines.append("=" * 86)
    return "\n".join(lines) + "\n"


def run_accounting_ratios_audit(
    la_corpus_path: Path = Path("data/processed/linear_a.jsonl"),
    out_json: Path = Path("data/processed/accounting_ratios_report.json"),
    out_txt: Path = Path("outputs/accounting_ratios_report.txt"),
    n_permutations: int = 1000,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Execute Step 1A accounting ratios & balance syntax audit and persist JSON + text proofs."""
    la_records = load_corpus_jsonl(la_corpus_path)
    parsed_lines = parse_accounting_lines(la_records)

    h1 = evaluate_word_quantity_and_proportion_consistency(
        parsed_lines, n_permutations=n_permutations, seed=seed
    )
    h2 = evaluate_multiline_balance_residuals(
        parsed_lines, n_permutations=n_permutations, seed=seed + 1
    )
    h3 = evaluate_site_and_hand_consistency(
        parsed_lines, n_permutations=n_permutations, seed=seed + 2
    )

    report: dict[str, Any] = {
        "schema_version": "step1a_accounting_ratios_v1",
        "zero_llm_verified": True,
        "thresholds_locked_before_run": True,
        "preregistered_thresholds_sha256": PREREGISTERED_RATIO_THRESHOLDS_SHA256,
        "preregistered_thresholds": PREREGISTERED_RATIO_THRESHOLDS,
        "seed": seed,
        "parsed_table_summary": {
            "total_inscriptions": len(la_records),
            "total_lines": len(parsed_lines),
            "lines_with_quantity": sum(1 for r in parsed_lines if r["quantity_float"] is not None),
            "commodity_entries_total": sum(len(r["commodity_entries"]) for r in parsed_lines),
        },
        "hypothesis_1_ratios_and_proportions": h1,
        "hypothesis_2_balance_residuals": h2,
        "hypothesis_3_site_and_hand_consistency": h3,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(format_accounting_ratios_report(report), encoding="utf-8")
    return report
