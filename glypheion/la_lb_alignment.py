"""Step 8B (Track 1): Null-Calibrated Linear A <-> Linear B Phonetic, Geographic & Structural Alignment.

Zero-LLM, deterministic, pre-registered audit (SHA-256 locked thresholds, N = 2,000 shuffles,
M = 12 global Holm-Bonferroni tests) testing whether Linear A vocabulary survives into Mycenaean
Greek Linear B above length- and frequency-matched random-syllabary collision baselines, and
whether surviving forms concentrate specifically in **Crete Linear B** (Knossos/Khania) vs.
**Mainland Greece Linear B** (Pylos/Thebes/Mycenae/Tiryns):

1. **Pillar 1 — Exact & Length-Stratified Overlap + Crete-vs.-Mainland Negative Control:**
   Tests exact Linear A <-> Linear B matches at ``len >= 3``, ``len >= 4``, and ``len == 2``
   against N = 2,000 empirical-sign-frequency random-syllabary null lexicons, and tests whether
   ``len >= 3`` exact matches are significantly enriched in **Crete-Only Linear B** vs.
   **Mainland-Only Linear B** (N = 2,000 site-label permutations).
2. **Pillar 2 — Hellenized Stem-Extension & Final-Vowel Adaptation Alignment:**
   Tests whether Linear A ``>= 3``-sign words embed as exact left-stems inside longer Linear B
   words (Greek suffixation of Minoan stems) OR match Linear B via final-consonant-row vowel
   adaptation (e.g., ``-E/-I/-U -> -O/-A``) above N = 2,000 random-syllabary nulls, and tests
   Crete-vs.-Mainland specificity of those adapted candidates.
3. **Pillar 3 — Functional Role Stratification & Cross-Script Syntax Preservation:**
   Tests (a) Clay Tablets vs. Sacred Stone (``Za``) match rate into Linear B, (b) Body/Roster vs.
   ``L0`` Header match rate into Crete Linear B, (c) Cross-Site Linear A Bridges vs. Single-Site
   words, (d) Cross-script ``L0`` line-initial rate correlation across shared ``>= 3``-sign words,
   and (e) 2-sign ending frequency correlation between Linear A and Linear B (testing whether
   Step 8A's Minoan 2-sign endings are shared with Greek or Minoan-distinct).
4. **Pillar 4 — Auditable Cross-Script Match & Flagship Word Ledger (Zero Fabricated Glosses):**
   Catalogs every ``>= 3``-sign exact match (tagged ``CRETE_ONLY``, ``CRETE_AND_MAINLAND``,
   ``MAINLAND_ONLY``), every ``>= 4``-sign match, top Hellenized stem/vowel-swap candidates, and
   exact status of flagship Step 5–8A Linear A words.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from glypheion.data.ingest import load_corpus_jsonl
from glypheion.engine.internal_structure import _z_and_p
from glypheion.engine.structural_slots import holm_bonferroni
from glypheion.paradigm_clustering import (
    _cv_consonant_vowel,
    _sample_length_matched_lexicon,
    _sign_unigram_dist,
)
from glypheion.sealing_accounting_graph import _spearman_rho, _support_code

PREREGISTERED_LA_LB_CONFIG: dict[str, Any] = {
    "version": "step8b_la_lb_alignment_v1",
    "n_permutations": 2000,
    "confirmed_p_holm_lt": 0.01,
    "confirmed_abs_z_ge": 3.0,
    "suggestive_p_holm_lt": 0.05,
    "suggestive_p_raw_lt": 0.01,
    "suggestive_abs_z_ge": 2.0,
    "min_word_signs": 2,
    "max_word_signs": 10,
    "crete_lb_sites": [
        "Knossos",
        "Vases - Knossos",
        "Khania",
        "Vases - Khania",
        "Vases - Mallia",
        "Sissi",
    ],
}

PREREGISTERED_LA_LB_SHA256: str = hashlib.sha256(
    json.dumps(PREREGISTERED_LA_LB_CONFIG, sort_keys=True).encode("utf-8")
).hexdigest()

SUBSCRIPT_NORM = str.maketrans("₂₃₄", "234")
EXCLUDED_META = {"[DAMAGED]", "—", "double mina", "E"}
NON_PHONETIC_SIGNS = {
    "GRA",
    "VIN",
    "OLE",
    "NI",
    "CYP",
    "OLIV",
    "VIR",
    "CAP",
    "BOS",
    "OVIS",
    "FIC",
    "AROM",
    "VESSEL",
}
SIGN_VALID_RE = re.compile(r"^(?:\*\d+[A-Za-z]?|[A-Z]{1,3}[234]?)$")

FLAGSHIP_LA_WORDS = [
    "KU-RO",
    "KI-RO",
    "A-DU",
    "RE-ZA",
    "DA-RE",
    "KU-PA",
    "KU-PA3-NU",
    "SA-RA2",
    "SA-RU",
    "MA-DI",
    "PA-DE",
    "TA-NA-TI",
    "PA-TA-NE",
    "DI-NA-U",
    "KA-PA",
    "PA-I-TO",
    "SU-KI-RI-TA",
    "SE-TO-I-JA",
    "JA-SA-SA-RA-ME",
    "DA-SI-*118",
]


def _gate(p_raw: float, p_holm: float, abs_z: float) -> str:
    cfg = PREREGISTERED_LA_LB_CONFIG
    if p_holm < cfg["confirmed_p_holm_lt"] and abs_z >= cfg["confirmed_abs_z_ge"]:
        return "CONFIRMED"
    if p_holm < cfg["suggestive_p_holm_lt"] or (
        p_raw < cfg["suggestive_p_raw_lt"] and abs_z >= cfg["suggestive_abs_z_ge"]
    ):
        return "SUGGESTIVE"
    return "NULL"


def _parse_norm_word(tok: str) -> tuple[str, ...] | None:
    """Parse a clean hyphenated phonetic word with unified ASCII subscripts (RA2, PA3, PU2)."""
    st = str(tok).strip().upper().translate(SUBSCRIPT_NORM)
    if not st or st in EXCLUDED_META or "[" in st or "+" in st or "⁄" in st or "/" in st or "-VS" in st or "VAS" in st or ";" in st:
        return None
    if "-" not in st:
        return None
    parts = [p.strip() for p in st.split("-") if p.strip()]
    cfg = PREREGISTERED_LA_LB_CONFIG
    if not (cfg["min_word_signs"] <= len(parts) <= cfg["max_word_signs"]):
        return None
    for p in parts:
        if p in NON_PHONETIC_SIGNS or p.isdigit() or not SIGN_VALID_RE.match(p):
            return None
    return tuple(parts)


def _final_vowel_key(w: tuple[str, ...]) -> tuple[tuple[str, ...], str] | None:
    """For a >=3-sign word ending in a CV sign, return (stem_prefix, consonant_row), else None."""
    if len(w) < 3:
        return None
    cv = _cv_consonant_vowel(w[-1])
    if cv is None or cv[0] == "V_PURE":
        return None
    return (w[:-1], cv[0])


def run_la_lb_alignment_audit(
    n_permutations: int = 2000,
    seed: int = 20262600,
    out_json: Path = Path("data/processed/step8b_la_lb_alignment.json"),
    out_txt: Path = Path("outputs/step8b_la_lb_alignment.txt"),
) -> dict[str, Any]:
    """Run Step 8B Null-Calibrated Linear A <-> Linear B Phonetic & Structural Alignment."""
    rng = np.random.default_rng(seed)
    la_records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))
    lb_records = load_corpus_jsonl(Path("data/processed/linear_b.jsonl"))

    crete_lb_sites = set(PREREGISTERED_LA_LB_CONFIG["crete_lb_sites"])

    # 1. Index Linear A words with support, site, L0 rate
    la_occ: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in la_records:
        iid = r["inscription_id"]
        site = str(r.get("site") or "UNKNOWN")
        sup = _support_code(iid)
        for l_idx, ln in enumerate(r.get("lines") or []):
            for tok in ln:
                w = _parse_norm_word(tok)
                if w is not None:
                    la_occ[w].append({"iid": iid, "site": site, "support": sup, "line_idx": l_idx})

    # 2. Index Linear B words with Crete vs. Mainland geography, site, L0 rate
    lb_occ: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in lb_records:
        iid = r["inscription_id"]
        site = str(r.get("site") or "UNKNOWN")
        region = "CRETE" if site in crete_lb_sites else "MAINLAND"
        for l_idx, ln in enumerate(r.get("lines") or []):
            for tok in ln:
                w = _parse_norm_word(tok)
                if w is not None:
                    lb_occ[w].append({"iid": iid, "site": site, "region": region, "line_idx": l_idx})

    la_words = set(la_occ.keys())
    lb_words = set(lb_occ.keys())

    lb_region_tag: dict[tuple[str, ...], str] = {}
    for w, occs in lb_occ.items():
        regs = {o["region"] for o in occs}
        if regs == {"CRETE"}:
            lb_region_tag[w] = "CRETE_ONLY"
        elif regs == {"MAINLAND"}:
            lb_region_tag[w] = "MAINLAND_ONLY"
        else:
            lb_region_tag[w] = "CRETE_AND_MAINLAND"

    # Subsets by length
    la_len2 = {w for w in la_words if len(w) == 2}
    la_len3p = {w for w in la_words if len(w) >= 3}
    la_len4p = {w for w in la_words if len(w) >= 4}
    lb_len2 = {w for w in lb_words if len(w) == 2}
    lb_len3p = {w for w in lb_words if len(w) >= 3}
    lb_len4p = {w for w in lb_words if len(w) >= 4}

    # Precompute fast LB lookup sets for Pillar 2 (left-stems of longer LB words & final-vowel keys)
    lb_left_stems_3p: dict[tuple[str, ...], list[tuple[str, ...]]] = defaultdict(list)
    lb_fv_keys_3p: dict[tuple[tuple[str, ...], str], list[tuple[str, ...]]] = defaultdict(list)
    for w in lb_words:
        if len(w) >= 4:
            for k in range(3, len(w)):
                lb_left_stems_3p[w[:k]].append(w)
        fk = _final_vowel_key(w)
        if fk is not None:
            lb_fv_keys_3p[fk].append(w)

    lb_left_stem_set = set(lb_left_stems_3p.keys())

    # Empirical sign unigram distributions for length-matched random-syllabary nulls
    la_signs, la_probs = _sign_unigram_dist(la_words)
    la_len_counts = Counter(len(w) for w in la_words)

    # =========================================================================
    # PILLAR 1 & PILLAR 2 MONTE CARLO COLLISION BASELINE (N = 2,000)
    # =========================================================================
    obs_ex_2 = len(la_len2 & lb_len2)
    obs_ex_3p = len(la_len3p & lb_len3p)
    obs_ex_4p = len(la_len4p & lb_len4p)

    # Non-identical stem-extension matches: LA word (len >= 3) is NOT exact in LB, but is an exact left prefix of a longer LB word
    la_stem_ext_matches = {w for w in la_len3p if w not in lb_words and w in lb_left_stem_set}
    obs_stem_ext = len(la_stem_ext_matches)

    # Non-identical final-vowel adaptation matches: LA word (len >= 3) NOT exact in LB, shares (stem, final_cons) with LB word of same length
    def _count_fv_matches(cand_words: set[tuple[str, ...]]) -> set[tuple[str, ...]]:
        hits: set[tuple[str, ...]] = set()
        for w in cand_words:
            if len(w) < 3 or w in lb_words:
                continue
            fk = _final_vowel_key(w)
            if fk is not None and fk in lb_fv_keys_3p and any(lbw != w for lbw in lb_fv_keys_3p[fk]):
                hits.add(w)
        return hits

    la_fv_matches = _count_fv_matches(la_len3p)
    obs_fv = len(la_fv_matches)

    null_ex_2 = np.empty(n_permutations, dtype=np.float64)
    null_ex_3p = np.empty(n_permutations, dtype=np.float64)
    null_ex_4p = np.empty(n_permutations, dtype=np.float64)
    null_stem_ext = np.empty(n_permutations, dtype=np.float64)
    null_fv = np.empty(n_permutations, dtype=np.float64)

    for b in range(n_permutations):
        rlex = _sample_length_matched_lexicon(rng, la_len_counts, la_signs, la_probs)
        r2 = {w for w in rlex if len(w) == 2}
        r3p = {w for w in rlex if len(w) >= 3}
        r4p = {w for w in rlex if len(w) >= 4}
        null_ex_2[b] = float(len(r2 & lb_len2))
        null_ex_3p[b] = float(len(r3p & lb_len3p))
        null_ex_4p[b] = float(len(r4p & lb_len4p))
        null_stem_ext[b] = float(sum(1 for w in r3p if w not in lb_words and w in lb_left_stem_set))
        null_fv[b] = float(len(_count_fv_matches(r3p)))

    def _stat_int(obs_v: int, arr: np.ndarray) -> dict[str, Any]:
        z, p, mu, sd = _z_and_p(float(obs_v), arr)
        return {
            "observed": obs_v,
            "null_mean": round(mu, 2),
            "null_std": round(sd, 2),
            "z_score": round(z, 2),
            "p_raw": round(p, 6),
        }

    p1_ex_3p = _stat_int(obs_ex_3p, null_ex_3p)
    p1_ex_4p = _stat_int(obs_ex_4p, null_ex_4p)
    p1_ex_2 = _stat_int(obs_ex_2, null_ex_2)
    p2_stem_ext = _stat_int(obs_stem_ext, null_stem_ext)
    p2_fv = _stat_int(obs_fv, null_fv)

    # =========================================================================
    # CRETE-ONLY VS MAINLAND-ONLY SPECIFICITY TESTS (EXACT & ADAPTED >= 3 SIGNS)
    # =========================================================================
    # Baseline among exclusive Linear B >=3-sign words (CRETE_ONLY vs MAINLAND_ONLY)
    lb_excl_3p = [w for w in lb_len3p if lb_region_tag[w] in {"CRETE_ONLY", "MAINLAND_ONLY"}]
    lb_excl_crete_flags = np.array([1.0 if lb_region_tag[w] == "CRETE_ONLY" else 0.0 for w in lb_excl_3p], dtype=np.float64)
    baseline_crete_excl_rate = float(np.mean(lb_excl_crete_flags))

    def _test_crete_specificity(matched_lb_words: set[tuple[str, ...]]) -> dict[str, Any]:
        excl_matched = [w for w in matched_lb_words if lb_region_tag.get(w) in {"CRETE_ONLY", "MAINLAND_ONLY"}]
        n_m = len(excl_matched)
        n_cr = sum(1 for w in excl_matched if lb_region_tag[w] == "CRETE_ONLY")
        n_ml = n_m - n_cr
        n_both = sum(1 for w in matched_lb_words if lb_region_tag.get(w) == "CRETE_AND_MAINLAND")
        if n_m == 0:
            return {
                "n_exclusive_matches": 0,
                "crete_only": 0,
                "mainland_only": 0,
                "crete_and_mainland": n_both,
                "observed_crete_share": 0.0,
                "baseline_lb_crete_share": round(baseline_crete_excl_rate, 4),
                "z_score": 0.0,
                "p_raw": 1.0,
            }
        obs_rate = n_cr / n_m
        null_rates = np.empty(n_permutations, dtype=np.float64)
        n_pool = len(lb_excl_crete_flags)
        for b in range(n_permutations):
            idx = rng.choice(n_pool, size=n_m, replace=False)
            null_rates[b] = float(np.mean(lb_excl_crete_flags[idx]))
        z_c, p_c, mu_c, _ = _z_and_p(obs_rate, null_rates)
        return {
            "n_exclusive_matches": n_m,
            "crete_only": n_cr,
            "mainland_only": n_ml,
            "crete_and_mainland": n_both,
            "observed_crete_share": round(obs_rate, 4),
            "baseline_lb_crete_share": round(mu_c, 4),
            "z_score": round(z_c, 2),
            "p_raw": round(p_c, 6),
        }

    exact_3p_set = la_len3p & lb_len3p
    p1_crete_exact_3p = _test_crete_specificity(exact_3p_set)

    adapted_lb_targets: set[tuple[str, ...]] = set()
    for w in la_stem_ext_matches:
        adapted_lb_targets.update(lb_left_stems_3p[w])
    for w in la_fv_matches:
        fk = _final_vowel_key(w)
        if fk is not None:
            adapted_lb_targets.update(lbw for lbw in lb_fv_keys_3p[fk] if lbw != w)
    p2_crete_adapted_3p = _test_crete_specificity(adapted_lb_targets)

    # =========================================================================
    # PILLAR 3: FUNCTIONAL ROLE STRATIFICATION & CROSS-SCRIPT SYNTAX
    # =========================================================================
    # 3A. Clay Tablets vs. Sacred Stone Za match rate into Linear B (len >= 3 exact)
    la_tab_3p = {w for w in la_len3p if any(o["support"] == "Tablet" for o in la_occ[w])}
    la_za_3p = {w for w in la_len3p if any(o["support"] == "Za" for o in la_occ[w])}
    tab_only_3p = la_tab_3p - la_za_3p
    za_only_3p = la_za_3p - la_tab_3p

    def _perm_rate_diff(set_a: set[tuple[str, ...]], set_b: set[tuple[str, ...]], target_set: set[tuple[str, ...]]) -> dict[str, Any]:
        fa = [1.0 if w in target_set else 0.0 for w in set_a]
        fb = [1.0 if w in target_set else 0.0 for w in set_b]
        if not fa or not fb:
            return {"n_a": len(fa), "n_b": len(fb), "rate_a": 0.0, "rate_b": 0.0, "z_score": 0.0, "p_raw": 1.0}
        ra = float(np.mean(fa))
        rb = float(np.mean(fb))
        obs_d = ra - rb
        comb = np.array(fa + fb, dtype=np.float64)
        na = len(fa)
        null_d = np.empty(n_permutations, dtype=np.float64)
        for b in range(n_permutations):
            pv = rng.permutation(comb)
            null_d[b] = float(np.mean(pv[:na]) - np.mean(pv[na:]))
        z_d, p_d, mu_d, _ = _z_and_p(obs_d, null_d)
        return {
            "n_a": len(fa),
            "hits_a": int(sum(fa)),
            "rate_a": round(ra, 4),
            "n_b": len(fb),
            "hits_b": int(sum(fb)),
            "rate_b": round(rb, 4),
            "observed_diff": round(obs_d, 4),
            "null_mean_diff": round(mu_d, 4),
            "z_score": round(z_d, 2),
            "p_raw": round(p_d, 6),
        }

    p3_clay_vs_za = _perm_rate_diff(tab_only_3p, za_only_3p, lb_len3p)

    # 3B. Body Entries vs. L0 Header-Dominant Clay Words matching Crete Linear B (len >= 3)
    crete_lb_3p = {w for w in lb_len3p if lb_region_tag[w] in {"CRETE_ONLY", "CRETE_AND_MAINLAND"}}
    la_tab_l0_rate: dict[tuple[str, ...], float] = {}
    for w in la_tab_3p:
        t_occs = [o for o in la_occ[w] if o["support"] == "Tablet"]
        la_tab_l0_rate[w] = sum(1.0 for o in t_occs if o["line_idx"] == 0) / len(t_occs)

    body_3p = {w for w, r in la_tab_l0_rate.items() if r < 0.5}
    header_3p = {w for w, r in la_tab_l0_rate.items() if r >= 0.5}
    p3_body_vs_header = _perm_rate_diff(body_3p, header_3p, crete_lb_3p)

    # 3C. Cross-Site Linear A Words (>=2 LA sites) vs. Single-Site LA Words matching Linear B (len >= 3)
    la_multisite_3p = {w for w in la_len3p if len({o["site"] for o in la_occ[w]}) >= 2}
    la_singlesite_3p = la_len3p - la_multisite_3p
    p3_multisite_vs_single = _perm_rate_diff(la_multisite_3p, la_singlesite_3p, lb_len3p)

    # 3D. Cross-Script L0 Line-Initial Rate Correlation on Exact Shared >=3-Sign Tablet Words
    shared_tab_3p = sorted(w for w in exact_3p_set if w in la_tab_l0_rate)
    if len(shared_tab_3p) >= 5:
        la_l0_vec = np.array([la_tab_l0_rate[w] for w in shared_tab_3p], dtype=np.float64)
        lb_l0_vec = np.array(
            [sum(1.0 for o in lb_occ[w] if o["line_idx"] == 0) / len(lb_occ[w]) for w in shared_tab_3p],
            dtype=np.float64,
        )
        obs_l0_rho = _spearman_rho(la_l0_vec, lb_l0_vec)
        null_l0_rho = np.empty(n_permutations, dtype=np.float64)
        for b in range(n_permutations):
            null_l0_rho[b] = _spearman_rho(rng.permutation(la_l0_vec), lb_l0_vec)
        z_l0r, p_l0r, mu_l0r, _ = _z_and_p(obs_l0_rho, null_l0_rho)
    else:
        obs_l0_rho, z_l0r, p_l0r, mu_l0r = 0.0, 0.0, 1.0, 0.0

    p3_l0_corr: dict[str, Any] = {
        "n_shared_3p_tablet_words": len(shared_tab_3p),
        "observed_rho": round(obs_l0_rho, 4),
        "null_mean_rho": round(mu_l0r, 4),
        "z_score": round(z_l0r, 2),
        "p_raw": round(p_l0r, 6),
    }

    # 3E. 2-Sign Ending Frequency Correlation between Linear A and Linear B (len >= 4 words)
    la_end2 = Counter((w[-2], w[-1]) for w in la_len4p)
    lb_end2 = Counter((w[-2], w[-1]) for w in lb_len4p)
    top_end_vocab = sorted({e for e, c in la_end2.items() if c >= 2} | {e for e, c in lb_end2.most_common(60)})
    la_e2_vec = np.array([float(la_end2[e]) for e in top_end_vocab], dtype=np.float64)
    lb_e2_vec = np.array([float(lb_end2[e]) for e in top_end_vocab], dtype=np.float64)
    obs_e2_rho = _spearman_rho(la_e2_vec, lb_e2_vec)
    null_e2_rho = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        null_e2_rho[b] = _spearman_rho(rng.permutation(la_e2_vec), lb_e2_vec)
    z_e2, _, mu_e2, _ = _z_and_p(obs_e2_rho, null_e2_rho)
    # Two-tailed permutation p-value so extreme anti-correlation (disjoint endings) is properly tested
    p_e2 = float((np.sum(np.abs(null_e2_rho) >= abs(obs_e2_rho)) + 1) / (n_permutations + 1))
    p3_2sign_ending_corr: dict[str, Any] = {
        "n_2sign_endings_tested": len(top_end_vocab),
        "observed_rho": round(obs_e2_rho, 4),
        "null_mean_rho": round(mu_e2, 4),
        "z_score": round(z_e2, 2),
        "p_raw": round(p_e2, 6),
        "direction": "DISJOINT_ANTI_CORRELATED" if obs_e2_rho < 0 else "SHARED_CORRELATED",
        "top_la_2sign_endings_in_lb": [
            {
                "ending": f"-{e[0]}-{e[1]}",
                "la_stems": la_end2[e],
                "lb_stems": lb_end2[e],
            }
            for e, _ in la_end2.most_common(10)
        ],
    }

    # =========================================================================
    # GLOBAL HOLM-BONFERRONI CORRECTION ACROSS ALL 12 PRE-REGISTERED TESTS
    # =========================================================================
    test_refs: list[tuple[dict[str, Any], float]] = [
        (p1_ex_3p, p1_ex_3p["p_raw"]),
        (p1_ex_4p, p1_ex_4p["p_raw"]),
        (p1_crete_exact_3p, p1_crete_exact_3p["p_raw"]),
        (p1_ex_2, p1_ex_2["p_raw"]),
        (p2_stem_ext, p2_stem_ext["p_raw"]),
        (p2_fv, p2_fv["p_raw"]),
        (p2_crete_adapted_3p, p2_crete_adapted_3p["p_raw"]),
        (p3_clay_vs_za, p3_clay_vs_za["p_raw"]),
        (p3_body_vs_header, p3_body_vs_header["p_raw"]),
        (p3_multisite_vs_single, p3_multisite_vs_single["p_raw"]),
        (p3_l0_corr, p3_l0_corr["p_raw"]),
        (p3_2sign_ending_corr, p3_2sign_ending_corr["p_raw"]),
    ]
    phs = holm_bonferroni([p for _, p in test_refs])
    for (entry, p_raw), p_h in zip(test_refs, phs, strict=True):
        entry["p_holm"] = round(p_h, 6)
        entry["verdict"] = _gate(p_raw, p_h, abs(float(entry["z_score"])))

    # =========================================================================
    # PILLAR 4: COMPLETE AUDITABLE MATCH & FLAGSHIP WORD LEDGER
    # =========================================================================
    exact_3p_catalog: list[dict[str, Any]] = []
    for w in sorted(exact_3p_set, key=lambda x: (-len(x), lb_region_tag[x], x)):
        la_s = sorted({o["site"] for o in la_occ[w]})
        la_sups = sorted({o["support"] for o in la_occ[w]})
        lb_s = Counter(o["site"] for o in lb_occ[w])
        exact_3p_catalog.append(
            {
                "word": "-".join(w),
                "n_signs": len(w),
                "lb_region": lb_region_tag[w],
                "la_count": len(la_occ[w]),
                "la_supports": la_sups,
                "la_sites": la_s,
                "la_ids": sorted({o["iid"] for o in la_occ[w]})[:4],
                "lb_count": len(lb_occ[w]),
                "lb_sites": dict(lb_s.most_common(4)),
            }
        )

    stem_ext_catalog: list[dict[str, Any]] = []
    for w in sorted(la_stem_ext_matches, key=lambda x: (-len(x), x)):
        targets = sorted(lb_left_stems_3p[w], key=lambda x: (lb_region_tag[x], x))
        stem_ext_catalog.append(
            {
                "la_word": "-".join(w),
                "la_sites": sorted({o["site"] for o in la_occ[w]}),
                "la_supports": sorted({o["support"] for o in la_occ[w]}),
                "lb_extended_forms": [
                    {"lb_word": "-".join(t), "suffix_added": "-" + "-".join(t[len(w) :]), "lb_region": lb_region_tag[t]}
                    for t in targets[:4]
                ],
            }
        )

    fv_catalog: list[dict[str, Any]] = []
    for w in sorted(la_fv_matches, key=lambda x: (-len(x), x)):
        fk = _final_vowel_key(w)
        assert fk is not None
        targets = sorted([t for t in lb_fv_keys_3p[fk] if t != w], key=lambda x: (lb_region_tag[x], x))
        fv_catalog.append(
            {
                "la_word": "-".join(w),
                "la_sites": sorted({o["site"] for o in la_occ[w]}),
                "la_supports": sorted({o["support"] for o in la_occ[w]}),
                "lb_vowel_adapted_forms": [
                    {"lb_word": "-".join(t), "swap": f"{w[-1]}->{t[-1]}", "lb_region": lb_region_tag[t]}
                    for t in targets[:4]
                ],
            }
        )

    fv_non_o_to_o = sum(
        1
        for entry in fv_catalog
        if any(
            (_cv_consonant_vowel(entry["la_word"].split("-")[-1]) or ("", ""))[1] != "O"
            and (_cv_consonant_vowel(f["lb_word"].split("-")[-1]) or ("", ""))[1] == "O"
            for f in entry["lb_vowel_adapted_forms"]
        )
    )
    p2_fv["non_o_to_o_hellenized_count"] = fv_non_o_to_o
    p2_fv["non_o_to_o_hellenized_share"] = round(fv_non_o_to_o / max(len(fv_catalog), 1), 4)

    # Flagship Linear A word audit table
    flagship_audit: list[dict[str, Any]] = []
    for fw in FLAGSHIP_LA_WORDS:
        wt = tuple(fw.split("-"))
        in_la = wt in la_words
        in_lb_exact = wt in lb_words
        ext_lb = ["-".join(t) for t in sorted(lb_left_stems_3p.get(wt, []))[:3]] if len(wt) >= 3 else []
        fk = _final_vowel_key(wt)
        fv_lb = ["-".join(t) for t in sorted(lb_fv_keys_3p.get(fk, [])) if t != wt][:3] if fk else []
        flagship_audit.append(
            {
                "word": fw,
                "in_la_corpus": in_la,
                "exact_in_lb": in_lb_exact,
                "lb_region": lb_region_tag.get(wt, "NONE"),
                "lb_count": len(lb_occ.get(wt, [])),
                "lb_stem_extensions": ext_lb,
                "lb_final_vowel_matches": fv_lb,
            }
        )

    report: dict[str, Any] = {
        "schema_version": "step8b_la_lb_alignment_v1",
        "zero_llm_verified": True,
        "preregistered_config_sha256": PREREGISTERED_LA_LB_SHA256,
        "n_permutations": n_permutations,
        "n_global_holm_tests": len(test_refs),
        "corpus_summary": {
            "la_clean_words_total": len(la_words),
            "la_len2": len(la_len2),
            "la_len3p": len(la_len3p),
            "la_len4p": len(la_len4p),
            "lb_clean_words_total": len(lb_words),
            "lb_len3p": len(lb_len3p),
            "lb_len3p_crete_only": sum(1 for w in lb_len3p if lb_region_tag[w] == "CRETE_ONLY"),
            "lb_len3p_mainland_only": sum(1 for w in lb_len3p if lb_region_tag[w] == "MAINLAND_ONLY"),
            "lb_len3p_crete_and_mainland": sum(1 for w in lb_len3p if lb_region_tag[w] == "CRETE_AND_MAINLAND"),
        },
        "pillar_1_exact_and_geographic_overlap": {
            "exact_len3p_vs_null": p1_ex_3p,
            "exact_len4p_vs_null": p1_ex_4p,
            "crete_specificity_exact_len3p": p1_crete_exact_3p,
            "exact_len2_collision_baseline": p1_ex_2,
        },
        "pillar_2_hellenized_stem_and_vowel_alignment": {
            "stem_extension_len3p_vs_null": p2_stem_ext,
            "final_vowel_adaptation_len3p_vs_null": p2_fv,
            "crete_specificity_adapted_len3p": p2_crete_adapted_3p,
        },
        "pillar_3_role_stratification_and_syntax": {
            "clay_tablets_vs_za_stone_match_rate": p3_clay_vs_za,
            "body_vs_l0_header_crete_match_rate": p3_body_vs_header,
            "multisite_vs_singlesite_la_match_rate": p3_multisite_vs_single,
            "cross_script_l0_rate_spearman": p3_l0_corr,
            "two_sign_ending_freq_spearman": p3_2sign_ending_corr,
        },
        "pillar_4_auditable_match_ledger": {
            "exact_len3p_matches": exact_3p_catalog,
            "stem_extension_candidates": stem_ext_catalog[:25],
            "final_vowel_candidates": fv_catalog[:25],
            "flagship_la_word_audit": flagship_audit,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(format_la_lb_alignment_report(report), encoding="utf-8")
    return report


def format_la_lb_alignment_report(report: dict[str, Any]) -> str:
    cs = report["corpus_summary"]
    p1 = report["pillar_1_exact_and_geographic_overlap"]
    p2 = report["pillar_2_hellenized_stem_and_vowel_alignment"]
    p3 = report["pillar_3_role_stratification_and_syntax"]
    p4 = report["pillar_4_auditable_match_ledger"]

    lines: list[str] = [
        "=" * 96,
        "GLYPHEION STEP 8B: NULL-CALIBRATED LINEAR A <-> LINEAR B PHONETIC & STRUCTURAL ALIGNMENT",
        f"Config SHA-256: {report['preregistered_config_sha256']} | N={report['n_permutations']} | Holm M={report['n_global_holm_tests']}",
        f"LA={cs['la_clean_words_total']} words (len>=3: {cs['la_len3p']}, len>=4: {cs['la_len4p']}) | "
        f"LB={cs['lb_clean_words_total']} (len>=3: Crete-Only={cs['lb_len3p_crete_only']}, Mainland-Only={cs['lb_len3p_mainland_only']}, Both={cs['lb_len3p_crete_and_mainland']})",
        "=" * 96,
        "",
        "1. PILLAR 1: EXACT OVERLAP & CRETE-VS.-MAINLAND NEGATIVE CONTROL",
        "-" * 96,
    ]
    for label, d in [
        ("Exact len>=3 Matches vs Null", p1["exact_len3p_vs_null"]),
        ("Exact len>=4 Matches vs Null", p1["exact_len4p_vs_null"]),
        ("Exact len==2 Baseline vs Null", p1["exact_len2_collision_baseline"]),
    ]:
        lines.append(
            f"  [{d['verdict']:<10}] {label:<32}: obs={d['observed']:>3} vs null {d['null_mean']:>5.2f} "
            f"(z={d['z_score']:+6.2f}, p_h={d['p_holm']:.4f})"
        )
    ce = p1["crete_specificity_exact_len3p"]
    lines.append(
        f"  [{ce['verdict']:<10}] Crete-Only Share (Exact len>=3) : {ce['crete_only']}/{ce['n_exclusive_matches']} "
        f"({100*ce['observed_crete_share']:.1f}%) vs LB baseline {100*ce['baseline_lb_crete_share']:.1f}% "
        f"(Both={ce['crete_and_mainland']}; z={ce['z_score']:+.2f}, p_h={ce['p_holm']:.4f})"
    )

    lines.extend(["", "2. PILLAR 2: HELLENIZED STEM-EXTENSION & FINAL-VOWEL ADAPTATION (len>=3)", "-" * 96])
    se = p2["stem_extension_len3p_vs_null"]
    fv = p2["final_vowel_adaptation_len3p_vs_null"]
    lines.append(
        f"  [{se['verdict']:<10}] {'Stem-Extension LA->LB vs Null':<32}: "
        f"obs={se['observed']:>3} vs null {se['null_mean']:>5.2f} (z={se['z_score']:+6.2f}, p_h={se['p_holm']:.4f})"
    )
    lines.append(
        f"  [{fv['verdict']:<10}] {'Final-Vowel Swap LA->LB vs Null':<32}: "
        f"obs={fv['observed']:>3} vs null {fv['null_mean']:>5.2f} "
        f"(z={fv['z_score']:+6.2f}, p_h={fv['p_holm']:.4f}; "
        f"non-O->-O={fv['non_o_to_o_hellenized_count']}/{fv['observed']})"
    )
    ca = p2["crete_specificity_adapted_len3p"]
    lines.append(
        f"  [{ca['verdict']:<10}] Crete-Only Share (Adapted >=3)  : {ca['crete_only']}/{ca['n_exclusive_matches']} "
        f"({100*ca['observed_crete_share']:.1f}%) vs LB baseline {100*ca['baseline_lb_crete_share']:.1f}% "
        f"(Both={ca['crete_and_mainland']}; z={ca['z_score']:+.2f}, p_h={ca['p_holm']:.4f})"
    )

    lines.extend(["", "3. PILLAR 3: FUNCTIONAL ROLE STRATIFICATION & CROSS-SCRIPT SYNTAX", "-" * 96])
    cz = p3["clay_tablets_vs_za_stone_match_rate"]
    bh = p3["body_vs_l0_header_crete_match_rate"]
    ms = p3["multisite_vs_singlesite_la_match_rate"]
    l0 = p3["cross_script_l0_rate_spearman"]
    e2 = p3["two_sign_ending_freq_spearman"]
    lines.append(
        f"  [{cz['verdict']:<10}] Clay Tablets vs Za Stone -> LB  : Clay={cz['hits_a']}/{cz['n_a']} ({100*cz['rate_a']:.1f}%) "
        f"vs Za={cz['hits_b']}/{cz['n_b']} ({100*cz['rate_b']:.1f}%) (z={cz['z_score']:+.2f}, p_h={cz['p_holm']:.4f})"
    )
    lines.append(
        f"  [{bh['verdict']:<10}] Body vs L0-Header -> Crete LB   : Body={bh['hits_a']}/{bh['n_a']} ({100*bh['rate_a']:.1f}%) "
        f"vs Header={bh['hits_b']}/{bh['n_b']} ({100*bh['rate_b']:.1f}%) (z={bh['z_score']:+.2f}, p_h={bh['p_holm']:.4f})"
    )
    lines.append(
        f"  [{ms['verdict']:<10}] Multi-Site vs Single-Site LA->LB: Multi={ms['hits_a']}/{ms['n_a']} ({100*ms['rate_a']:.1f}%) "
        f"vs Single={ms['hits_b']}/{ms['n_b']} ({100*ms['rate_b']:.1f}%) (z={ms['z_score']:+.2f}, p_h={ms['p_holm']:.4f})"
    )
    lines.append(
        f"  [{l0['verdict']:<10}] Cross-Script L0-Rate Spearman   : n={l0['n_shared_3p_tablet_words']} | "
        f"rho={l0['observed_rho']:+.4f} vs null {l0['null_mean_rho']:+.4f} (z={l0['z_score']:+.2f}, p_h={l0['p_holm']:.4f})"
    )
    lines.append(
        f"  [{e2['verdict']:<10}] 2-Sign Ending Freq LA<->LB      : n={e2['n_2sign_endings_tested']} | "
        f"rho={e2['observed_rho']:+.4f} vs null {e2['null_mean_rho']:+.4f} (z={e2['z_score']:+.2f}, p_h={e2['p_holm']:.4f})"
    )

    lines.extend(["", "4. PILLAR 4: AUDITABLE MATCH LEDGER (ZERO FABRICATED GLOSSES)", "-" * 96])
    lines.append(f"  Exact len>=3 Matches ({len(p4['exact_len3p_matches'])} total; showing len>=4 + top Crete-Only/Shared):")
    for m in p4["exact_len3p_matches"][:25]:
        lines.append(
            f"    {m['word']:<16} ({m['n_signs']}s) | {m['lb_region']:<18} | LA={m['la_sites'][:2]} {m['la_supports']} | LB={m['lb_sites']}"
        )
    lines.append("  Top Hellenized Stem-Extension Candidates (LA 3+ -> LB 4+):")
    for s in p4["stem_extension_candidates"][:10]:
        ex_str = ", ".join(f"{e['lb_word']}[{e['lb_region']}]" for e in s["lb_extended_forms"][:3])
        lines.append(f"    {s['la_word']:<14} ({s['la_sites'][:2]}) -> {ex_str}")
    lines.append("  Top Final-Vowel Adaptation Candidates (LA 3+ <-> LB 3+ same final C-row):")
    for f in p4["final_vowel_candidates"][:10]:
        ex_str = ", ".join(f"{e['lb_word']}({e['swap']})[{e['lb_region']}]" for e in f["lb_vowel_adapted_forms"][:3])
        lines.append(f"    {f['la_word']:<14} ({f['la_sites'][:2]}) <-> {ex_str}")
    lines.append("  Flagship Linear A Words in Linear B:")
    for fw in p4["flagship_la_word_audit"]:
        if fw["exact_in_lb"] or fw["lb_stem_extensions"] or fw["lb_final_vowel_matches"]:
            lines.append(
                f"    {fw['word']:<16} | exact={fw['exact_in_lb']} ({fw['lb_region']}, n={fw['lb_count']}) "
                f"| ext={fw['lb_stem_extensions']} | fv={fw['lb_final_vowel_matches']}"
            )
    lines.append("")
    lines.append("=" * 96)
    return "\n".join(lines) + "\n"
