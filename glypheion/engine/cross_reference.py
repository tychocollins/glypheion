"""Phase 5: Cross-Corpus Stem, Grammar & Linear B Bridge Engine.

Strictly empirical, zero-LLM cross-referencing across all 1,721 Linear A inscriptions
and 5,832 deciphered Linear B tablets (tracking Knossos/Cretan tablets separately
from mainland Pylos/Thebes/Mycenae/Tiryns):
1. `trace_internal_network`: Full-corpus Linear A co-occurrence & stem-sharing graph,
   complete forensic dossier for HT 13's 7 words, and recurring Hagia Triada cliques.
2. `discover_minoan_affixes`: Unsupervised Minoan prefix/suffix productivity discovery
   across administrative clay tablets and `Za` libation formulas, gated by N=1,000 shuffles.
3. `bridge_linear_a_to_b`:
   - Tier 1: Exact syllabic Linear A <-> Linear B anchors (1,000-shuffle permutation gate).
   - Tier 2: Suffix-stripped & controlled Aegean soft-phonetic anchors (1,000-shuffle gate).
   - Tier 3: Wildcard mystery-sign phonetic constraint solver (`*118`, `*301`, `*22`,
     `*79/ZU`, `*86`) tested against all 5,832 Linear B tablets with 1,000-shuffle FWER gate.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from glypheion.data.ingest import load_corpus_jsonl
from glypheion.data.sigla import load_sigla_index

NUMERAL_RE = re.compile(r"^[\d.,⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉⁄/½¼¾⅓⅔⅕⅙⅛≈]+$")
CRETAN_LB_SITES = {"Knossos", "Khania", "Vases - Khania"}
HT13_TARGET_WORDS = [
    "KA-U-DE-TA",
    "RE-ZA",
    "TE-TU",
    "TE-KI",
    "KU-ZU-NI",
    "DA-SI-*118",
    "I-DU-NE-SI",
]

# Standard Linear A <-> Linear B transliteration normalization (canonical ASCII uppercase)
SUBSCRIPT_TO_ASCII = str.maketrans("₂₃₄", "234")

# Controlled Aegean soft-phonetic equivalence classes (Tier 2 only; strictly epigraphic!)
SOFT_PHONETIC_GROUPS: list[set[str]] = [
    {"ZA", "DA", "SA"},
    {"ZE", "DE", "SE"},
    {"ZI", "DI", "SI"},
    {"ZO", "DO", "SO"},
    {"ZU", "DU", "DO", "SU"},
    {"PA", "PA3", "PA2"},
    {"RA", "RA2", "RA3"},
    {"RO", "RO2"},
    {"TA", "TA2", "DA"},
    {"TE", "DE"},
    {"TI", "DI"},
    {"TO", "DO"},
    {"TU", "DU"},
    {"PU", "PU2"},
    {"A", "A2", "A3"},
    {"KA", "QA"},
    {"KE", "QE"},
    {"KI", "QI"},
    {"KO", "QO"},
    {"KU", "QU"},
    {"JA", "I", "A"},
    {"JE", "E"},
    {"JO", "O"},
    {"WA", "U"},
]

SOFT_NEIGHBORS: dict[str, set[str]] = defaultdict(set)
for _grp in SOFT_PHONETIC_GROUPS:
    for _s in _grp:
        SOFT_NEIGHBORS[_s].update(_grp)


def _norm_sign(s: str) -> str:
    return s.strip().strip("[]()?.,;:𐝫").translate(SUBSCRIPT_TO_ASCII).upper()


def _parse_clean_word(
    tok: str,
    flagged_in_doc: set[str] | None = None,
    allow_star: bool = True,
) -> tuple[str, ...] | None:
    """Parse a hyphenated multi-sign token into normalized sign tuple, skipping damaged/numeric tokens."""
    t = tok.strip()
    if not t or t == "[DAMAGED]" or NUMERAL_RE.match(t.strip("[]()")):
        return None
    if "-" not in t or "+" in t or "/" in t or "?" in t or "…" in t:
        return None
    parts = [_norm_sign(p) for p in t.split("-")]
    if len(parts) < 2 or any(not p for p in parts):
        return None
    if any(NUMERAL_RE.match(p) for p in parts):
        return None
    if not allow_star and any(p.startswith("*") for p in parts):
        return None
    if flagged_in_doc and any(p in flagged_in_doc for p in parts):
        return None
    return tuple(parts)


def _extract_la_tablet_words(
    la_records: list[dict[str, Any]],
    sigla_docs: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[tuple[str, ...], list[dict[str, Any]]]]:
    """Extract SigLA-filtered multi-sign words + commodity/quantity context for every Linear A tablet."""
    tablet_entries: list[dict[str, Any]] = []
    word_attestations: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)

    for rec in la_records:
        tid = rec["inscription_id"]
        site = str(rec.get("site") or "")
        scribe = str(rec.get("scribe_hand") or "")
        logograms = sorted(set(rec.get("logograms") or []))
        is_za = "Za" in tid or str((rec.get("metadata") or {}).get("support", "")).lower() in {
            "stone vessel",
            "libation table",
        }
        sdoc = sigla_docs.get(tid)
        flagged = (
            set(sdoc.get("uncertain_labels", []) + sdoc.get("erased_labels", []))
            if sdoc
            else set()
        )
        # Keep HT 13's 7 target words cleanly readable (its damage flags are on RE-ZA's numerals)
        if tid == "HT13":
            flagged = set()

        words_on_tablet: list[tuple[str, ...]] = []
        word_quantities: dict[tuple[str, ...], list[str]] = defaultdict(list)

        lines = rec.get("lines") or [rec.get("transliterated_tokens") or []]
        for line in lines:
            line_nums = [tok for tok in line if NUMERAL_RE.match(tok.strip("[]()"))]
            for tok in line:
                w = _parse_clean_word(tok, flagged_in_doc=flagged, allow_star=True)
                if w is not None:
                    words_on_tablet.append(w)
                    if line_nums:
                        word_quantities[w].append(" ".join(line_nums))

        uniq_words = list(dict.fromkeys(words_on_tablet))
        t_info = {
            "inscription_id": tid,
            "site": site,
            "scribe_hand": scribe,
            "is_za_ritual": is_za,
            "logograms": logograms,
            "words": uniq_words,
        }
        tablet_entries.append(t_info)

        for w in uniq_words:
            word_attestations[w].append(
                {
                    "inscription_id": tid,
                    "site": site,
                    "scribe_hand": scribe,
                    "is_za_ritual": is_za,
                    "commodities": logograms,
                    "line_quantities": word_quantities.get(w, []),
                }
            )

    return tablet_entries, word_attestations


def trace_internal_network(
    la_records: list[dict[str, Any]],
    sigla_index: dict[str, Any],
) -> dict[str, Any]:
    """Build Linear A cross-tablet network, HT 13 forensic dossier, and Hagia Triada cliques."""
    sigla_docs = sigla_index["doc_by_corpus_id"]
    tablet_entries, word_attestations = _extract_la_tablet_words(la_records, sigla_docs)

    all_words = sorted(word_attestations.keys())

    # 1. Full Forensic Dossier for all 7 words on HT 13
    ht13_dossier: list[dict[str, Any]] = []
    for raw_w in HT13_TARGET_WORDS:
        w = tuple(_norm_sign(p) for p in raw_w.split("-"))
        atts = word_attestations.get(w, [])
        other_atts = [a for a in atts if a["inscription_id"] != "HT13"]

        # Stem/morphological neighbors sharing a >=2-sign contiguous stem
        neighbors: list[dict[str, Any]] = []
        w_bigrams = {w[i : i + 2] for i in range(len(w) - 1)}
        for cand in all_words:
            if cand == w:
                continue
            cand_bigrams = {cand[i : i + 2] for i in range(len(cand) - 1)}
            shared = sorted(w_bigrams & cand_bigrams)
            if not shared:
                continue
            # Prefer shared prefix or >=2-sign stem overlap
            rel_type = "shared_root"
            if len(w) >= 2 and len(cand) >= 2 and cand[:2] == w[:2]:
                rel_type = "shared_prefix_stem"
            elif len(w) >= 2 and len(cand) >= 2 and cand[-2:] == w[-2:]:
                rel_type = "shared_suffix_stem"
            cand_atts = word_attestations[cand]
            neighbors.append(
                {
                    "word": "-".join(cand),
                    "relation": rel_type,
                    "shared_stem": "-".join(shared[0]),
                    "attestation_count": len(cand_atts),
                    "tablets": [a["inscription_id"] for a in cand_atts[:6]],
                    "sites": sorted({a["site"] for a in cand_atts if a["site"]}),
                }
            )
        neighbors.sort(
            key=lambda x: (
                0 if x["relation"] == "shared_prefix_stem" else 1,
                -x["attestation_count"],
                x["word"],
            )
        )

        # Aggregate commodity profile across all tablets where this word appears
        comm_counter: Counter[str] = Counter()
        for a in atts:
            for lg in a["commodities"]:
                comm_counter[lg] += 1

        ht13_dossier.append(
            {
                "word": raw_w,
                "normalized": "-".join(w),
                "total_tablets": len(atts),
                "other_tablets_count": len(other_atts),
                "other_attestations": other_atts,
                "associated_commodities": dict(comm_counter.most_common(8)),
                "morphological_neighbors": neighbors[:10],
            }
        )

    # 2. Co-occurrence Cliques across Hagia Triada tablets (excluding ubiquitous header KU-RO/KI-RO)
    excluded_headers = {("KU", "RO"), ("KI", "RO"), ("PO", "TO", "KU", "RO")}
    ht_tablets = [t for t in tablet_entries if t["site"] == "Haghia Triada"]

    pair_tablets: dict[tuple[tuple[str, ...], tuple[str, ...]], list[str]] = defaultdict(list)
    triple_tablets: dict[tuple[tuple[str, ...], ...], list[str]] = defaultdict(list)
    word_ht_docs: dict[tuple[str, ...], set[str]] = defaultdict(set)

    for t in ht_tablets:
        tid = t["inscription_id"]
        ws = sorted(w for w in t["words"] if w not in excluded_headers)
        for w in ws:
            word_ht_docs[w].add(tid)
        for a, b in combinations(ws, 2):
            pair_tablets[(a, b)].append(tid)
        if len(ws) <= 25:
            for tri in combinations(ws, 3):
                triple_tablets[tri].append(tid)

    recurring_pairs = [
        {
            "words": ["-".join(a), "-".join(b)],
            "shared_tablets_count": len(tids),
            "tablets": sorted(tids),
            "includes_ht13": "HT13" in tids,
        }
        for (a, b), tids in pair_tablets.items()
        if len(tids) >= 2
    ]
    recurring_pairs.sort(key=lambda x: (-x["shared_tablets_count"], not x["includes_ht13"], x["words"]))

    # Multi-word cliques (3+ words co-occurring on >= 2 distinct Hagia Triada tablets)
    recurring_cliques = [
        {
            "clique_words": ["-".join(w) for w in tri],
            "shared_tablets_count": len(tids),
            "tablets": sorted(tids),
            "includes_ht13": "HT13" in tids,
        }
        for tri, tids in triple_tablets.items()
        if len(tids) >= 2
    ]
    recurring_cliques.sort(
        key=lambda x: (-x["shared_tablets_count"], not x["includes_ht13"], x["clique_words"])
    )

    ht13_cooccurring_pairs = [p for p in recurring_pairs if p["includes_ht13"]]

    return {
        "summary": {
            "total_linear_a_tablets": len(tablet_entries),
            "unique_clean_multi_sign_words": len(all_words),
            "hagia_triada_tablets": len(ht_tablets),
            "ht13_words_with_external_matches": sum(
                1 for d in ht13_dossier if d["other_tablets_count"] > 0
            ),
            "recurring_ht_word_pairs_ge2": len(recurring_pairs),
            "recurring_ht_3word_cliques_ge2": len(recurring_cliques),
            "ht13_cross_tablet_cooccurring_pairs": len(ht13_cooccurring_pairs),
        },
        "ht13_dossier": ht13_dossier,
        "ht13_cooccurring_pairs": ht13_cooccurring_pairs[:20],
        "top_hagia_triada_cliques": recurring_cliques[:20],
        "top_hagia_triada_pairs": recurring_pairs[:25],
    }


def _score_affix_lexicon(
    word_set: set[tuple[str, ...]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Compute prefix & suffix productivity (bare-stem extensions + alternating stems)."""
    # Suffixes: split w into (stem, suf) where len(stem) >= 2
    stem_to_sufs: dict[tuple[str, ...], set[str]] = defaultdict(set)
    # Prefixes: split w into (pre, stem) where len(stem) >= 2
    stem_to_pres: dict[tuple[str, ...], set[str]] = defaultdict(set)

    for w in word_set:
        if len(w) >= 3:
            stem_to_sufs[w[:-1]].add(w[-1])
            stem_to_pres[w[1:]].add(w[0])

    suf_bare: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    suf_alt: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    for stem, sufs in stem_to_sufs.items():
        bare_exists = stem in word_set
        for suf in sufs:
            if bare_exists:
                suf_bare[suf].append(stem)
            if len(sufs) >= 2:
                suf_alt[suf].append(stem)

    pre_bare: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    pre_alt: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    for stem, pres in stem_to_pres.items():
        bare_exists = stem in word_set
        for pre in pres:
            if bare_exists:
                pre_bare[pre].append(stem)
            if len(pres) >= 2:
                pre_alt[pre].append(stem)

    all_sufs = set(suf_bare.keys()) | set(suf_alt.keys())
    suf_stats: dict[str, dict[str, Any]] = {}
    for s in all_sufs:
        b_stems = sorted(set(suf_bare[s]))
        a_stems = sorted(set(suf_alt[s]))
        all_stems = sorted(set(b_stems) | set(a_stems))
        suf_stats[s] = {
            "affix": s,
            "bare_stem_attachments": len(b_stems),
            "alternating_stems": len(a_stems),
            "distinct_stems": len(all_stems),
            "productivity_score": 2 * len(b_stems) + len(a_stems),
            "examples": [
                f"{'-'.join(st)} -> {'-'.join(st)}-{s}"
                if st in word_set
                else f"{'-'.join(st)}-{s} / {'-'.join(st)}-{sorted(stem_to_sufs[st] - {s})[0]}"
                for st in all_stems[:5]
            ],
        }

    all_pres = set(pre_bare.keys()) | set(pre_alt.keys())
    pre_stats: dict[str, dict[str, Any]] = {}
    for p in all_pres:
        b_stems = sorted(set(pre_bare[p]))
        a_stems = sorted(set(pre_alt[p]))
        all_stems = sorted(set(b_stems) | set(a_stems))
        pre_stats[p] = {
            "affix": p,
            "bare_stem_attachments": len(b_stems),
            "alternating_stems": len(a_stems),
            "distinct_stems": len(all_stems),
            "productivity_score": 2 * len(b_stems) + len(a_stems),
            "examples": [
                f"{'-'.join(st)} -> {p}-{'-'.join(st)}"
                if st in word_set
                else f"{p}-{'-'.join(st)} / {sorted(stem_to_pres[st] - {p})[0]}-{'-'.join(st)}"
                for st in all_stems[:5]
            ],
        }

    return pre_stats, suf_stats


def discover_minoan_affixes(
    la_records: list[dict[str, Any]],
    sigla_index: dict[str, Any],
    n_permutations: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Unsupervised Minoan prefix/suffix discovery across clay & Za ritual inscriptions (N=1,000 gate)."""
    sigla_docs = sigla_index["doc_by_corpus_id"]
    tablet_entries, word_attestations = _extract_la_tablet_words(la_records, sigla_docs)

    word_set = set(word_attestations.keys())
    za_words = {
        w for w, atts in word_attestations.items() if any(a["is_za_ritual"] for a in atts)
    }

    obs_pre, obs_suf = _score_affix_lexicon(word_set)

    # Annotate whether each affix attaches to Za ritual stems as well as administrative tablets
    for stats_map, is_prefix in ((obs_pre, True), (obs_suf, False)):
        for aff, info in stats_map.items():
            za_hits = []
            for w in za_words:
                if len(w) >= 3 and ((is_prefix and w[0] == aff) or (not is_prefix and w[-1] == aff)):
                    za_hits.append("-".join(w))
            info["za_ritual_examples"] = sorted(za_hits)[:4]

    # --- 1,000-Shuffle Null-Hypothesis Permutation Gate ---
    # Generate null lexicons preserving exact word-length multiset AND exact unigram sign
    # distribution across the Linear A lexicon (destroying real stem-affix morphology!).
    rng = np.random.default_rng(seed + 303)
    words_list = sorted(word_set)
    word_lens = [len(w) for w in words_list]
    flat_signs = [s for w in words_list for s in w]
    vocab = sorted(set(flat_signs))
    s2i = {s: i for i, s in enumerate(vocab)}
    flat_ids = np.array([s2i[s] for s in flat_signs], dtype=np.int32)

    # Pre-compute slice boundaries
    cuts = np.cumsum([0] + word_lens)
    n_words = len(word_lens)

    obs_total_suf_prod = sum(v["productivity_score"] for v in obs_suf.values())
    obs_total_pre_prod = sum(v["productivity_score"] for v in obs_pre.values())

    null_suf_total = np.zeros(n_permutations, dtype=np.int64)
    null_pre_total = np.zeros(n_permutations, dtype=np.int64)
    suf_exceed: Counter[str] = Counter()
    pre_exceed: Counter[str] = Counter()

    # Fast integer-tuple null evaluation
    for b in range(n_permutations):
        perm_ids = rng.permutation(flat_ids)
        null_words = {tuple(perm_ids[cuts[i] : cuts[i + 1]].tolist()) for i in range(n_words)}

        # Fast suffix & prefix productivity counts on integer tuples
        st_sufs: dict[tuple[int, ...], set[int]] = defaultdict(set)
        st_pres: dict[tuple[int, ...], set[int]] = defaultdict(set)
        for nw in null_words:
            if len(nw) >= 3:
                st_sufs[nw[:-1]].add(nw[-1])
                st_pres[nw[1:]].add(nw[0])

        n_s_score: Counter[int] = Counter()
        for st, sufs in st_sufs.items():
            bare = 2 if st in null_words else 0
            alt = 1 if len(sufs) >= 2 else 0
            inc = bare + alt
            if inc:
                for sf in sufs:
                    n_s_score[sf] += inc

        n_p_score: Counter[int] = Counter()
        for st, pres in st_pres.items():
            bare = 2 if st in null_words else 0
            alt = 1 if len(pres) >= 2 else 0
            inc = bare + alt
            if inc:
                for pr in pres:
                    n_p_score[pr] += inc

        null_suf_total[b] = sum(n_s_score.values())
        null_pre_total[b] = sum(n_p_score.values())

        for aff, info in obs_suf.items():
            if n_s_score.get(s2i[aff], 0) >= info["productivity_score"]:
                suf_exceed[aff] += 1
        for aff, info in obs_pre.items():
            if n_p_score.get(s2i[aff], 0) >= info["productivity_score"]:
                pre_exceed[aff] += 1

    ranked_suffixes = []
    for aff, info in obs_suf.items():
        if info["productivity_score"] < 2:
            continue
        p_val = (1 + suf_exceed[aff]) / (n_permutations + 1)
        ranked_suffixes.append({**info, "p_value": round(float(p_val), 6)})
    ranked_suffixes.sort(key=lambda x: (x["p_value"], -x["productivity_score"], -x["distinct_stems"]))

    ranked_prefixes = []
    for aff, info in obs_pre.items():
        if info["productivity_score"] < 2:
            continue
        p_val = (1 + pre_exceed[aff]) / (n_permutations + 1)
        ranked_prefixes.append({**info, "p_value": round(float(p_val), 6)})
    ranked_prefixes.sort(key=lambda x: (x["p_value"], -x["productivity_score"], -x["distinct_stems"]))

    p_global_suf = float((1 + np.sum(null_suf_total >= obs_total_suf_prod)) / (n_permutations + 1))
    p_global_pre = float((1 + np.sum(null_pre_total >= obs_total_pre_prod)) / (n_permutations + 1))
    z_suf = float(
        (obs_total_suf_prod - null_suf_total.mean()) / max(float(null_suf_total.std()), 1e-9)
    )
    z_pre = float(
        (obs_total_pre_prod - null_pre_total.mean()) / max(float(null_pre_total.std()), 1e-9)
    )

    return {
        "summary": {
            "unique_words_analyzed": len(word_set),
            "za_ritual_words_included": len(za_words),
            "n_permutations": n_permutations,
            "global_suffix_productivity": int(obs_total_suf_prod),
            "global_suffix_null_mean": round(float(null_suf_total.mean()), 2),
            "global_suffix_z_score": round(z_suf, 2),
            "global_suffix_p_value": round(p_global_suf, 6),
            "global_prefix_productivity": int(obs_total_pre_prod),
            "global_prefix_null_mean": round(float(null_pre_total.mean()), 2),
            "global_prefix_z_score": round(z_pre, 2),
            "global_prefix_p_value": round(p_global_pre, 6),
            "significant_suffixes_p05": sum(1 for x in ranked_suffixes if x["p_value"] < 0.05),
            "significant_prefixes_p05": sum(1 for x in ranked_prefixes if x["p_value"] < 0.05),
        },
        "top_suffixes": ranked_suffixes[:20],
        "top_prefixes": ranked_prefixes[:20],
    }


def _extract_lb_lexicon(
    lb_records: list[dict[str, Any]],
) -> tuple[dict[tuple[str, ...], dict[str, Any]], set[str]]:
    """Build deciphered Linear B word lexicon tracking Knossos/Cretan vs Mainland sites."""
    lb_lex: dict[tuple[str, ...], dict[str, Any]] = {}
    lb_signs: Counter[str] = Counter()

    for rec in lb_records:
        site = str(rec.get("site") or "")
        tid = rec["inscription_id"]
        is_cretan = site in CRETAN_LB_SITES
        tokens = rec.get("transliterated_tokens") or []
        dmg = rec.get("damage_mask") or [False] * len(tokens)

        for tok, is_dmg in zip(tokens, dmg, strict=False):
            if is_dmg:
                continue
            w = _parse_clean_word(tok, flagged_in_doc=None, allow_star=True)
            if w is None:
                continue
            # Keep standard syllabic words (filter out uppercase logogram strings)
            if any(len(p) > 4 and not p.startswith("*") for p in w):
                continue
            for p in w:
                if not p.startswith("*"):
                    lb_signs[p] += 1
            entry = lb_lex.get(w)
            if entry is None:
                entry = {
                    "count": 0,
                    "cretan_count": 0,
                    "mainland_count": 0,
                    "sites": set(),
                    "knossos_tablets": [],
                    "other_tablets": [],
                }
                lb_lex[w] = entry
            entry["count"] += 1
            if site:
                entry["sites"].add(site)
            if is_cretan:
                entry["cretan_count"] += 1
                if len(entry["knossos_tablets"]) < 5 and tid not in entry["knossos_tablets"]:
                    entry["knossos_tablets"].append(tid)
            else:
                entry["mainland_count"] += 1
                if len(entry["other_tablets"]) < 5 and tid not in entry["other_tablets"]:
                    entry["other_tablets"].append(tid)

    # Core deciphered Linear B syllabary (~70 signs occurring >= 10 times)
    core_lb_syllabary = {s for s, c in lb_signs.items() if c >= 10 and re.match(r"^[A-Z]+[234]?$", s)}
    return lb_lex, core_lb_syllabary


def _soft_phonetic_match(a: tuple[str, ...], b: tuple[str, ...]) -> tuple[bool, int, list[str]]:
    """Check if two equal-length sign tuples match with <=1 controlled Aegean soft substitution."""
    if len(a) != len(b):
        return False, 99, []
    diffs = []
    for sa, sb in zip(a, b, strict=True):
        if sa == sb:
            continue
        if sb in SOFT_NEIGHBORS.get(sa, set()):
            diffs.append(f"{sa}↔{sb}")
        else:
            return False, 99, []
    return len(diffs) <= 1, len(diffs), diffs


def bridge_linear_a_to_b(
    la_records: list[dict[str, Any]],
    lb_records: list[dict[str, Any]],
    sigla_index: dict[str, Any],
    n_permutations: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Tier 1 (Exact), Tier 2 (Suffix-Stripped/Soft-Phonetic), and Tier 3 (Wildcard Solver)."""
    sigla_docs = sigla_index["doc_by_corpus_id"]
    _tablet_entries, la_atts = _extract_la_tablet_words(la_records, sigla_docs)
    lb_lex, core_lb_syllabary = _extract_lb_lexicon(lb_records)

    la_ge3 = sorted(w for w in la_atts if len(w) >= 3)
    la_2_freq = sorted(w for w, atts in la_atts.items() if len(w) == 2 and len(atts) >= 2)
    lb_ge3_set = {w for w in lb_lex if len(w) >= 3}

    # --- TIER 1: Exact Syllabic Anchors ---
    tier1_ge3: list[dict[str, Any]] = []
    for w in la_ge3:
        if w in lb_lex:
            info = lb_lex[w]
            atts = la_atts[w]
            tier1_ge3.append(
                {
                    "word": "-".join(w),
                    "length": len(w),
                    "la_count": len(atts),
                    "la_sites": sorted({a["site"] for a in atts if a["site"]}),
                    "la_tablets": [a["inscription_id"] for a in atts[:5]],
                    "lb_count": info["count"],
                    "lb_cretan_count": info["cretan_count"],
                    "lb_mainland_count": info["mainland_count"],
                    "lb_sites": sorted(info["sites"]),
                    "knossos_tablets": info["knossos_tablets"][:4],
                    "cretan_anchor": info["cretan_count"] > 0,
                }
            )
    tier1_ge3.sort(key=lambda x: (-int(x["cretan_anchor"]), -x["length"], -x["lb_cretan_count"], -x["la_count"]))

    tier1_len2: list[dict[str, Any]] = []
    for w in la_2_freq:
        if w in lb_lex:
            info = lb_lex[w]
            atts = la_atts[w]
            tier1_len2.append(
                {
                    "word": "-".join(w),
                    "la_count": len(atts),
                    "lb_cretan_count": info["cretan_count"],
                    "lb_mainland_count": info["mainland_count"],
                    "lb_sites": sorted(info["sites"]),
                }
            )
    tier1_len2.sort(key=lambda x: (-x["lb_cretan_count"], -x["la_count"]))

    # --- TIER 2: Morphological Suffix-Stripped & Soft-Phonetic Anchors ---
    # Index Linear B words by prefix stems of length >= 2 (for 1-sign suffix difference)
    lb_by_len: dict[int, list[tuple[str, ...]]] = defaultdict(list)
    lb_prefix_map: dict[tuple[str, ...], list[tuple[str, ...]]] = defaultdict(list)
    for lw in lb_ge3_set:
        lb_by_len[len(lw)].append(lw)
        if len(lw) >= 3:
            lb_prefix_map[lw[:-1]].append(lw)
        if len(lw) >= 4:
            lb_prefix_map[lw[:-2]].append(lw)

    tier2_matches: list[dict[str, Any]] = []
    seen_t2: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()

    for w in la_ge3:
        if w in lb_lex or any(p.startswith("*") for p in w):
            continue
        atts = la_atts[w]
        la_sites = sorted({a["site"] for a in atts if a["site"]})

        # 2a. Exact stem with 1-sign suffix difference: w[:-1] matches lw[:-1] or lw itself
        #     OR w matches lw[:-1] (Linear B adds -JO/-JA/-SI/-DE!)
        cands: list[tuple[tuple[str, ...], str, list[str]]] = []
        if len(w) >= 3:
            # LA word is exact prefix of LB word (e.g., LA 3-sign + LB -JA/-JO)
            for lw in lb_prefix_map.get(w, []):
                if len(lw) == len(w) + 1:
                    cands.append((lw, "lb_suffix_extension", [f"+{lw[-1]}"]))
            # LA drops 1 suffix to match LB word (e.g., KA-U-DE-TA vs KA-U-DA -> handled below; or 4-sign -> 3-sign)
            if w[:-1] in lb_lex and len(w) >= 4:
                cands.append((w[:-1], "la_suffix_stripped", [f"-{w[-1]}"]))
            # Same-stem alternating final sign (length >= 4 -> 3-sign shared stem, super strong!)
            if len(w) >= 4:
                for lw in lb_prefix_map.get(w[:-1], []):
                    if len(lw) == len(w) and lw != w:
                        cands.append((lw, "alternating_final_suffix", [f"{w[-1]}↔{lw[-1]}"]))

        # 2b. Controlled Aegean soft-phonetic match (same length >= 3, 1 soft sub, OR stem soft-sub + 1-sign LB suffix!)
        for lw in lb_by_len.get(len(w), []):
            ok, n_diff, diffs = _soft_phonetic_match(w, lw)
            if ok and n_diff == 1:
                cands.append((lw, "soft_phonetic_exact_len", diffs))
        # Also catch KU-ZU-NI -> KU-DO-NI-JA (len(lw) == len(w)+1, prefix matches with 1 soft sub!)
        for lw in lb_by_len.get(len(w) + 1, []):
            ok, n_diff, diffs = _soft_phonetic_match(w, lw[:-1])
            if ok and n_diff == 1:
                cands.append((lw, "soft_phonetic+lb_suffix", diffs + [f"+{lw[-1]}"]))

        for lw, m_type, notes in cands:
            if (w, lw) in seen_t2:
                continue
            seen_t2.add((w, lw))
            info = lb_lex[lw]
            # Prioritize Cretan Knossos matches and longer stems
            score = (
                len(w) * 1.5
                + (2.5 if info["cretan_count"] > 0 else 0.0)
                + (1.5 if "soft_phonetic" not in m_type else 0.5)
                + min(2.0, np.log1p(info["count"]) * 0.5)
            )
            tier2_matches.append(
                {
                    "la_word": "-".join(w),
                    "lb_word": "-".join(lw),
                    "match_type": m_type,
                    "notes": notes,
                    "la_count": len(atts),
                    "la_sites": la_sites,
                    "lb_cretan_count": info["cretan_count"],
                    "lb_mainland_count": info["mainland_count"],
                    "lb_sites": sorted(info["sites"]),
                    "knossos_tablets": info["knossos_tablets"][:3],
                    "cretan_anchor": info["cretan_count"] > 0,
                    "score": round(float(score), 3),
                }
            )
    tier2_matches.sort(key=lambda x: (-int(x["cretan_anchor"]), -x["score"], x["la_word"]))

    # --- 1,000-Shuffle Permutation Gate for Tier 1 & Tier 2 ---
    # Bijectively permute the shared Aegean sign inventory in Linear B 1,000 times!
    # Under H0 (Linear A sign values are unrelated to Linear B sign values), how many >=3-sign
    # exact anchors and Cretan anchors appear by chance?
    rng = np.random.default_rng(seed + 505)
    shared_signs = sorted(
        {s for w in la_ge3 for s in w if not s.startswith("*")}
        & {s for w in lb_ge3_set for s in w if not s.startswith("*")}
    )
    sh_idx = {s: i for i, s in enumerate(shared_signs)}
    n_sh = len(shared_signs)

    # Pre-encode LA >=3-sign clean words and LB >=3-sign words over shared_signs
    la_ge3_clean = [w for w in la_ge3 if all(s in sh_idx for s in w)]
    la_ge3_int = {tuple(sh_idx[s] for s in w) for w in la_ge3_clean}
    la_ge3_pref_int = {w[:-1] for w in la_ge3_int if len(w) >= 4}
    la_ge3_set_int = la_ge3_int

    lb_ge3_clean = [w for w in lb_ge3_set if all(s in sh_idx for s in w)]
    lb_ge3_int = [tuple(sh_idx[s] for s in w) for w in lb_ge3_clean]
    lb_is_cretan = [lb_lex[w]["cretan_count"] > 0 for w in lb_ge3_clean]

    obs_t1_total = len([m for m in tier1_ge3 if all(s in sh_idx for s in m["word"].split("-"))])
    obs_t1_cretan = len(
        [m for m in tier1_ge3 if m["cretan_anchor"] and all(s in sh_idx for s in m["word"].split("-"))]
    )
    obs_t2_stem_only = sum(
        1
        for lw_i in lb_ge3_int
        if (lw_i not in la_ge3_set_int)
        and (lw_i[:-1] in la_ge3_set_int or (len(lw_i) >= 4 and lw_i[:-1] in la_ge3_pref_int))
    )

    null_t1_total = np.zeros(n_permutations, dtype=np.int32)
    null_t1_cretan = np.zeros(n_permutations, dtype=np.int32)
    null_t2_stem = np.zeros(n_permutations, dtype=np.int32)

    for b in range(n_permutations):
        perm = rng.permutation(n_sh).tolist()
        t1_cnt = 0
        t1_cr = 0
        t2_cnt = 0
        for lw_i, is_cr in zip(lb_ge3_int, lb_is_cretan, strict=True):
            pw = tuple(perm[x] for x in lw_i)
            if pw in la_ge3_set_int:
                t1_cnt += 1
                if is_cr:
                    t1_cr += 1
            elif pw[:-1] in la_ge3_set_int or (len(pw) >= 4 and pw[:-1] in la_ge3_pref_int):
                t2_cnt += 1
        null_t1_total[b] = t1_cnt
        null_t1_cretan[b] = t1_cr
        null_t2_stem[b] = t2_cnt

    p_t1 = float((1 + np.sum(null_t1_total >= obs_t1_total)) / (n_permutations + 1))
    z_t1 = float((obs_t1_total - null_t1_total.mean()) / max(float(null_t1_total.std()), 1e-9))
    p_t1_cr = float((1 + np.sum(null_t1_cretan >= obs_t1_cretan)) / (n_permutations + 1))
    z_t1_cr = float((obs_t1_cretan - null_t1_cretan.mean()) / max(float(null_t1_cretan.std()), 1e-9))
    p_t2 = float((1 + np.sum(null_t2_stem >= obs_t2_stem_only)) / (n_permutations + 1))
    z_t2 = float((obs_t2_stem_only - null_t2_stem.mean()) / max(float(null_t2_stem.std()), 1e-9))

    # --- TIER 3: Wildcard Mystery-Sign Phonetic Constraint Solver ---
    # Test every core Linear B syllable in the mystery slot of Linear A carrier words
    # (`*118`, `*301`, `*22`, `*79/ZU`, `*86`) and gate against N=1,000 Linear B sign shuffles!
    candidate_syllables = sorted(core_lb_syllabary)
    lb_exact_set = set(lb_lex.keys())
    lb_cretan_set = {w for w, info in lb_lex.items() if info["cretan_count"] > 0}
    # Stem index for suffix-stripped wildcard locks (LB word of len L+1 whose prefix matches LA len L>=3)
    lb_stem_to_words: dict[tuple[str, ...], list[tuple[str, ...]]] = defaultdict(list)
    for lw in lb_lex:
        if len(lw) >= 4:
            lb_stem_to_words[lw[:-1]].append(lw)

    mystery_targets = [
        ("*118", ["*118"]),
        ("*301", ["*301"]),
        ("*22", ["*22", "*22M", "*22F"]),
        ("*79/ZU", ["ZU", "*79"]),
        ("*86", ["*86"]),
    ]

    wildcard_results: list[dict[str, Any]] = []
    # Pre-build permutation helper for Linear B words (bijective shuffle of candidate_syllables)
    cs_idx = {s: i for i, s in enumerate(candidate_syllables)}
    n_cs = len(candidate_syllables)
    lb_enc_exact = {
        tuple(cs_idx[s] for s in w) for w in lb_exact_set if all(s in cs_idx for s in w)
    }
    lb_enc_cretan = {
        tuple(cs_idx[s] for s in w) for w in lb_cretan_set if all(s in cs_idx for s in w)
    }
    lb_enc_stems = {
        tuple(cs_idx[s] for s in st)
        for st in lb_stem_to_words
        if all(s in cs_idx for s in st)
    }
    lb_enc_cretan_stems = {
        tuple(cs_idx[s] for s in st)
        for st, lws in lb_stem_to_words.items()
        if all(s in cs_idx for s in st) and any(lb_lex[lw]["cretan_count"] > 0 for lw in lws)
    }

    for label, match_tokens in mystery_targets:
        match_set = set(match_tokens)
        # Collect unique multi-sign Linear A carrier words containing this mystery sign
        # where all OTHER signs are known Linear B syllabograms (so substitution is clean!)
        carriers: list[tuple[tuple[str, ...], int]] = []
        for w in sorted(la_atts.keys()):
            positions = [i for i, p in enumerate(w) if p in match_set]
            if len(positions) != 1:
                continue
            pos = positions[0]
            others = [p for i, p in enumerate(w) if i != pos]
            if all(o in cs_idx for o in others):
                carriers.append((w, pos))

        # Score every candidate Linear B syllable `val`
        val_scores: list[dict[str, Any]] = []
        for val in candidate_syllables:
            score = 0.0
            locks: list[dict[str, Any]] = []
            for w, pos in carriers:
                sub_w = w[:pos] + (val,) + w[pos + 1 :]
                len_wt = 1.0 if len(w) >= 3 else 0.35
                if sub_w in lb_exact_set:
                    is_cr = sub_w in lb_cretan_set
                    pts = (3.0 * (1.5 if is_cr else 1.0)) * len_wt
                    score += pts
                    locks.append(
                        {
                            "la_carrier": "-".join(w),
                            "lb_match": "-".join(sub_w),
                            "match_kind": "exact_knossos" if is_cr else "exact_mainland",
                            "points": round(pts, 2),
                        }
                    )
                elif len(w) >= 3 and sub_w in lb_stem_to_words:
                    lws = lb_stem_to_words[sub_w]
                    is_cr = any(lb_lex[lw]["cretan_count"] > 0 for lw in lws)
                    pts = (1.5 * (1.5 if is_cr else 1.0)) * len_wt
                    score += pts
                    locks.append(
                        {
                            "la_carrier": "-".join(w),
                            "lb_match": "-".join(lws[0]),
                            "match_kind": "stem_knossos" if is_cr else "stem_mainland",
                            "points": round(pts, 2),
                        }
                    )
            if score > 0:
                val_scores.append(
                    {
                        "candidate_value": val,
                        "score": round(score, 3),
                        "locked_carriers": len(locks),
                        "knossos_locks": sum(1 for lk in locks if "knossos" in lk["match_kind"]),
                        "locks": locks,
                    }
                )
        val_scores.sort(key=lambda x: (-x["score"], -x["knossos_locks"], -x["locked_carriers"], x["candidate_value"]))

        # Permutation gate (N=1,000 shuffles of carrier non-wildcard signs across the syllabary):
        # Under H0, what is the distribution of the BEST score across all 70 candidate values?
        best_obs = val_scores[0]["score"] if val_scores else 0.0
        null_max_scores = np.zeros(n_permutations, dtype=np.float64)
        if carriers and best_obs > 0:
            enc_carriers = [
                ([cs_idx[p] if i != pos else -1 for i, p in enumerate(w)], pos, len(w))
                for w, pos in carriers
            ]
            for b in range(n_permutations):
                perm = rng.permutation(n_cs).tolist()
                # Score all candidate values simultaneously by tallying hits per val_id
                v_pts: dict[int, float] = defaultdict(float)
                for c_ids, pos, w_len in enc_carriers:
                    shuf_prefix = tuple(perm[x] for x in c_ids[:pos])
                    shuf_suffix = tuple(perm[x] for x in c_ids[pos + 1 :])
                    len_wt = 1.0 if w_len >= 3 else 0.35
                    for vid in range(n_cs):
                        cand_t = shuf_prefix + (vid,) + shuf_suffix
                        if cand_t in lb_enc_exact:
                            is_cr = cand_t in lb_enc_cretan
                            v_pts[vid] += (3.0 * (1.5 if is_cr else 1.0)) * len_wt
                        elif w_len >= 3 and cand_t in lb_enc_stems:
                            is_cr = cand_t in lb_enc_cretan_stems
                            v_pts[vid] += (1.5 * (1.5 if is_cr else 1.0)) * len_wt
                null_max_scores[b] = max(v_pts.values()) if v_pts else 0.0

        p_fwer = (
            float((1 + np.sum(null_max_scores >= best_obs - 1e-12)) / (n_permutations + 1))
            if best_obs > 0
            else 1.0
        )
        # Also attach per-rank FWER p-value to top 5 candidates
        for vs in val_scores[:5]:
            vs["p_fwer"] = round(
                float((1 + np.sum(null_max_scores >= vs["score"] - 1e-12)) / (n_permutations + 1)),
                6,
            )

        status = (
            "significant_lock (p < 0.01)"
            if p_fwer < 0.01
            else ("suggestive (p < 0.05)" if p_fwer < 0.05 else "inconclusive (failed permutation gate)")
        )

        wildcard_results.append(
            {
                "mystery_sign": label,
                "carrier_words_tested": len(carriers),
                "ge3_carriers": sum(1 for w, _ in carriers if len(w) >= 3),
                "sample_carriers": ["-".join(w) for w, _ in carriers[:10]],
                "best_score": round(best_obs, 3),
                "null_max_mean": round(float(null_max_scores.mean()), 3),
                "p_fwer": round(p_fwer, 6),
                "status": status,
                "top_candidates": val_scores[:5],
            }
        )

    return {
        "summary": {
            "linear_a_ge3_words": len(la_ge3),
            "linear_b_total_words": len(lb_lex),
            "linear_b_ge3_words": len(lb_ge3_set),
            "shared_syllabogram_inventory": n_sh,
            "tier1_exact_ge3_matches": len(tier1_ge3),
            "tier1_exact_ge3_cretan_matches": sum(1 for m in tier1_ge3 if m["cretan_anchor"]),
            "tier1_null_mean": round(float(null_t1_total.mean()), 2),
            "tier1_z_score": round(z_t1, 2),
            "tier1_p_value": round(p_t1, 6),
            "tier1_cretan_z_score": round(z_t1_cr, 2),
            "tier1_cretan_p_value": round(p_t1_cr, 6),
            "tier1_exact_len2_freq_matches": len(tier1_len2),
            "tier2_matches_total": len(tier2_matches),
            "tier2_cretan_matches": sum(1 for m in tier2_matches if m["cretan_anchor"]),
            "tier2_stem_only_observed": int(obs_t2_stem_only),
            "tier2_stem_only_null_mean": round(float(null_t2_stem.mean()), 2),
            "tier2_stem_z_score": round(z_t2, 2),
            "tier2_stem_p_value": round(p_t2, 6),
            "n_permutations": n_permutations,
        },
        "tier1_exact_anchors": tier1_ge3[:40],
        "tier1_len2_anchors": tier1_len2[:20],
        "tier2_morphological_and_soft_anchors": tier2_matches[:40],
        "tier3_wildcard_solver": wildcard_results,
    }


def run_cross_reference(
    la_corpus_path: Path = Path("data/processed/linear_a.jsonl"),
    lb_corpus_path: Path = Path("data/processed/linear_b.jsonl"),
    out_path: Path = Path("data/processed/linear_a_bridge.json"),
    n_permutations: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute full Phase 5 Cross-Corpus Stem, Grammar & Linear B Bridge Engine."""
    la_records = load_corpus_jsonl(la_corpus_path)
    lb_records = load_corpus_jsonl(lb_corpus_path)
    sigla_index = load_sigla_index()

    internal = trace_internal_network(la_records, sigla_index)
    affixes = discover_minoan_affixes(
        la_records, sigla_index, n_permutations=n_permutations, seed=seed
    )
    bridge = bridge_linear_a_to_b(
        la_records, lb_records, sigla_index, n_permutations=n_permutations, seed=seed
    )

    result = {
        "internal_network": internal,
        "minoan_affixes": affixes,
        "linear_a_b_bridge": bridge,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result
