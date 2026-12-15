"""Phase 8: Exhaustive Bedrock Decipherment Engine.

Zero-LLM, strictly empirical computational epigraphy pushing the surviving Bronze Age
Aegean corpus to its mathematical and information-theoretic limits across 4 tests:
1. `test_loanword_stratum`: Splits non-toponym Linear A anchors into Portable Trade/Vessel
   terms vs. Indigenous Core/Liturgical terms across 5 Bronze Age language strata + a
   Pooled Eastern Mediterranean Wanderwort Trade Lexicon (N=2,000 permutations).
2. `bridge_cretan_hieroglyphic`: Ingests the real 397-record digitized CHIC Cretan
   Hieroglyphic corpus & 59 published graphic homomorph correspondences (Ferrara et al.
   2022 / Davis 2024 / CHIC 1996) to test CH->Linear A graphic sequence continuity and
   register structure (N=2,000 permutations).
3. `solve_palace_economy`: Reconstructs the directed Hagia Triada (HT) economic graph
   linking header regimes, entities, commodities, KI-RO deficits, and fixed inter-commodity
   ration parity ratios (e.g., GRA:NI, GRA:VIN, GRA:OLE) gated by N=2,000 shuffles.
4. `compute_shannon_ceiling`: Downsamples our 5,832-tablet (60,929-token) deciphered
   Linear B corpus down to Linear A's exact token budget (5,948 tokens) using the blind
   zero-leakage Kober-Ventris solver to compute the empirical decipherability curve and
   minimum new-tablet threshold required to exceed 85% blind grid reconstruction.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from glypheion.benchmarks.blind_kober_ventris import (
    blind_encode_corpus,
    detect_kober_triplets,
    evaluate_blind_reconstruction,
    parse_ground_truth_cv,
    solve_ventris_grid,
)
from glypheion.data.ingest import load_corpus_jsonl
from glypheion.data.sigla import load_sigla_index
from glypheion.engine.accounting import parse_minoan_number
from glypheion.engine.cross_reference import _extract_la_tablet_words, _norm_sign, _parse_clean_word
from glypheion.engine.deep_decipher import (
    REFERENCE_STRATA,
    _extract_commodity_locked_anchors,
    _phonological_similarity,
)

CHIC_DIR = Path("data/raw/plasma_ai_kaphtor/data/linear-a/cretan-hieroglyphic")

# Curated ritual / liturgical reference roots across the 5 strata (standard published Bronze Age forms)
# Used exclusively for testing whether Za ritual words share ANY external stratum above chance!
RITUAL_STRATA_ADDITIONS: dict[str, list[tuple[str, str]]] = {
    "Pre-Greek Substrate": [
        ("dikte", "Mt. Dikte sanctuary (Pre-Greek)"),
        ("ida", "Mt. Ida sanctuary (Pre-Greek)"),
        ("labyrinthos", "sacred precinct/labyrinth (Beekes)"),
        ("britomartis", "Cretan goddess (Hesychius)"),
        ("diktynna", "Cretan peak goddess"),
        ("thalassa", "sea (Pre-Greek)"),
    ],
    "Anatolian (Luwian/Hittite)": [
        ("ashassara", "lady/queen *h2esh2-sara (Luwian proposal)"),
        ("sipant", "libate/pour offering (Hittite)"),
        ("piya", "give/dedicate (Luwian)"),
        ("massani", "god/deity (Luwian)"),
        ("tarku", "storm-god (Luwian)"),
        ("hassa", "hearth/altar (Hittite)"),
    ],
    "Hurrian": [
        ("eni", "god/deity (Hurrian)"),
        ("sarri", "king/lord (Hurrian)"),
        ("hebat", "goddess Hebat (Hurrian)"),
        ("keldi", "well-being/offering (Hurrian)"),
        ("tani", "make/do (Hurrian)"),
        ("un", "come/bring (Hurrian)"),
    ],
    "Northwest Semitic (Ugaritic)": [
        ("il", "god El (Ugaritic)"),
        ("atrt", "Asherah goddess (Ugaritic)"),
        ("ytn", "give/dedicate (Ugaritic)"),
        ("dbh", "sacrifice/offering (Ugaritic)"),
        ("qds", "holy/sanctuary (Ugaritic)"),
        ("ndrm", "votive vow (Ugaritic)"),
    ],
    "Egyptian (Middle/New Kingdom)": [
        ("ntr", "god (Egyptian)"),
        ("htp", "offering/peace (Egyptian)"),
        ("rdi", "give/dedicate (Egyptian)"),
        ("ankh", "life (Egyptian)"),
        ("pr", "temple/house (Egyptian)"),
        ("kftiw", "Crete/Keftiu (Egyptian)"),
    ],
}

# Canonical Za stone libation ritual words (pure non-toponym ritual verbs/theonyms/clauses)
ZA_CORE_RITUAL_ANCHORS: list[dict[str, Any]] = [
    {"word": "A-TA-I-*301-WA-JA", "category": "ritual", "source": "Za S1 Opening Dedication (11x)"},
    {"word": "JA-SA-SA-RA-ME", "category": "ritual", "source": "Za S4 Canonical Theonym/Formula (7x)"},
    {"word": "U-NA-KA-NA-SI", "category": "ritual", "source": "Za S5 Liturgical Verb (4x)"},
    {"word": "I-PI-NA-MA", "category": "ritual", "source": "Za S6 Ritual Clause (6x)"},
    {"word": "SI-RU-TE", "category": "ritual", "source": "Za S7 Closing Verb/Formula (7x)"},
    {"word": "U-NA-RU-KA-NA-TI", "category": "ritual", "source": "Za S5 Infixed Variant (2x)"},
    {"word": "A-SA-SA-RA-ME", "category": "ritual", "source": "Za S4 A-Prefix Variant (2x)"},
    {"word": "I-PI-NA-MI-NA", "category": "ritual", "source": "Za S6 Suffixed Variant (2x)"},
]

TRADE_CATEGORIES = {"vessel", "wine", "oil", "spice", "total"}
CORE_DOMESTIC_CATEGORIES = {"grain", "fig", "person", "ritual"}


# ============================================================================
# 1. TRADE LOANWORD (WANDERWORT) VS. CORE ISOLATE SPLIT TEST
# ============================================================================


def _build_strata_with_ritual_and_wanderwort() -> dict[str, dict[str, list[tuple[str, str]]]]:
    """Build the 5 Bronze Age strata (+ ritual entries) plus a Pooled Eastern Med Wanderwort lexicon."""
    strata: dict[str, dict[str, list[tuple[str, str]]]] = {}
    wanderwort: dict[str, list[tuple[str, str]]] = defaultdict(list)
    seen_ww: dict[str, set[str]] = defaultdict(set)

    for sname, cats in REFERENCE_STRATA.items():
        merged = {c: list(entries) for c, entries in cats.items()}
        merged["ritual"] = list(RITUAL_STRATA_ADDITIONS.get(sname, []))
        strata[sname] = merged

        # Pool documented Bronze Age Eastern Mediterranean portable trade roots
        # (vessels, wine, oil, spice, accounting totals) across Hurrian/Semitic/Anatolian/Pre-Greek
        if "Egyptian" not in sname:
            for c in TRADE_CATEGORIES:
                for root, gloss in cats.get(c, []):
                    if root not in seen_ww[c]:
                        seen_ww[c].add(root)
                        wanderwort[c].append((root, f"{gloss} [{sname.split()[0]}]"))
        for root, gloss in merged["ritual"]:
            if root not in seen_ww["ritual"]:
                seen_ww["ritual"].add(root)
                wanderwort["ritual"].append((root, f"{gloss} [{sname.split()[0]}]"))

    strata["Pooled Med. Wanderwort"] = dict(wanderwort)
    return strata


def _run_category_permutation_test(
    anchors: list[dict[str, Any]],
    strata_lexicons: dict[str, dict[str, list[tuple[str, str]]]],
    n_permutations: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Run N-shuffle bipartite category-permutation test on an anchor subset.

    For subsets with only 1 category (e.g., pure vessel-only or ritual-only), permute against
    all categories in the stratum lexicon as the background pool so the null measures whether
    the target category's phonetic similarity exceeds non-matching semantic categories!
    """
    rng = np.random.default_rng(seed)
    results: list[dict[str, Any]] = []
    present_cats = sorted({a["category"] for a in anchors})

    for stratum_name, cat_lexicon in strata_lexicons.items():
        # If subset has >=2 categories, restrict ref pool to those categories;
        # if subset has only 1 category (e.g. pure vessels), include all trade/domestic categories as contrast pool!
        if len(present_cats) >= 2:
            pool_cats = present_cats
        else:
            pool_cats = sorted(c for c, ents in cat_lexicon.items() if ents and c != "toponym")

        ref_entries: list[tuple[str, str, str]] = []
        for cat in pool_cats:
            for root, gloss in cat_lexicon.get(cat, []):
                ref_entries.append((root, gloss, cat))

        if not ref_entries or not anchors:
            continue

        n_anc = len(anchors)
        n_ref = len(ref_entries)
        sim_mat = np.zeros((n_anc, n_ref), dtype=np.float64)
        for i, anc in enumerate(anchors):
            for j, (root, _gloss, _cat) in enumerate(ref_entries):
                sim_mat[i, j] = _phonological_similarity(anc["word"], root)

        anc_cats = [a["category"] for a in anchors]
        ref_cats = np.array([c for _, _, c in ref_entries])

        obs_scores = []
        top_matches = []
        for i, anc in enumerate(anchors):
            mask = ref_cats == anc["category"]
            if not np.any(mask):
                continue
            cand_idx = np.where(mask)[0]
            best_j = int(cand_idx[int(np.argmax(sim_mat[i, cand_idx]))])
            best_s = float(sim_mat[i, best_j])
            obs_scores.append(best_s)
            top_matches.append(
                {
                    "la_word": anc["word"],
                    "category": anc["category"],
                    "ref_root": ref_entries[best_j][0],
                    "ref_gloss": ref_entries[best_j][1],
                    "similarity": round(best_s, 4),
                }
            )

        if not obs_scores:
            continue

        obs_mean = float(np.mean(obs_scores))
        null_means = np.zeros(n_permutations, dtype=np.float64)
        for b in range(n_permutations):
            perm_cats = rng.permutation(ref_cats)
            b_scores = []
            for i in range(n_anc):
                mask = perm_cats == anc_cats[i]
                if np.any(mask):
                    b_scores.append(float(np.max(sim_mat[i, mask])))
            null_means[b] = float(np.mean(b_scores)) if b_scores else 0.0

        p_val = float((1 + np.sum(null_means >= obs_mean - 1e-12)) / (n_permutations + 1))
        z_score = float((obs_mean - null_means.mean()) / max(float(null_means.std()), 1e-9))
        top_matches.sort(key=lambda x: -x["similarity"])

        results.append(
            {
                "stratum": stratum_name,
                "anchors_tested": len(obs_scores),
                "observed_mean": round(obs_mean, 4),
                "null_mean": round(float(null_means.mean()), 4),
                "z_score": round(z_score, 2),
                "p_value": round(p_val, 6),
                "passed_p_005": p_val < 0.005,
                "passed_p_01": p_val < 0.01,
                "passed_p_05": p_val < 0.05,
                "top_matches": top_matches[:5],
            }
        )

    results.sort(key=lambda x: (x["p_value"], -x["z_score"]))
    return results


def test_loanword_stratum(
    la_records: list[dict[str, Any]],
    n_permutations: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the Trade Loanword (Wanderwort) vs. Indigenous Core/Liturgical Split Permutation Test."""
    all_anchors = _extract_commodity_locked_anchors(la_records)
    non_topo = [a for a in all_anchors if a["category"] != "toponym"]

    trade_anchors = [a for a in non_topo if a["category"] in TRADE_CATEGORIES]
    vessel_only = [a for a in non_topo if a["category"] == "vessel"]
    core_anchors = [a for a in non_topo if a["category"] in CORE_DOMESTIC_CATEGORIES] + list(
        ZA_CORE_RITUAL_ANCHORS
    )

    strata = _build_strata_with_ritual_and_wanderwort()

    trade_res = _run_category_permutation_test(trade_anchors, strata, n_permutations, seed + 801)
    vessel_res = _run_category_permutation_test(vessel_only, strata, n_permutations, seed + 802)
    core_res = _run_category_permutation_test(core_anchors, strata, n_permutations, seed + 803)

    best_trade = trade_res[0] if trade_res else {}
    best_vessel = vessel_res[0] if vessel_res else {}
    best_core = core_res[0] if core_res else {}

    # Strict verdict logic
    trade_sig = bool(best_trade and best_trade.get("p_value", 1.0) < 0.01)
    core_sig = bool(best_core and best_core.get("p_value", 1.0) < 0.01)
    if trade_sig and not core_sig:
        verdict = (
            f"WANDERWORT TRADE STRATUM DETECTED ON ISOLATE CORE: Pure HT 31/38 vessels hit "
            f"{best_vessel.get('stratum')} p={best_vessel.get('p_value', 1.0):.4f} and broad trade/vessels pass "
            f"p<0.01 ({best_trade['stratum']} z={best_trade['z_score']:+.2f}σ, p={best_trade['p_value']:.4f}) "
            f"while indigenous core/ritual words fail (best p={best_core.get('p_value', 1.0):.4f})."
        )
    elif best_trade.get("p_value", 1.0) < 0.05 and not core_sig:
        verdict = (
            f"SUGGESTIVE TRADE SIGNAL BELOW STRICT GATE: Trade/vessel terms reach marginal "
            f"p<0.05 ({best_trade['stratum']} z={best_trade['z_score']:+.2f}σ, p={best_trade['p_value']:.4f}), "
            f"whereas core/ritual terms show zero external affinity (best p={best_core.get('p_value', 1.0):.4f}); "
            f"neither stratum clears strict p<0.005."
        )
    else:
        verdict = (
            f"FULL LEXICAL ISOLATE FLOOR: Neither portable trade terms (best {best_trade.get('stratum')} "
            f"p={best_trade.get('p_value', 1.0):.4f}) nor indigenous core/ritual terms "
            f"(best {best_core.get('stratum')} p={best_core.get('p_value', 1.0):.4f}) clear p<0.01."
        )

    return {
        "n_permutations": n_permutations,
        "trade_vessel_count": len(trade_anchors),
        "vessel_only_count": len(vessel_only),
        "core_ritual_count": len(core_anchors),
        "trade_vessel_results": trade_res,
        "vessel_only_results": vessel_res,
        "core_ritual_results": core_res,
        "verdict": verdict,
    }


# ============================================================================
# 2. CRETAN HIEROGLYPHIC (CHIC) <-> LINEAR A CROSS-SCRIPT BRIDGE
# ============================================================================

CH_SIGN_RE = re.compile(r"^\d{3}[a-z]?$")
CH_NUM_RE = re.compile(r"^\d+(?:/\d+)?$")


def _extract_chic_sign_groups(
    chic_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[tuple[str, ...]], list[tuple[str, ...]]]:
    """Parse real digitized CHIC records into archival vs. seal sign-group sequences."""
    parsed_recs: list[dict[str, Any]] = []
    archive_groups: list[tuple[str, ...]] = []
    seal_groups: list[tuple[str, ...]] = []

    for rec in chic_records:
        rid = str(rec.get("id") or "")
        # Skip non-CHIC / summary meta-records (Arkalochori Axe AA, Archanes summary)
        if not rid.startswith("CHIC_") and not rid.startswith("POST_CHIC"):
            continue
        cat = str(rec.get("category") or "").lower()
        obj = str(rec.get("object_type") or "").lower()
        is_archive = ("archive" in cat) or any(
            k in obj for k in ("bar", "lame", "tablet", "nodule", "medallion", "médaillon", "crescent")
        )
        site = str(rec.get("site") or "Unknown")

        rec_groups: list[tuple[str, ...]] = []
        has_numeral = False
        for seq_obj in rec.get("sign_sequences") or []:
            raw = str(seq_obj.get("sequence") or "").strip()
            if not raw or raw in {"vacat", "0 sigillum", "sigillum"}:
                continue
            # Split by whitespace / divider 'X' / '|'
            chunks = re.split(r"[\s|/,]+", raw)
            for ch in chunks:
                c = ch.strip("[]()<>?.!*")
                if not c or c in {"X", "x", "vacat", "sigillum", "0"}:
                    continue
                if "-" in c:
                    parts = [p.strip("[]()<>?.!*") for p in c.split("-")]
                    # Normalize 3-digit CHIC sign codes (strip rare trailing variant letters for core code)
                    clean_parts = []
                    valid = True
                    for p in parts:
                        m = re.match(r"^(\d{3})", p)
                        if m:
                            clean_parts.append(m.group(1))
                        else:
                            valid = False
                            break
                    if valid and len(clean_parts) >= 2:
                        grp = tuple(clean_parts)
                        rec_groups.append(grp)
                        if is_archive:
                            archive_groups.append(grp)
                        else:
                            seal_groups.append(grp)
                elif CH_NUM_RE.match(c) and len(c) <= 4 and not (len(c) == 3 and c.startswith("0")):
                    has_numeral = True

        parsed_recs.append(
            {
                "id": rid,
                "site": site,
                "is_archive": is_archive,
                "has_numeral": has_numeral,
                "groups": rec_groups,
            }
        )

    return parsed_recs, archive_groups, seal_groups


def _positional_entropy(words: list[tuple[str, ...]]) -> dict[str, float]:
    """Compute Shannon entropy (bits) of word-initial, word-medial, and word-final sign distributions."""
    init_c: Counter[str] = Counter()
    med_c: Counter[str] = Counter()
    fin_c: Counter[str] = Counter()
    for w in words:
        if len(w) < 2:
            continue
        init_c[w[0]] += 1
        fin_c[w[-1]] += 1
        for s in w[1:-1]:
            med_c[s] += 1

    def _H(cnt: Counter[str]) -> float:
        tot = sum(cnt.values())
        if tot == 0:
            return 0.0
        return -sum((c / tot) * math.log2(c / tot) for c in cnt.values())

    return {
        "initial_entropy_bits": round(_H(init_c), 3),
        "medial_entropy_bits": round(_H(med_c), 3),
        "final_entropy_bits": round(_H(fin_c), 3),
        "mean_word_len": round(float(np.mean([len(w) for w in words])) if words else 0.0, 3),
    }


def bridge_cretan_hieroglyphic(
    la_records: list[dict[str, Any]],
    sigla_index: dict[str, Any],
    chic_dir: Path = CHIC_DIR,
    n_permutations: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Cross-align the digitized CHIC Cretan Hieroglyphic corpus against Linear A (N=2,000 shuffles)."""
    insc_path = chic_dir / "cretan_hieroglyphic_inscriptions.json"
    corr_path = chic_dir / "cretan_hieroglyphic_ch_la_correspondences.json"

    insc_raw = json.loads(insc_path.read_text(encoding="utf-8"))["records"]
    corr_raw = json.loads(corr_path.read_text(encoding="utf-8"))["records"]

    # 1. Build clean HIGH-confidence graphic CH -> Linear A syllabogram homomorph map
    # (Strictly graphic correspondences from Ferrara et al. 2022, Davis 2024, CHIC 1996 — no translations!)
    ch_to_la: dict[str, str] = {}
    ch_homomorph_sources: dict[str, str] = {}
    for row in corr_raw:
        if str(row.get("confidence", "")).upper() != "HIGH":
            continue
        ch_num = str(row.get("ch_number") or "").strip().zfill(3)
        la_name = str(row.get("linear_a_name") or "").strip().upper()
        # Keep only syllabic AB correspondences (skip pure logograms / unknown * signs)
        if not ch_num or not la_name or la_name.startswith("*") or " " in la_name:
            continue
        if len(la_name) <= 4 and ch_num not in ch_to_la:
            ch_to_la[ch_num] = _norm_sign(la_name)
            ch_homomorph_sources[ch_num] = str(row.get("source") or row.get("proposed_by") or "CHIC")

    # 2. Extract CHIC archival & seal sign-groups
    parsed_recs, archive_groups, seal_groups = _extract_chic_sign_groups(insc_raw)
    all_groups = archive_groups + seal_groups
    group_counts = Counter(all_groups)
    unique_groups = sorted(group_counts.keys())

    # 3. Extract clean Linear A vocabulary & stems (length >= 2)
    sigla_docs = sigla_index["doc_by_corpus_id"]
    _la_tabs, la_atts = _extract_la_tablet_words(la_records, sigla_docs)
    la_word_counts = {w: len(v) for w, v in la_atts.items()}
    la_word_set = set(la_word_counts.keys())
    la_stem_set: set[tuple[str, ...]] = set()
    for w in la_word_set:
        if len(w) >= 3:
            la_stem_set.add(w[:-1])
            la_stem_set.add(w[1:])

    # Separate Linear A Admin vs Za Ritual words for structural register comparison
    la_admin_words: list[tuple[str, ...]] = []
    la_za_words: list[tuple[str, ...]] = []
    for rec in la_records:
        tid = str(rec.get("inscription_id") or "")
        is_za = bool(re.search(r"Z[a-g]", tid))
        for tok, dmg in zip(
            rec.get("transliterated_tokens") or [], rec.get("damage_mask") or [], strict=False
        ):
            if dmg:
                continue
            w = _parse_clean_word(tok, allow_star=False)
            if w is None:
                continue
            if is_za:
                la_za_words.append(w)
            else:
                la_admin_words.append(w)

    # 4. Hypothesis A: Graphic Homomorph Sequence Continuity Test (N = 2,000 Bijection Permutations)
    # Only evaluate CHIC sign-groups (>=2 signs, and >=3 signs separately) where ALL signs lie in ch_to_la!
    mappable_groups = [g for g in unique_groups if all(s in ch_to_la for s in g)]
    mappable_ge3 = [g for g in mappable_groups if len(g) >= 3]

    def _eval_mapping(mapping: dict[str, str]) -> tuple[int, int, int, list[dict[str, Any]]]:
        exact_all = 0
        exact_ge3 = 0
        stem_hits = 0
        matches: list[dict[str, Any]] = []
        for g in mappable_groups:
            mapped = tuple(mapping[s] for s in g)
            is_exact = mapped in la_word_set
            is_stem = (not is_exact) and (mapped in la_stem_set)
            if is_exact:
                exact_all += 1
                if len(g) >= 3:
                    exact_ge3 += 1
                matches.append(
                    {
                        "chic_sequence": "-".join(g),
                        "mapped_linear_a": "-".join(mapped),
                        "match_type": "exact_word",
                        "chic_attestations": int(group_counts[g]),
                        "linear_a_attestations": int(la_word_counts[mapped]),
                        "length": len(g),
                    }
                )
            elif is_stem:
                stem_hits += 1
                matches.append(
                    {
                        "chic_sequence": "-".join(g),
                        "mapped_linear_a": "-".join(mapped),
                        "match_type": "stem_substring",
                        "chic_attestations": int(group_counts[g]),
                        "linear_a_attestations": 0,
                        "length": len(g),
                    }
                )
        matches.sort(key=lambda x: (-x["length"], x["match_type"] != "exact_word", -x["linear_a_attestations"]))
        return exact_all, exact_ge3, stem_hits, matches

    obs_exact, obs_ge3, obs_stem, obs_matches = _eval_mapping(ch_to_la)

    # Permutation gate: randomly permute the CH -> LA graphic bijection (preserving mapped sign pool!)
    rng = np.random.default_rng(seed + 810)
    ch_keys = sorted(ch_to_la.keys())
    la_vals = [ch_to_la[k] for k in ch_keys]

    null_exact = np.zeros(n_permutations, dtype=np.float64)
    null_ge3 = np.zeros(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        perm_vals = rng.permutation(la_vals)
        perm_map = dict(zip(ch_keys, perm_vals, strict=True))
        e_b = 0
        g3_b = 0
        for g in mappable_groups:
            mapped = tuple(perm_map[s] for s in g)
            if mapped in la_word_set:
                e_b += 1
                if len(g) >= 3:
                    g3_b += 1
        null_exact[b] = e_b
        null_ge3[b] = g3_b

    p_exact = float((1 + np.sum(null_exact >= obs_exact - 1e-12)) / (n_permutations + 1))
    z_exact = float((obs_exact - null_exact.mean()) / max(float(null_exact.std()), 1e-9))
    p_ge3 = float((1 + np.sum(null_ge3 >= obs_ge3 - 1e-12)) / (n_permutations + 1))
    z_ge3 = float((obs_ge3 - null_ge3.mean()) / max(float(null_ge3.std()), 1e-9))

    # 5. Hypothesis B: Structural Register & Formula Concentration Comparison
    def _formula_conc(groups: list[tuple[str, ...]]) -> float:
        if not groups:
            return 0.0
        top5 = sum(c for _, c in Counter(groups).most_common(5))
        return round(top5 / len(groups), 4)

    register_profiles = {
        "CHIC_Seals": {
            "token_groups": len(seal_groups),
            "unique_groups": len(set(seal_groups)),
            "top5_formula_share": _formula_conc(seal_groups),
            **_positional_entropy(seal_groups),
        },
        "CHIC_Archives_Bars": {
            "token_groups": len(archive_groups),
            "unique_groups": len(set(archive_groups)),
            "top5_formula_share": _formula_conc(archive_groups),
            **_positional_entropy(archive_groups),
        },
        "LinearA_Admin": {
            "token_groups": len(la_admin_words),
            "unique_groups": len(set(la_admin_words)),
            "top5_formula_share": _formula_conc(la_admin_words),
            **_positional_entropy(la_admin_words),
        },
        "LinearA_Za_Ritual": {
            "token_groups": len(la_za_words),
            "unique_groups": len(set(la_za_words)),
            "top5_formula_share": _formula_conc(la_za_words),
            **_positional_entropy(la_za_words),
        },
    }

    top_chic_formulas = [
        {
            "chic_sequence": "-".join(g),
            "attestations": int(c),
            "mapped_homomorphs": "-".join(ch_to_la.get(s, f"CH{s}") for s in g),
            "fully_mapped": all(s in ch_to_la for s in g),
            "in_linear_a": (all(s in ch_to_la for s in g) and tuple(ch_to_la[s] for s in g) in la_word_set),
        }
        for g, c in group_counts.most_common(12)
    ]

    return {
        "corpus_summary": {
            "chic_records_parsed": len(parsed_recs),
            "archive_records": sum(1 for r in parsed_recs if r["is_archive"]),
            "seal_records": sum(1 for r in parsed_recs if not r["is_archive"]),
            "archive_with_numerals": sum(1 for r in parsed_recs if r["is_archive"] and r["has_numeral"]),
            "total_sign_groups": len(all_groups),
            "unique_sign_groups": len(unique_groups),
            "high_conf_homomorphs": len(ch_to_la),
            "fully_mappable_unique_groups": len(mappable_groups),
            "fully_mappable_ge3_groups": len(mappable_ge3),
        },
        "graphic_homomorph_continuity_test": {
            "n_permutations": n_permutations,
            "observed_exact_collisions": obs_exact,
            "null_exact_mean": round(float(null_exact.mean()), 2),
            "null_exact_std": round(float(null_exact.std()), 2),
            "exact_z_score": round(z_exact, 2),
            "exact_p_value": round(p_exact, 6),
            "observed_ge3_collisions": obs_ge3,
            "null_ge3_mean": round(float(null_ge3.mean()), 2),
            "ge3_z_score": round(z_ge3, 2),
            "ge3_p_value": round(p_ge3, 6),
            "stem_substring_hits": obs_stem,
            "top_collisions": obs_matches[:15],
        },
        "top_chic_formulas": top_chic_formulas,
        "register_profiles": register_profiles,
    }


# ============================================================================
# 3. COMPLETE HAGIA TRIADA PALACE ECONOMY & DEFICIT-RESOLUTION GRAPH
# ============================================================================

STAPLE_COMMODITIES = {"GRA", "NI", "VIN", "OLE", "OLIV", "CYP", "VIR"}
SIMPLE_RATIOS = [(1, 1), (2, 1), (1, 2), (3, 1), (1, 3), (3, 2), (2, 3), (5, 2), (2, 5), (5, 1), (1, 5), (10, 1)]


def solve_palace_economy(
    la_records: list[dict[str, Any]],
    n_permutations: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Reconstruct Hagia Triada's directed economic flow, KI-RO deficit graph, and fixed ration ratios."""
    ht_records = [
        r
        for r in la_records
        if str(r.get("inscription_id") or "").startswith("HT")
        and not str(r.get("inscription_id") or "").startswith(("HTW", "HTZ"))
    ]

    # Classify each HT tablet's header regime + extract entity->(commodity, qty) edges
    tablet_meta: dict[str, dict[str, Any]] = {}
    entity_appearances: dict[str, list[dict[str, Any]]] = defaultdict(list)
    commodity_tablet_totals: dict[str, dict[str, float]] = {}

    for rec in ht_records:
        tid = str(rec["inscription_id"])
        toks = rec.get("transliterated_tokens") or []
        logos = set(rec.get("logograms") or [])
        staples = sorted(logos & STAPLE_COMMODITIES)

        # Determine governing header regime from structural operators present on the tablet
        joined = " ".join(toks)
        has_kiro = "KI-RO" in joined
        has_kuro = "KU-RO" in joined
        if "SA-RA2" in joined or "SA-RA₂" in joined or "KA-U-DE-TA" in joined:
            regime = "Ration_Disbursement"
        elif any(h in joined for h in ("A-DU", "KA-PA")) or (toks and _norm_sign(toks[0]) == "TE"):
            regime = "Bulk_Assessment"
        elif has_kiro:
            regime = "Deficit_Audit"
        elif has_kuro:
            regime = "Total_Ledger"
        else:
            regime = "General_Admin"

        # Extract per-commodity totals on this tablet (scanning logogram -> immediately following numbers)
        comm_totals: Counter[str] = Counter()
        for i, t in enumerate(toks):
            c = t.strip("[]()")
            if c in STAPLE_COMMODITIES:
                val = 0.0
                got = False
                for j in range(i + 1, min(i + 4, len(toks))):
                    n = parse_minoan_number(toks[j])
                    if n is not None:
                        val += float(n)
                        got = True
                    else:
                        break
                if got and val > 0:
                    comm_totals[c] += val
        if comm_totals:
            commodity_tablet_totals[tid] = dict(comm_totals)

        tablet_meta[tid] = {
            "regime": regime,
            "commodities": staples,
            "has_kiro": has_kiro,
            "has_kuro": has_kuro,
        }

        # Scan sequentially to bind each entity to its EXACT immediately following quantity!
        for ti, t in enumerate(toks):
            w = _parse_clean_word(t, allow_star=True)
            if w is None:
                continue
            ws = "-".join(w)
            if ws in {"KU-RO", "KI-RO", "PO-TO-KU-RO", "SA-RA2", "A-DU", "KA-PA"}:
                continue

            # Collect numeric tokens immediately following this entity (allowing 1 intervening logogram)
            ent_qty = 0.0
            ent_comm: list[str] = []
            j = ti + 1
            seen_logo = False
            while j < len(toks):
                nxt = toks[j].strip("[]()")
                num = parse_minoan_number(nxt)
                if num is not None:
                    ent_qty += float(num)
                    j += 1
                    continue
                if nxt in STAPLE_COMMODITIES and not seen_logo:
                    ent_comm.append(nxt)
                    seen_logo = True
                    j += 1
                    continue
                break

            # Check if KI-RO appears within ±2 tokens of this entity
            near_kiro = any(
                "KI-RO" in toks[k] for k in range(max(0, ti - 2), min(len(toks), ti + 4))
            )
            entity_appearances[ws].append(
                {
                    "tablet": tid,
                    "token_pos": ti,
                    "regime": regime,
                    "tablet_has_kiro": has_kiro,
                    "line_has_kiro": near_kiro,
                    "quantity": round(ent_qty, 2),
                    "commodities": ent_comm if ent_comm else staples,
                }
            )

    # 1. KI-RO Deficit Resolution Tracking
    kiro_entities: list[dict[str, Any]] = []
    for ent, apps in sorted(entity_appearances.items()):
        kiro_apps = [a for a in apps if a["tablet_has_kiro"]]
        non_kiro_apps = [a for a in apps if not a["tablet_has_kiro"]]
        if not kiro_apps:
            continue
        if non_kiro_apps:
            regimes_other = sorted({a["regime"] for a in non_kiro_apps})
            kiro_qty = sum(a["quantity"] for a in kiro_apps)
            other_qty = sum(a["quantity"] for a in non_kiro_apps)
            kiro_entities.append(
                {
                    "entity": ent,
                    "kiro_tablets": sorted({a["tablet"] for a in kiro_apps}),
                    "kiro_total_qty": round(kiro_qty, 2),
                    "cross_tablets": sorted({a["tablet"] for a in non_kiro_apps}),
                    "cross_regimes": regimes_other,
                    "cross_total_qty": round(other_qty, 2),
                    "commodities": sorted({c for a in apps for c in a["commodities"]}),
                }
            )
    kiro_entities.sort(key=lambda x: (-len(x["cross_tablets"]), -len(x["kiro_tablets"]), x["entity"]))

    # 2. Fixed Commodity Ration Ratios & Parity Permutation Gate (N = 2,000 shuffles)
    rng = np.random.default_rng(seed + 820)
    target_pairs = [("GRA", "NI"), ("GRA", "VIN"), ("GRA", "OLE"), ("NI", "VIN"), ("CYP", "VIN"), ("GRA", "OLIV")]
    ration_ratio_tests: list[dict[str, Any]] = []

    def _simple_ratio_fit(xs: np.ndarray, ys: np.ndarray) -> tuple[float, str, float]:
        """Measure fraction of tablets within 25% of a simple Minoan integer ratio (1:1, 2:1, 3:2, etc.)."""
        ratios = xs / np.maximum(ys, 1e-6)
        best_frac = 0.0
        best_label = "1:1"
        for num, den in SIMPLE_RATIOS:
            target = num / den
            rel_err = np.abs(ratios - target) / target
            frac = float(np.mean(rel_err <= 0.25))
            if frac > best_frac:
                best_frac = frac
                best_label = f"{num}:{den}"
        # Also compute overall simple-ratio match rate (within 20% of ANY small integer ratio a/b in 1:1, 2:1, 3:2, 1:2)
        core_targets = np.array([1.0, 2.0, 0.5, 1.5, 2.0 / 3.0])
        min_rel = np.min(np.abs(ratios[:, None] - core_targets[None, :]) / core_targets[None, :], axis=1)
        any_simple = float(np.mean(min_rel <= 0.20))
        return best_frac, best_label, any_simple

    for c1, c2 in target_pairs:
        paired = [
            (tid, tot[c1], tot[c2])
            for tid, tot in sorted(commodity_tablet_totals.items())
            if c1 in tot and c2 in tot and tot[c1] > 0 and tot[c2] > 0
        ]
        if len(paired) < 4:
            continue
        xs = np.array([p[1] for p in paired], dtype=np.float64)
        ys = np.array([p[2] for p in paired], dtype=np.float64)
        log_x = np.log1p(xs)
        log_y = np.log1p(ys)
        obs_r = float(np.corrcoef(log_x, log_y)[0, 1]) if np.std(log_x) > 0 and np.std(log_y) > 0 else 0.0
        med_ratio = float(np.median(xs / ys))
        best_frac, best_label, any_simple = _simple_ratio_fit(xs, ys)

        # N=2,000 permutation test on log-quantity proportionality correlation r!
        null_r = np.zeros(n_permutations, dtype=np.float64)
        for b in range(n_permutations):
            y_shuf = rng.permutation(log_y)
            null_r[b] = float(np.corrcoef(log_x, y_shuf)[0, 1])
        p_corr = float((1 + np.sum(null_r >= obs_r - 1e-12)) / (n_permutations + 1))
        z_corr = float((obs_r - null_r.mean()) / max(float(null_r.std()), 1e-9))

        ration_ratio_tests.append(
            {
                "commodity_pair": f"{c1} : {c2}",
                "tablets_paired": len(paired),
                "median_ratio": round(med_ratio, 3),
                "dominant_integer_ratio": best_label,
                "dominant_ratio_fit_rate": round(best_frac, 3),
                "core_integer_parity_rate": round(any_simple, 3),
                "log_correlation_r": round(obs_r, 3),
                "z_score": round(z_corr, 2),
                "p_value": round(p_corr, 6),
                "sample_tablets": [
                    {"tablet": tid, c1: round(v1, 2), c2: round(v2, 2), "ratio": round(v1 / v2, 2)}
                    for tid, v1, v2 in paired[:6]
                ],
            }
        )
    ration_ratio_tests.sort(key=lambda x: (x["p_value"], -x["log_correlation_r"]))

    # 3. Structural Role Classification of Recurring HT Entities (+ full HT 13 cast!)
    ht13_cast = {"KA-U-DE-TA", "RE-ZA", "TE-TU", "TE-KI", "KU-ZU-NI", "DA-SI-*118", "I-DU-NE-SI"}
    entity_roles: list[dict[str, Any]] = []
    for ent, apps in entity_appearances.items():
        tabs = sorted({a["tablet"] for a in apps})
        if len(tabs) < 2 and ent not in ht13_cast:
            continue
        regimes = sorted({a["regime"] for a in apps})
        has_kiro = any(a["tablet_has_kiro"] for a in apps)
        has_ration = any(a["regime"] == "Ration_Disbursement" for a in apps)
        has_assess = any(a["regime"] == "Bulk_Assessment" for a in apps)
        tot_qty = sum(a["quantity"] for a in apps)
        comms = sorted({c for a in apps for c in a["commodities"]})

        if len(tabs) >= 3 and len(regimes) >= 2:
            role = "Multi-Department Official / Collector"
        elif has_kiro:
            role = "Deficit Debtor (KI-RO Linked)"
        elif has_ration and not has_assess:
            role = "Internal Ration Workshop / Recipient"
        elif has_assess or tot_qty >= 50.0:
            role = "Net Payer / Toponymic Town"
        else:
            role = "Local Account Holder"

        entity_roles.append(
            {
                "entity": ent,
                "network_role": role,
                "tablet_count": len(tabs),
                "regimes": regimes,
                "kiro_linked": has_kiro,
                "total_recorded_qty": round(tot_qty, 2),
                "commodities": comms[:5],
                "tablets": tabs[:8],
                "in_ht13": ent in ht13_cast,
            }
        )
    entity_roles.sort(key=lambda x: (-x["tablet_count"], -x["total_recorded_qty"], x["entity"]))
    ht13_roles = [e for e in entity_roles if e["in_ht13"]]

    return {
        "summary": {
            "ht_admin_tablets": len(ht_records),
            "multi_commodity_tablets": sum(1 for v in commodity_tablet_totals.values() if len(v) >= 2),
            "kiro_deficit_tablets": sum(1 for m in tablet_meta.values() if m["has_kiro"]),
            "kiro_entities_traced_cross_tablet": len(kiro_entities),
            "recurring_entities_classified": len(entity_roles),
            "regime_counts": dict(Counter(m["regime"] for m in tablet_meta.values())),
            "role_counts": dict(Counter(e["network_role"] for e in entity_roles)),
        },
        "kiro_deficit_resolutions": kiro_entities[:15],
        "commodity_ration_ratios": ration_ratio_tests,
        "ht13_entity_roles": ht13_roles,
        "top_palace_entities": entity_roles[:20],
    }


# ============================================================================
# 4. INFORMATION-THEORETIC DECIPHERABILITY CEILING (LINEAR B DOWNSAMPLING)
# ============================================================================


def _extract_lb_tablet_word_lists(
    lb_records: list[dict[str, Any]],
) -> list[tuple[int, list[tuple[str, ...]]]]:
    """Extract per-tablet (token_count, clean_multi_sign_words) from our 5,832 Linear B tablets."""
    out: list[tuple[int, list[tuple[str, ...]]]] = []
    for rec in lb_records:
        tokens = rec.get("transliterated_tokens") or []
        dmg = rec.get("damage_mask") or [False] * len(tokens)
        words: list[tuple[str, ...]] = []
        for tok, is_dmg in zip(tokens, dmg, strict=False):
            if is_dmg:
                continue
            t = tok.strip().lower().replace("₂", "2").replace("₃", "3").replace("₄", "4")
            if "-" not in t or not re.match(r"^[a-z0-9-]+$", t):
                continue
            parts = t.split("-")
            if len(parts) < 2:
                continue
            if any(not p or len(p) > 4 or parse_ground_truth_cv(p) is None for p in parts):
                continue
            words.append(tuple(parts))
        out.append((len(tokens), words))
    return out


def _sequence_entropy_stats(words: list[tuple[str, ...]]) -> dict[str, float]:
    """Compute sign unigram entropy H1, conditional bigram entropy H(X_t|X_{t-1}), and MI."""
    uni: Counter[str] = Counter()
    bi: Counter[tuple[str, str]] = Counter()
    for w in words:
        for s in w:
            uni[s] += 1
        for i in range(len(w) - 1):
            bi[(w[i], w[i + 1])] += 1

    n_u = max(1, sum(uni.values()))
    n_b = max(1, sum(bi.values()))
    h1 = -sum((c / n_u) * math.log2(c / n_u) for c in uni.values())

    # Conditional entropy H(Y | X) = H(X, Y) - H(X)
    left_c: Counter[str] = Counter()
    right_c: Counter[str] = Counter()
    for (a, b), c in bi.items():
        left_c[a] += c
        right_c[b] += c
    h_xy = -sum((c / n_b) * math.log2(c / n_b) for c in bi.values())
    h_x = -sum((c / n_b) * math.log2(c / n_b) for c in left_c.values())
    h_y = -sum((c / n_b) * math.log2(c / n_b) for c in right_c.values())
    h_cond = max(0.0, h_xy - h_x)
    mi = max(0.0, h_x + h_y - h_xy)
    return {
        "unique_signs": len(uni),
        "sign_occurrences": n_u,
        "unigram_entropy_bits": round(h1, 3),
        "conditional_bigram_entropy_bits": round(h_cond, 3),
        "adjacent_mutual_info_bits": round(mi, 3),
    }


def compute_shannon_ceiling(
    la_records: list[dict[str, Any]],
    lb_records: list[dict[str, Any]],
    sigla_index: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Empirically measure Linear B blind decipherability vs. corpus size down to Linear A's exact token count."""
    la_total_tokens = sum(len(r.get("transliterated_tokens") or []) for r in la_records)
    sigla_docs = sigla_index["doc_by_corpus_id"]
    _la_tabs, la_atts = _extract_la_tablet_words(la_records, sigla_docs)
    la_word_tokens = [w for w, atts in la_atts.items() for _ in atts]
    la_entropy = _sequence_entropy_stats(la_word_tokens)

    lb_tablets = _extract_lb_tablet_word_lists(lb_records)
    lb_total_tokens = sum(t for t, _ in lb_tablets)
    n_lb_total = len(lb_tablets)

    # Exact inscription scales including Linear A's token-matched scale (~569 LB tablets ≈ 5,948 tokens!)
    # AND Linear A's inscription-count-matched scale (1,721 tablets)
    avg_lb_tok_per_tab = lb_total_tokens / max(1, n_lb_total)
    n_tok_matched = max(150, int(round(la_total_tokens / avg_lb_tok_per_tab)))

    scales = [
        (250, 5, "250 tablets (~2.6k tok)"),
        (n_tok_matched, 5, f"LA Token-Matched ({n_tok_matched} tab ≈ {la_total_tokens:,} tok)"),
        (1000, 5, "1,000 tablets (~10.4k tok)"),
        (1721, 5, "LA Tablet-Matched (1,721 tab ≈ 18.0k tok)"),
        (3000, 5, "3,000 tablets (~31.3k tok)"),
        (4500, 3, "4,500 tablets (~47.0k tok)"),
        (n_lb_total, 1, f"Full Linear B ({n_lb_total:,} tab ≈ {lb_total_tokens:,} tok)"),
    ]

    rng = np.random.default_rng(seed + 830)
    curve_points: list[dict[str, Any]] = []

    for n_tab, n_reps, label in scales:
        accs: list[float] = []
        triplets_list: list[int] = []
        cons_p15_list: list[float] = []
        vocab_sizes: list[int] = []
        tok_counts: list[int] = []
        word_counts_list: list[int] = []

        for rep in range(n_reps):
            if n_tab >= n_lb_total:
                idxs = np.arange(n_lb_total)
            else:
                idxs = rng.choice(n_lb_total, size=n_tab, replace=False)

            sub_tokens = 0
            wc: Counter[tuple[str, ...]] = Counter()
            sc: Counter[str] = Counter()
            for idx in idxs:
                tc, ws = lb_tablets[int(idx)]
                sub_tokens += tc
                for w in ws:
                    wc[w] += 1
                    for s in w:
                        sc[s] += 1

            # Scale min_sign_count gently with corpus size (min 5 at tiny scales, 15 at full scale)
            min_sc = max(5, min(15, int(round(15 * (n_tab / n_lb_total) ** 0.45))))
            active_signs = {s for s, c in sc.items() if c >= min_sc}
            filtered_words = [
                (w, c) for w, c in wc.items() if all(s in active_signs for s in w)
            ]
            if len(active_signs) < 20 or len(filtered_words) < 50:
                continue

            blind_words, b2r = blind_encode_corpus(
                filtered_words, seed=seed + 100 * rep + n_tab
            )
            kober = detect_kober_triplets(blind_words)
            grid = solve_ventris_grid(blind_words, kober, seed=seed + rep)
            ev = evaluate_blind_reconstruction(kober, grid, b2r)

            accs.append(float(ev["vowel_column_accuracy"]))
            triplets_list.append(int(ev["kober_productive_triplets"]))
            cons_p15_list.append(float(ev["consonant_pair_precision_at_15"]))
            vocab_sizes.append(len(grid["vocab"]))
            tok_counts.append(sub_tokens)
            word_counts_list.append(len(filtered_words))

        curve_points.append(
            {
                "label": label,
                "n_tablets": int(n_tab),
                "mean_tokens": int(round(float(np.mean(tok_counts)))) if tok_counts else 0,
                "mean_unique_words": int(round(float(np.mean(word_counts_list)))) if word_counts_list else 0,
                "mean_active_signs": int(round(float(np.mean(vocab_sizes)))) if vocab_sizes else 0,
                "blind_vowel_accuracy_mean": round(float(np.mean(accs)), 4) if accs else 0.0,
                "blind_vowel_accuracy_std": round(float(np.std(accs)), 4) if accs else 0.0,
                "kober_triplets_mean": round(float(np.mean(triplets_list)), 1) if triplets_list else 0.0,
                "cons_p15_mean": round(float(np.mean(cons_p15_list)), 4) if cons_p15_list else 0.0,
                "replicates": len(accs),
            }
        )

    # Fit log-linear scaling law: Acc(T) = a + b * log10(T) (capped at 1.0)
    # Plus verify goodness-of-fit R^2 across empirical downsampling points!
    xs_tok = np.array([p["mean_tokens"] for p in curve_points], dtype=np.float64)
    ys_acc = np.array([p["blind_vowel_accuracy_mean"] for p in curve_points], dtype=np.float64)
    log_x = np.log10(np.maximum(xs_tok, 1.0))

    slope, intercept = (float(x) for x in np.polyfit(log_x, ys_acc, 1))
    y_pred_fit = intercept + slope * log_x
    ss_res = float(np.sum((ys_acc - y_pred_fit) ** 2))
    ss_tot = float(np.sum((ys_acc - np.mean(ys_acc)) ** 2))
    r2_fit = 1.0 - ss_res / max(ss_tot, 1e-9)

    # Solve for T_85: exact token threshold where log-linear scaling reaches 85% blind grid lock
    if slope > 1e-6:
        log10_t85 = (0.85 - intercept) / slope
        t_85 = float(10.0 ** log10_t85)
    else:
        t_85 = float("inf")

    la_tok_per_tab = la_total_tokens / max(1, len(la_records))
    eq_la_tablets_85 = int(round(t_85 / la_tok_per_tab)) if math.isfinite(t_85) else -1
    new_tablets_needed = max(0, eq_la_tablets_85 - len(la_records)) if eq_la_tablets_85 > 0 else -1
    pred_at_la_tokens = float(intercept + slope * math.log10(max(la_total_tokens, 1)))

    # Linear B full entropy stats for direct Shannon comparison
    lb_all_words = [w for _, ws in lb_tablets for w in ws]
    lb_entropy = _sequence_entropy_stats(lb_all_words)

    tok_matched_pt = next(
        (p for p in curve_points if p["n_tablets"] == n_tok_matched), curve_points[1]
    )

    return {
        "linear_a_empirical_budget": {
            "inscriptions": len(la_records),
            "total_tokens": la_total_tokens,
            "tokens_per_inscription": round(la_tok_per_tab, 2),
            "clean_word_attestations": len(la_word_tokens),
            "entropy_profile": la_entropy,
        },
        "linear_b_full_reference": {
            "inscriptions": n_lb_total,
            "total_tokens": lb_total_tokens,
            "tokens_per_inscription": round(avg_lb_tok_per_tab, 2),
            "entropy_profile": lb_entropy,
        },
        "downsampling_curve": curve_points,
        "fitted_learning_law": {
            "model": "Acc(T) = intercept + slope * log10(T)",
            "intercept": round(intercept, 4),
            "slope_per_decade": round(slope, 4),
            "r_squared": round(r2_fit, 4),
            "predicted_blind_acc_at_la_tokens": round(pred_at_la_tokens, 4),
            "empirical_acc_at_la_tokens": tok_matched_pt["blind_vowel_accuracy_mean"],
            "empirical_triplets_at_la_tokens": tok_matched_pt["kober_triplets_mean"],
            "threshold_85_tokens": int(round(t_85)) if math.isfinite(t_85) else None,
            "threshold_85_equivalent_la_tablets": eq_la_tablets_85 if eq_la_tablets_85 > 0 else None,
            "additional_la_tablets_needed_for_85pct": new_tablets_needed if new_tablets_needed >= 0 else None,
            "corpus_deficit_multiplier": (
                round(t_85 / max(1, la_total_tokens), 1) if math.isfinite(t_85) else None
            ),
        },
    }


def run_bedrock_pipeline(
    la_corpus_path: Path = Path("data/processed/linear_a.jsonl"),
    lb_corpus_path: Path = Path("data/processed/linear_b.jsonl"),
    out_path: Path = Path("data/processed/linear_a_bedrock.json"),
    n_permutations: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute full Phase 8 Exhaustive Bedrock Decipherment pipeline."""
    la_records = load_corpus_jsonl(la_corpus_path)
    lb_records = load_corpus_jsonl(lb_corpus_path)
    sigla_index = load_sigla_index()

    loanword = test_loanword_stratum(la_records, n_permutations=n_permutations, seed=seed)
    chic = bridge_cretan_hieroglyphic(
        la_records, sigla_index, n_permutations=n_permutations, seed=seed
    )
    economy = solve_palace_economy(la_records, n_permutations=n_permutations, seed=seed)
    ceiling = compute_shannon_ceiling(la_records, lb_records, sigla_index, seed=seed)

    result = {
        "loanword_vs_isolate_split": loanword,
        "cretan_hieroglyphic_bridge": chic,
        "hagia_triada_palace_economy": economy,
        "shannon_decipherability_ceiling": ceiling,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result
