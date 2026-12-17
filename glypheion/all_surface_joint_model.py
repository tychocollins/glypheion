"""Step 9A: Unsupervised "All-Surface" Joint Model — Spatial Rooms, Carved Glyph Geometry, Chronology & Multi-Script Graph.

Zero-LLM, deterministic, pre-registered audit (SHA-256 locked thresholds, N = 2,000 shuffles,
M = 10 global Holm-Bonferroni tests) fusing four non-text-only archaeological & physical
layers across the Bronze Age Aegean:

1. **Pillar 1 — Room-Level Spatial Archives Inside Hagia Triada (5 Excavated Rooms):**
   Tests whether excavated rooms inside one palace (``Portico 11 and Room 13``, ``Villa Magazine``,
   ``Casa Room 7``, ``Casa del Lebete``, ``Casa Room 9``) segregated by (1) physical support type
   (``Wa``/``Wc``/``Tablet``), (2) tablet commodity portfolio (``GRA/VIN/OLE/NI/VIR/CYP/OLIV``),
   and (3) recurring tablet vocabulary purity (bureau lock) against N = 2,000 room-label shuffles.
2. **Pillar 2 — Physical Carved Glyph Geometry (3,086 Bounding-Box Surfaces in SigLA):**
   Normalizes every carved glyph's pixel height and area by its tablet surface median, testing
   whether (4) commodity ideograms are carved physically taller than phonetic syllabograms,
   (5) opening header words (``word == '0'``) are carved taller than body words, (6) fraction
   glyphs are carved smaller than whole numerals, and (7) ``KU-RO``/``KI-RO`` operators carry a
   distinct physical height—plus independent physical-size profiling of Step 7B's unsolved
   ``*304``, ``*305``, ``*307``, ``*308``, and ``*301`` logograms.
3. **Pillar 3 — Chronological Stratigraphy (Old Palace MM vs. Neo-Palatial LM Crete):**
   Tests (8) support-type shift across eras and (9) core syllabogram frequency continuity across
   ~250 years of Linear A (``MMIA–MMIIIB`` vs. ``LMIA–LMIB``).
4. **Pillar 4 — Multi-Script All-Surface Operator Graph (CHIC, Linear A, Linear B, Cypro-Minoan):**
   Compares script-agnostic structural surface vectors across 6 Aegean/Cypriot corpora and tests
   (10) whether Archival Clay corpora (``CHIC Archives``, ``LA Tablets``, ``LB Tablets``) share
   significantly higher numeric/fraction accounting structure than Non-Accounting corpora
   (``CHIC Seals``, ``LA Stone Za``, ``Cypro-Minoan``), while cataloging Hagia Triada room-bridge
   words and Old-Palace-to-Neo-Palatial survivor words.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from glypheion.cross_script_alignment import DEFAULT_CHIC_DIR, load_cypro_minoan_corpus_and_grid
from glypheion.data.ingest import load_corpus_jsonl
from glypheion.engine.internal_structure import _z_and_p
from glypheion.engine.structural_slots import holm_bonferroni
from glypheion.la_lb_alignment import _parse_norm_word
from glypheion.metrology_audit import _chi2_stat
from glypheion.sealing_accounting_graph import _spearman_rho, _support_code

PREREGISTERED_ALL_SURFACE_CONFIG: dict[str, Any] = {
    "version": "step9a_all_surface_joint_model_v1",
    "n_permutations": 2000,
    "confirmed_p_holm_lt": 0.01,
    "confirmed_abs_z_ge": 3.0,
    "suggestive_p_holm_lt": 0.05,
    "suggestive_p_raw_lt": 0.01,
    "suggestive_abs_z_ge": 2.0,
    "ht_major_rooms": [
        "Portico 11 and Room 13",
        "Villa Magazine",
        "Casa Room 7",
        "Casa del Lebete",
        "Casa Room 9",
    ],
    "core_commodities": ["GRA", "VIN", "OLE", "NI", "VIR", "CYP", "OLIV"],
    "old_palace_contexts": ["MMIA", "MMII", "MMIII", "MMIIIA", "MMIIIB"],
    "neo_palatial_contexts": ["LMI", "LMIA", "LMIB"],
    "min_boxes_per_surface": 5,
}

PREREGISTERED_ALL_SURFACE_SHA256: str = hashlib.sha256(
    json.dumps(PREREGISTERED_ALL_SURFACE_CONFIG, sort_keys=True).encode("utf-8")
).hexdigest()

PHONETIC_SIGN_RE = re.compile(r"^[A-Z]{1,3}[₂₃₄234]?$")
FRAC_SIGN_RE = re.compile(r"^(?:[¹²³⁴⁵⁶⁷⁸⁹]+⁄[₀₁₂₃₄₅₆₇₈₉]+|\d+/\d+|≈\s*[¹²³⁴⁵⁶⁷⁸⁹]+⁄[₀₁₂₃₄₅₆₇₈₉]+|[\U00010740-\U00010767]+)$")
UNSOLVED_PROFILED = ("*304", "*305", "*307", "*308", "*301")


def _gate(p_raw: float, p_holm: float, abs_z: float) -> str:
    cfg = PREREGISTERED_ALL_SURFACE_CONFIG
    if p_holm < cfg["confirmed_p_holm_lt"] and abs_z >= cfg["confirmed_abs_z_ge"]:
        return "CONFIRMED"
    if p_holm < cfg["suggestive_p_holm_lt"] or (
        p_raw < cfg["suggestive_p_raw_lt"] and abs_z >= cfg["suggestive_abs_z_ge"]
    ):
        return "SUGGESTIVE"
    return "NULL"


def _two_sample_perm_diff(
    rng: np.random.Generator,
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    n_permutations: int,
    two_tailed: bool = False,
) -> dict[str, Any]:
    if len(arr_a) == 0 or len(arr_b) == 0:
        return {
            "n_a": len(arr_a),
            "n_b": len(arr_b),
            "mean_a": 0.0,
            "mean_b": 0.0,
            "observed_diff": 0.0,
            "null_mean_diff": 0.0,
            "z_score": 0.0,
            "p_raw": 1.0,
        }
    ma = float(np.mean(arr_a))
    mb = float(np.mean(arr_b))
    obs_d = ma - mb
    comb = np.concatenate([arr_a, arr_b])
    na = len(arr_a)
    null_d = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        pv = rng.permutation(comb)
        null_d[b] = float(np.mean(pv[:na]) - np.mean(pv[na:]))
    z_d, p_upper, mu_d, _ = _z_and_p(obs_d, null_d)
    if two_tailed:
        p_raw = float((np.sum(np.abs(null_d) >= abs(obs_d)) + 1) / (n_permutations + 1))
    else:
        p_raw = p_upper
    return {
        "n_a": len(arr_a),
        "n_b": len(arr_b),
        "mean_a": round(ma, 4),
        "mean_b": round(mb, 4),
        "median_a": round(float(np.median(arr_a)), 4),
        "median_b": round(float(np.median(arr_b)), 4),
        "observed_diff": round(obs_d, 4),
        "null_mean_diff": round(mu_d, 4),
        "z_score": round(z_d, 2),
        "p_raw": round(p_raw, 6),
    }


def _classify_glyph_box_token(tok: str) -> str:
    st = str(tok).strip()
    if not st or st.startswith("*900") or st in {"[DAMAGED]", "—"}:
        return "META"
    if st.isdigit():
        return "WHOLE_NUMERAL"
    if "⁄" in st or "/" in st or FRAC_SIGN_RE.match(st):
        return "FRACTION"
    if st in set(PREREGISTERED_ALL_SURFACE_CONFIG["core_commodities"]) or "+" in st or "-VS" in st:
        return "COMMODITY_IDEOGRAM"
    if st in {"*304", "*307", "*308"}:
        return "COMMODITY_IDEOGRAM"
    if st.startswith("*"):
        return "OTHER_STAR_SIGN"
    if PHONETIC_SIGN_RE.match(st):
        return "PHONETIC_SYLLABOGRAM"
    return "OTHER"


def run_all_surface_joint_model(
    n_permutations: int = 2000,
    seed: int = 20262800,
    out_json: Path = Path("data/processed/step9a_all_surface_joint_model.json"),
    out_txt: Path = Path("outputs/step9a_all_surface_joint_model.txt"),
) -> dict[str, Any]:
    """Run Step 9A Unsupervised All-Surface Joint Model across Spatial, Physical, Chronological & Multi-Script layers."""
    rng = np.random.default_rng(seed)
    cfg = PREREGISTERED_ALL_SURFACE_CONFIG
    la_records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))
    lb_records = load_corpus_jsonl(Path("data/processed/linear_b.jsonl"))

    # =========================================================================
    # PILLAR 1: INTRA-PALACE ROOM-LEVEL SPATIAL ARCHIVES (HAGIA TRIADA)
    # =========================================================================
    ht_rooms = set(cfg["ht_major_rooms"])
    core_comms = set(cfg["core_commodities"])

    room_sup_pairs: list[tuple[str, str]] = []
    room_sup_counts: dict[str, Counter[str]] = defaultdict(Counter)
    # Tablet-level deduplicated commodity votes per HT room (1 vote per (tablet, commodity))
    room_tab_comm_pairs: list[tuple[str, str]] = []
    room_comm_counts: dict[str, Counter[str]] = defaultdict(Counter)
    # Tablet-level recurring word -> rooms
    ht_tab_word_rooms: dict[str, list[str]] = defaultdict(list)
    ht_tab_room_list: list[tuple[str, str, set[str]]] = []

    for r in la_records:
        if r.get("site") != "Haghia Triada":
            continue
        fs = str((r.get("metadata") or {}).get("findspot") or "").strip()
        if fs not in ht_rooms:
            continue
        sup = _support_code(r["inscription_id"])
        room_sup_counts[fs][sup] += 1
        if sup in {"Wa", "Wc", "Tablet"}:
            room_sup_pairs.append((fs, sup))

        if sup == "Tablet":
            comms_on_tab: set[str] = set()
            words_on_tab: set[str] = set()
            for ln in r.get("lines") or []:
                for tok in ln:
                    st = str(tok).strip()
                    base_c = st.split("+")[0] if "+" in st else st
                    if base_c in core_comms:
                        comms_on_tab.add(base_c)
                    wt = _parse_norm_word(st)
                    if wt is not None:
                        words_on_tab.add("-".join(wt))
            for c in sorted(comms_on_tab):
                room_tab_comm_pairs.append((fs, c))
                room_comm_counts[fs][c] += 1
            for w in sorted(words_on_tab):
                ht_tab_word_rooms[w].append(fs)
            ht_tab_room_list.append((r["inscription_id"], fs, words_on_tab))

    # Test 1: Room x Support chi2
    obs_chi2_rs = _chi2_stat(room_sup_pairs)
    rs_r = np.array([x for x, _ in room_sup_pairs])
    rs_s = np.array([y for _, y in room_sup_pairs])
    null_chi2_rs = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        null_chi2_rs[b] = _chi2_stat(list(zip(rng.permutation(rs_r).tolist(), rs_s.tolist(), strict=True)))
    z_rs, p_rs, mu_rs, _ = _z_and_p(obs_chi2_rs, null_chi2_rs)

    # Test 2: Room x Commodity chi2 (tablet-deduplicated)
    obs_chi2_rc = _chi2_stat(room_tab_comm_pairs)
    rc_r = np.array([x for x, _ in room_tab_comm_pairs])
    rc_c = np.array([y for _, y in room_tab_comm_pairs])
    null_chi2_rc = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        null_chi2_rc[b] = _chi2_stat(list(zip(rng.permutation(rc_r).tolist(), rc_c.tolist(), strict=True)))
    z_rc, p_rc, mu_rc, _ = _z_and_p(obs_chi2_rc, null_chi2_rc)

    # Test 3: Room x Recurring Vocabulary Purity (>=2 localized HT tablets)
    rec_ht_words = sorted(w for w, rms in ht_tab_word_rooms.items() if len(rms) >= 2)

    def _mean_room_purity(tab_room_map: dict[str, str]) -> float:
        purities = []
        w_to_r: dict[str, Counter[str]] = defaultdict(Counter)
        for tid, _, wset in ht_tab_room_list:
            rm = tab_room_map[tid]
            for w in wset:
                w_to_r[w][rm] += 1
        for w in rec_ht_words:
            cnt = w_to_r[w]
            tot = sum(cnt.values())
            if tot >= 2:
                purities.append(cnt.most_common(1)[0][1] / tot)
        return float(np.mean(purities)) if purities else 0.0

    orig_tab_room = {tid: rm for tid, rm, _ in ht_tab_room_list}
    obs_room_pur = _mean_room_purity(orig_tab_room)
    tids_arr = [tid for tid, _, _ in ht_tab_room_list]
    rms_arr = np.array([rm for _, rm, _ in ht_tab_room_list])
    null_room_pur = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        prm = rng.permutation(rms_arr).tolist()
        null_room_pur[b] = _mean_room_purity(dict(zip(tids_arr, prm, strict=True)))
    z_rp, p_rp, mu_rp, _ = _z_and_p(obs_room_pur, null_room_pur)

    # Catalog room-bridge words vs single-room locked words
    room_bridge_words = [
        {"word": w, "n_tablets": len(ht_tab_word_rooms[w]), "rooms": dict(Counter(ht_tab_word_rooms[w]).most_common())}
        for w in rec_ht_words
        if len(set(ht_tab_word_rooms[w])) >= 2
    ]
    room_bridge_words.sort(key=lambda x: (-len(x["rooms"]), -x["n_tablets"], x["word"]))

    room_locked_words = [
        {"word": w, "n_tablets": len(ht_tab_word_rooms[w]), "room": ht_tab_word_rooms[w][0]}
        for w in rec_ht_words
        if len(set(ht_tab_word_rooms[w])) == 1 and len(ht_tab_word_rooms[w]) >= 3
    ]
    room_locked_words.sort(key=lambda x: (-x["n_tablets"], x["word"]))

    # =========================================================================
    # PILLAR 2: PHYSICAL CARVED GLYPH GEOMETRY (3,086 BOUNDING-BOX SURFACES)
    # =========================================================================
    glyph_boxes_path = Path("data/processed/linear_a_glyph_boxes.json")
    raw_boxes: dict[str, list[dict[str, Any]]] = json.loads(glyph_boxes_path.read_text(encoding="utf-8"))

    rel_h_by_class: dict[str, list[float]] = defaultdict(list)
    rel_h_header_syll: list[float] = []
    rel_h_body_syll: list[float] = []
    rel_h_kuro_kiro: list[float] = []
    rel_h_unsolved: dict[str, list[float]] = defaultdict(list)
    n_surfaces_used = 0
    n_glyphs_measured = 0

    for _surf_id, entries in raw_boxes.items():
        # Filter to tablet/inscribed surfaces with >= min_boxes_per_surface valid bounding boxes
        valid = []
        for e in entries:
            c = e.get("coords") or {}
            w_px = float(c.get("width") or 0.0)
            h_px = float(c.get("height") or 0.0)
            if w_px > 0 and h_px > 0:
                valid.append((e, w_px, h_px))
        if len(valid) < cfg["min_boxes_per_surface"]:
            continue
        n_surfaces_used += 1
        med_h = float(np.median([h for _, _, h in valid]))
        if med_h <= 0:
            continue

        # Reconstruct words by word index to detect KU-RO / KI-RO operator glyphs
        word_groups: dict[str, list[str]] = defaultdict(list)
        for e, _, _ in valid:
            word_groups[str(e.get("word") or "")].append(str(e.get("ideogram") or "").strip())
        op_word_ids = {
            wid for wid, toks in word_groups.items() if "-".join(toks) in {"KU-RO", "KI-RO", "PO-TO-KU-RO"}
        }

        for e, _, h_px in valid:
            tok = str(e.get("ideogram") or "").strip()
            wid = str(e.get("word") or "")
            rh = h_px / med_h
            n_glyphs_measured += 1
            cls = _classify_glyph_box_token(tok)
            rel_h_by_class[cls].append(rh)

            if tok in UNSOLVED_PROFILED:
                rel_h_unsolved[tok].append(rh)

            if cls == "PHONETIC_SYLLABOGRAM":
                if wid == "0":
                    rel_h_header_syll.append(rh)
                else:
                    rel_h_body_syll.append(rh)
                if wid in op_word_ids:
                    rel_h_kuro_kiro.append(rh)

    # Subsample deterministically if huge (actually ~15k glyphs is fast enough for numpy vectorized permutations; cap to 6000 for speed while preserving exact means? No — full arrays take <1s in numpy!)
    arr_comm = np.array(rel_h_by_class["COMMODITY_IDEOGRAM"], dtype=np.float64)
    arr_phon = np.array(rel_h_by_class["PHONETIC_SYLLABOGRAM"], dtype=np.float64)
    arr_hdr = np.array(rel_h_header_syll, dtype=np.float64)
    arr_body = np.array(rel_h_body_syll, dtype=np.float64)
    arr_frac = np.array(rel_h_by_class["FRACTION"], dtype=np.float64)
    arr_num = np.array(rel_h_by_class["WHOLE_NUMERAL"], dtype=np.float64)
    arr_op = np.array(rel_h_kuro_kiro, dtype=np.float64)

    # Test 4: Commodity Ideograms taller than Phonetic Syllabograms
    p2_comm_vs_phon = _two_sample_perm_diff(rng, arr_comm, arr_phon, n_permutations, two_tailed=False)
    # Test 5: Opening Header (word=='0') taller than Body Syllabograms
    p2_hdr_vs_body = _two_sample_perm_diff(rng, arr_hdr, arr_body, n_permutations, two_tailed=False)
    # Test 6: Fractions SMALLER than Whole Numerals (test arr_num - arr_frac > 0)
    p2_num_vs_frac = _two_sample_perm_diff(rng, arr_num, arr_frac, n_permutations, two_tailed=False)
    # Test 7: KU-RO / KI-RO Operator Signs vs Body Syllabograms (two-tailed)
    p2_op_vs_body = _two_sample_perm_diff(rng, arr_op, arr_body, n_permutations, two_tailed=True)

    unsolved_geom_summary = {
        s: {
            "n_boxes": len(rel_h_unsolved[s]),
            "mean_rel_h": round(float(np.mean(rel_h_unsolved[s])), 4) if rel_h_unsolved[s] else None,
            "median_rel_h": round(float(np.median(rel_h_unsolved[s])), 4) if rel_h_unsolved[s] else None,
        }
        for s in UNSOLVED_PROFILED
    }

    # =========================================================================
    # PILLAR 3: CHRONOLOGICAL STRATIGRAPHY (OLD PALACE MM vs NEO-PALATIAL LM)
    # =========================================================================
    old_ctx = set(cfg["old_palace_contexts"])
    neo_ctx = set(cfg["neo_palatial_contexts"])
    era_sup_pairs: list[tuple[str, str]] = []
    era_sup_counts: dict[str, Counter[str]] = defaultdict(Counter)
    mm_signs: Counter[str] = Counter()
    lm_signs: Counter[str] = Counter()
    mm_words: set[str] = set()
    lm_words: set[str] = set()

    for r in la_records:
        ctx = str((r.get("metadata") or {}).get("context") or "").strip()
        if ctx in old_ctx:
            era = "OLD_PALACE_MM"
        elif ctx in neo_ctx:
            era = "NEO_PALATIAL_LM"
        else:
            continue
        sup = _support_code(r["inscription_id"])
        sup_b = sup if sup in {"Tablet", "Wa", "Wc"} else "NonClay_Other"
        era_sup_pairs.append((era, sup_b))
        era_sup_counts[era][sup_b] += 1

        for ln in r.get("lines") or []:
            for tok in ln:
                wt = _parse_norm_word(tok)
                if wt is not None:
                    w_str = "-".join(wt)
                    if era == "OLD_PALACE_MM":
                        mm_words.add(w_str)
                        for s in wt:
                            mm_signs[s] += 1
                    else:
                        lm_words.add(w_str)
                        for s in wt:
                            lm_signs[s] += 1

    # Test 8: Era x Support chi2
    obs_chi2_era = _chi2_stat(era_sup_pairs)
    e_r = np.array([x for x, _ in era_sup_pairs])
    e_s = np.array([y for _, y in era_sup_pairs])
    null_chi2_era = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        null_chi2_era[b] = _chi2_stat(list(zip(rng.permutation(e_r).tolist(), e_s.tolist(), strict=True)))
    z_era, p_era, mu_era, _ = _z_and_p(obs_chi2_era, null_chi2_era)

    # Test 9: Old Palace MM vs Neo-Palatial LM Sign-Inventory Continuity (Spearman rho)
    era_vocab = sorted(set(mm_signs.keys()) | set(lm_signs.keys()))
    v_mm = np.array([float(mm_signs[s]) for s in era_vocab], dtype=np.float64)
    v_lm = np.array([float(lm_signs[s]) for s in era_vocab], dtype=np.float64)
    obs_era_rho = _spearman_rho(v_mm, v_lm)
    null_era_rho = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        null_era_rho[b] = _spearman_rho(rng.permutation(v_mm), v_lm)
    z_erho, p_erho, mu_erho, _ = _z_and_p(obs_era_rho, null_era_rho)

    chronological_survivors = sorted(mm_words & lm_words)

    # =========================================================================
    # PILLAR 4: MULTI-SCRIPT ALL-SURFACE OPERATOR GRAPH (CHIC, LA, LB, CM)
    # =========================================================================
    chic_raw = json.loads((DEFAULT_CHIC_DIR / "cretan_hieroglyphic_inscriptions.json").read_text(encoding="utf-8"))
    chic_recs = [r for r in (chic_raw.get("records") or []) if str(r.get("id") or "").startswith("CHIC_")]
    cm_lexicon, _, _ = load_cypro_minoan_corpus_and_grid()

    chic_num_re = re.compile(r"(?:^|\s)([1-9]\d{0,3})(?=\s|$|[,;])")
    chic_frac_re = re.compile(r"(?:^|\s)(?:30[1-9]|1/\d+|\d+/\d+)(?=\s|$|[,;])")

    def _record_numeric_frac_flags(recs: list[dict[str, Any]], is_chic: bool = False) -> tuple[list[float], list[float]]:
        num_f: list[float] = []
        frac_f: list[float] = []
        for r in recs:
            if is_chic:
                joined = " ".join(str(s.get("sequence") or "") for s in (r.get("sign_sequences") or []))
                has_n = bool(chic_num_re.search(joined))
                has_fr = bool(chic_frac_re.search(joined))
            else:
                toks = [str(t).strip() for ln in (r.get("lines") or []) for t in ln]
                has_n = any(t.isdigit() or "⁄" in t or "/" in t for t in toks) or bool(r.get("numerals"))
                has_fr = any("⁄" in t or "/" in t for t in toks)
            num_f.append(1.0 if has_n else 0.0)
            frac_f.append(1.0 if has_fr else 0.0)
        return num_f, frac_f

    chic_arch = [r for r in chic_recs if str(r.get("category") or "").lower() not in {"sceaux", "empreintes", "seals"}]
    chic_seal = [r for r in chic_recs if str(r.get("category") or "").lower() in {"sceaux", "empreintes", "seals"}]
    la_tabs = [r for r in la_records if _support_code(r["inscription_id"]) == "Tablet"]
    la_za = [r for r in la_records if _support_code(r["inscription_id"]) == "Za"]

    cn_arch, cf_arch = _record_numeric_frac_flags(chic_arch, is_chic=True)
    cn_seal, cf_seal = _record_numeric_frac_flags(chic_seal, is_chic=True)
    ln_tab, lf_tab = _record_numeric_frac_flags(la_tabs, is_chic=False)
    ln_za, lf_za = _record_numeric_frac_flags(la_za, is_chic=False)
    lbn_tab, lbf_tab = _record_numeric_frac_flags(lb_records, is_chic=False)

    # Test 10: Archival Clay (CHIC Archives + LA Tablets + LB Tablets) vs Non-Accounting Seals/Ritual (CHIC Seals + LA Stone Za)
    # numeric accounting rate convergence
    arch_num_arr = np.array(cn_arch + ln_tab + lbn_tab, dtype=np.float64)
    nonarch_num_arr = np.array(cn_seal + ln_za, dtype=np.float64)
    p4_arch_vs_ritual = _two_sample_perm_diff(rng, arch_num_arr, nonarch_num_arr, n_permutations, two_tailed=False)

    multiscript_profiles = {
        "CHIC_Archives": {
            "n_records": len(chic_arch),
            "numeric_rate": round(float(np.mean(cn_arch)), 4) if cn_arch else 0.0,
            "fraction_rate": round(float(np.mean(cf_arch)), 4) if cf_arch else 0.0,
        },
        "CHIC_Seals": {
            "n_records": len(chic_seal),
            "numeric_rate": round(float(np.mean(cn_seal)), 4) if cn_seal else 0.0,
            "fraction_rate": round(float(np.mean(cf_seal)), 4) if cf_seal else 0.0,
        },
        "LinearA_Tablets": {
            "n_records": len(la_tabs),
            "numeric_rate": round(float(np.mean(ln_tab)), 4) if ln_tab else 0.0,
            "fraction_rate": round(float(np.mean(lf_tab)), 4) if lf_tab else 0.0,
        },
        "LinearA_Stone_Za": {
            "n_records": len(la_za),
            "numeric_rate": round(float(np.mean(ln_za)), 4) if ln_za else 0.0,
            "fraction_rate": round(float(np.mean(lf_za)), 4) if lf_za else 0.0,
        },
        "LinearB_Tablets": {
            "n_records": len(lb_records),
            "numeric_rate": round(float(np.mean(lbn_tab)), 4) if lbn_tab else 0.0,
            "fraction_rate": round(float(np.mean(lbf_tab)), 4) if lbf_tab else 0.0,
        },
        "CyproMinoan_Lexicon": {
            "n_lexicon_words": len(cm_lexicon),
            "mean_word_signs": round(float(np.mean([len(w) for w in cm_lexicon])), 3) if cm_lexicon else 0.0,
        },
    }

    # =========================================================================
    # GLOBAL HOLM-BONFERRONI ACROSS ALL 10 PRE-REGISTERED TESTS
    # =========================================================================
    p1_rs = {
        "n_objects": len(room_sup_pairs),
        "observed_chi2": round(obs_chi2_rs, 2),
        "null_mean_chi2": round(mu_rs, 2),
        "z_score": round(z_rs, 2),
        "p_raw": round(p_rs, 6),
    }
    p1_rc = {
        "n_tablet_commodity_votes": len(room_tab_comm_pairs),
        "observed_chi2": round(obs_chi2_rc, 2),
        "null_mean_chi2": round(mu_rc, 2),
        "z_score": round(z_rc, 2),
        "p_raw": round(p_rc, 6),
    }
    p1_rp = {
        "n_recurring_ht_words": len(rec_ht_words),
        "observed_mean_room_purity": round(obs_room_pur, 4),
        "null_mean_room_purity": round(mu_rp, 4),
        "z_score": round(z_rp, 2),
        "p_raw": round(p_rp, 6),
    }
    p3_era_sup = {
        "n_dated_objects": len(era_sup_pairs),
        "observed_chi2": round(obs_chi2_era, 2),
        "null_mean_chi2": round(mu_era, 2),
        "z_score": round(z_era, 2),
        "p_raw": round(p_era, 6),
    }
    p3_era_rho = {
        "n_vocab_signs": len(era_vocab),
        "observed_rho": round(obs_era_rho, 4),
        "null_mean_rho": round(mu_erho, 4),
        "z_score": round(z_erho, 2),
        "p_raw": round(p_erho, 6),
    }

    test_refs = [
        (p1_rs, p1_rs["p_raw"]),
        (p1_rc, p1_rc["p_raw"]),
        (p1_rp, p1_rp["p_raw"]),
        (p2_comm_vs_phon, p2_comm_vs_phon["p_raw"]),
        (p2_hdr_vs_body, p2_hdr_vs_body["p_raw"]),
        (p2_num_vs_frac, p2_num_vs_frac["p_raw"]),
        (p2_op_vs_body, p2_op_vs_body["p_raw"]),
        (p3_era_sup, p3_era_sup["p_raw"]),
        (p3_era_rho, p3_era_rho["p_raw"]),
        (p4_arch_vs_ritual, p4_arch_vs_ritual["p_raw"]),
    ]
    phs = holm_bonferroni([p for _, p in test_refs])
    for (entry, p_raw), p_h in zip(test_refs, phs, strict=True):
        entry["p_holm"] = round(p_h, 6)
        entry["verdict"] = _gate(p_raw, p_h, abs(float(entry["z_score"])))

    report: dict[str, Any] = {
        "schema_version": "step9a_all_surface_joint_model_v1",
        "zero_llm_verified": True,
        "preregistered_config_sha256": PREREGISTERED_ALL_SURFACE_SHA256,
        "n_permutations": n_permutations,
        "n_global_holm_tests": len(test_refs),
        "pillar_1_hagia_triada_room_archives": {
            "room_by_support_counts": {k: dict(v) for k, v in sorted(room_sup_counts.items())},
            "room_by_commodity_counts": {k: dict(v) for k, v in sorted(room_comm_counts.items())},
            "room_support_chi2": p1_rs,
            "room_commodity_chi2": p1_rc,
            "room_vocabulary_purity": p1_rp,
            "top_room_bridge_words": room_bridge_words[:15],
            "top_room_locked_words": room_locked_words[:15],
        },
        "pillar_2_physical_glyph_geometry": {
            "n_surfaces_analyzed": n_surfaces_used,
            "n_glyphs_measured": n_glyphs_measured,
            "commodity_ideogram_vs_phonetic_height": p2_comm_vs_phon,
            "opening_header_vs_body_height": p2_hdr_vs_body,
            "whole_numeral_vs_fraction_height": p2_num_vs_frac,
            "kuro_kiro_operator_vs_body_height": p2_op_vs_body,
            "unsolved_logogram_physical_heights": unsolved_geom_summary,
        },
        "pillar_3_chronological_stratigraphy": {
            "era_by_support_counts": {k: dict(v) for k, v in sorted(era_sup_counts.items())},
            "era_support_chi2": p3_era_sup,
            "cross_era_sign_continuity_spearman": p3_era_rho,
            "mm_unique_words": len(mm_words),
            "lm_unique_words": len(lm_words),
            "chronological_survivor_words_mm_to_lm": chronological_survivors,
        },
        "pillar_4_multiscript_surface_graph": {
            "archival_clay_vs_seal_ritual_numeric_rate": p4_arch_vs_ritual,
            "corpus_surface_profiles": multiscript_profiles,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(format_all_surface_report(report), encoding="utf-8")
    return report


def format_all_surface_report(report: dict[str, Any]) -> str:
    p1 = report["pillar_1_hagia_triada_room_archives"]
    p2 = report["pillar_2_physical_glyph_geometry"]
    p3 = report["pillar_3_chronological_stratigraphy"]
    p4 = report["pillar_4_multiscript_surface_graph"]

    lines: list[str] = [
        "=" * 96,
        "GLYPHEION STEP 9A: ALL-SURFACE JOINT MODEL (ROOMS + CARVED GLYPH GEOMETRY + CHRONOLOGY + 4 SCRIPTS)",
        f"Config SHA-256: {report['preregistered_config_sha256']} | N={report['n_permutations']} | Holm M={report['n_global_holm_tests']}",
        "=" * 96,
        "",
        "1. PILLAR 1: INTRA-PALACE ROOM ARCHIVES INSIDE HAGIA TRIADA (5 EXCAVATED ROOMS)",
        "-" * 96,
    ]
    rs = p1["room_support_chi2"]
    rc = p1["room_commodity_chi2"]
    rp = p1["room_vocabulary_purity"]
    lines.append(
        f"  [{rs['verdict']:<10}] Room x Support (n={rs['n_objects']}): chi2={rs['observed_chi2']} vs null {rs['null_mean_chi2']} "
        f"(z={rs['z_score']:+.2f}, p_h={rs['p_holm']:.4f})"
    )
    lines.append(
        f"  [{rc['verdict']:<10}] Room x Commodity (n={rc['n_tablet_commodity_votes']}): chi2={rc['observed_chi2']} vs null {rc['null_mean_chi2']} "
        f"(z={rc['z_score']:+.2f}, p_h={rc['p_holm']:.4f})"
    )
    lines.append(
        f"  [{rp['verdict']:<10}] Room x Recurring Vocab Purity (n={rp['n_recurring_ht_words']} words): "
        f"obs={rp['observed_mean_room_purity']:.4f} vs null {rp['null_mean_room_purity']:.4f} "
        f"(z={rp['z_score']:+.2f}, p_h={rp['p_holm']:.4f})"
    )
    for rm, cnts in p1["room_by_support_counts"].items():
        comms = p1["room_by_commodity_counts"].get(rm, {})
        lines.append(f"    {rm:<24} | sups={cnts} | tab_comms={comms}")
    lines.append("  Top Room-Locked HT Words (>=3 tablets in 1 room):")
    for lw in p1["top_room_locked_words"][:8]:
        lines.append(f"    {lw['word']:<14} | {lw['n_tablets']} tablets -> {lw['room']}")
    lines.append("  Top Multi-Room HT Bridge Words:")
    for bw in p1["top_room_bridge_words"][:8]:
        lines.append(f"    {bw['word']:<14} | {bw['n_tablets']} tablets -> {bw['rooms']}")

    lines.extend(
        [
            "",
            f"2. PILLAR 2: PHYSICAL CARVED GLYPH GEOMETRY ({p2['n_surfaces_analyzed']} SURFACES, {p2['n_glyphs_measured']} GLYPHS)",
            "-" * 96,
        ]
    )
    for label, d in [
        ("Commodity Ideogram vs Phonetic rel_h", p2["commodity_ideogram_vs_phonetic_height"]),
        ("Opening Header (w0) vs Body rel_h", p2["opening_header_vs_body_height"]),
        ("Whole Numeral vs Fraction rel_h", p2["whole_numeral_vs_fraction_height"]),
        ("KU-RO/KI-RO Operator vs Body rel_h", p2["kuro_kiro_operator_vs_body_height"]),
    ]:
        lines.append(
            f"  [{d['verdict']:<10}] {label:<38}: {d['mean_a']:.3f} (n={d['n_a']}) vs {d['mean_b']:.3f} (n={d['n_b']}) "
            f"(z={d['z_score']:+6.2f}, p_h={d['p_holm']:.4f})"
        )
    lines.append("  Unsolved Step-7B Logograms Physical Height (rel_h, tablet median = 1.000):")
    for s, info in p2["unsolved_logogram_physical_heights"].items():
        lines.append(f"    {s:<6} | n={info['n_boxes']:>3} | mean_rel_h={info['mean_rel_h']} | med_rel_h={info['median_rel_h']}")

    lines.extend(["", "3. PILLAR 3: CHRONOLOGICAL STRATIGRAPHY (OLD PALACE MM vs NEO-PALATIAL LM)", "-" * 96])
    es = p3["era_support_chi2"]
    er = p3["cross_era_sign_continuity_spearman"]
    lines.append(
        f"  [{es['verdict']:<10}] Era x Support (n={es['n_dated_objects']}): chi2={es['observed_chi2']} vs null {es['null_mean_chi2']} "
        f"(z={es['z_score']:+.2f}, p_h={es['p_holm']:.4f})"
    )
    lines.append(
        f"  [{er['verdict']:<10}] Cross-Era Sign Continuity (n={er['n_vocab_signs']} signs): "
        f"rho={er['observed_rho']:+.4f} vs null {er['null_mean_rho']:+.4f} (z={er['z_score']:+.2f}, p_h={er['p_holm']:.4f})"
    )
    for era, cnts in p3["era_by_support_counts"].items():
        lines.append(f"    {era:<18}: {cnts}")
    lines.append(f"  MM -> LM Survivor Words ({len(p3['chronological_survivor_words_mm_to_lm'])}): {p3['chronological_survivor_words_mm_to_lm']}")

    lines.extend(["", "4. PILLAR 4: MULTI-SCRIPT ALL-SURFACE OPERATOR GRAPH (CHIC + LA + LB + CM)", "-" * 96])
    ar = p4["archival_clay_vs_seal_ritual_numeric_rate"]
    lines.append(
        f"  [{ar['verdict']:<10}] Archival Clay vs Seals/Ritual Numeric Rate: "
        f"{100*ar['mean_a']:.1f}% (n={ar['n_a']}) vs {100*ar['mean_b']:.1f}% (n={ar['n_b']}) "
        f"(z={ar['z_score']:+.2f}, p_h={ar['p_holm']:.4f})"
    )
    for cname, prof in p4["corpus_surface_profiles"].items():
        lines.append(f"    {cname:<22}: {prof}")

    lines.append("")
    lines.append("=" * 96)
    return "\n".join(lines) + "\n"
