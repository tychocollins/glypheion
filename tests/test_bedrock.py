"""Phase 8 tests: Exhaustive Bedrock Decipherment (Wanderwort split, CHIC bridge, HT economy, Shannon ceiling)."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

BEDROCK_JSON = Path("data/processed/linear_a_bedrock.json")
BEDROCK_PNG = Path("outputs/minoan_bedrock_synthesis.png")


def test_bedrock_json_scientific_gates() -> None:
    """Verify Phase 8 bedrock JSON contains all 4 exhaustive tests with valid permutation gates."""
    assert BEDROCK_JSON.exists(), "Run `glypheion bedrock` before testing Phase 8 outputs."
    data = json.loads(BEDROCK_JSON.read_text(encoding="utf-8"))

    # 1. Wanderwort vs. Isolate Core Split
    lw = data["loanword_vs_isolate_split"]
    assert lw["n_permutations"] >= 2000
    assert lw["trade_vessel_count"] >= 10
    assert lw["vessel_only_count"] >= 6
    assert lw["core_ritual_count"] >= 10
    assert len(lw["trade_vessel_results"]) == 6
    assert len(lw["core_ritual_results"]) == 6
    # Verify core ritual fails strict p < 0.01 across all strata (isolate floor!)
    assert all(r["p_value"] >= 0.01 for r in lw["core_ritual_results"])

    # 2. Cretan Hieroglyphic (CHIC) Bridge
    ch = data["cretan_hieroglyphic_bridge"]
    csum = ch["corpus_summary"]
    assert csum["chic_records_parsed"] >= 300
    assert csum["high_conf_homomorphs"] >= 20
    assert ch["graphic_homomorph_continuity_test"]["n_permutations"] >= 2000
    assert set(ch["register_profiles"].keys()) == {
        "CHIC_Seals",
        "CHIC_Archives_Bars",
        "LinearA_Admin",
        "LinearA_Za_Ritual",
    }

    # 3. Hagia Triada Palace Economy & Ration Parity
    ec = data["hagia_triada_palace_economy"]
    assert ec["summary"]["ht_admin_tablets"] >= 150
    assert ec["summary"]["kiro_entities_traced_cross_tablet"] >= 8
    ratios = {r["commodity_pair"]: r for r in ec["commodity_ration_ratios"]}
    assert "GRA : OLE" in ratios
    assert ratios["GRA : OLE"]["p_value"] < 0.01
    ht13_entities = {e["entity"] for e in ec["ht13_entity_roles"]}
    for required in ("KA-U-DE-TA", "RE-ZA", "TE-TU", "TE-KI", "KU-ZU-NI", "DA-SI-*118", "I-DU-NE-SI"):
        assert required in ht13_entities

    # 4. Empirical Shannon Decipherability Ceiling
    sh = data["shannon_decipherability_ceiling"]
    curve = sh["downsampling_curve"]
    assert len(curve) >= 6
    # Accuracy should rise substantially from 250 tablets to full 5,832 Linear B tablets
    assert curve[-1]["blind_vowel_accuracy_mean"] > curve[0]["blind_vowel_accuracy_mean"] + 0.15
    law = sh["fitted_learning_law"]
    assert law["r_squared"] > 0.85
    assert law["threshold_85_tokens"] is not None
    assert law["threshold_85_tokens"] > sh["linear_b_full_reference"]["total_tokens"]


def test_bedrock_figure_exists() -> None:
    """Verify high-resolution Phase 8 flagship figure exists."""
    assert BEDROCK_PNG.exists()
    with Image.open(BEDROCK_PNG) as im:
        assert im.width >= 1400
        assert im.height >= 1000
