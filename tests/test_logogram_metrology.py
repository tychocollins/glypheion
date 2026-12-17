"""Unit tests for Step 7B blind-calibrated unsolved logogram metrology classifier."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from glypheion.logogram_metrology import PREREGISTERED_LOGOGRAM_SHA256

FORBIDDEN_LLM_MODULES = (
    "openai",
    "anthropic",
    "google.genai",
    "google.generativeai",
    "litellm",
    "langchain",
    "transformers",
)


def test_step7b_module_zero_llm() -> None:
    src = Path("glypheion/logogram_metrology.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(m) for m in FORBIDDEN_LLM_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(m) for m in FORBIDDEN_LLM_MODULES)


def test_saved_step7b_logogram_metrology_integrity() -> None:
    path = Path("data/processed/step7b_logogram_metrology.json")
    assert path.exists(), "Run `glypheion audit-logograms` first"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["zero_llm_verified"] is True
    assert data["preregistered_config_sha256"] == PREREGISTERED_LOGOGRAM_SHA256

    # Pillar 1: 3-regime blind calibration CONFIRMED; dry-vs-liquid auto-disabled
    p1 = data["pillar_1_blind_calibration"]
    assert p1["three_regime_calibration"]["verdict"] == "CONFIRMED"
    assert p1["dry_vs_liquid_axis_enabled"] is False

    # Pillar 2 & 3: *308 -> FINE_FRACTIONAL (100% frac) & *304 -> MEASURED_BULK (SUGGESTIVE);
    # *301 flagged as sealing-nodule stamp (NULL)
    by_sign = {p["sign"]: p for p in data["pillar_2_unsolved_logograms"]["profiles"]}
    assert by_sign["*308"]["nearest_calibrated_regime"] == "FINE_FRACTIONAL"
    assert by_sign["*308"]["fraction_rate"] == 1.0
    assert by_sign["*308"]["metrology_verdict"] == "SUGGESTIVE"

    assert by_sign["*304"]["nearest_calibrated_regime"] == "MEASURED_BULK"
    assert by_sign["*304"]["metrology_verdict"] == "SUGGESTIVE"

    assert by_sign["*301"]["is_mostly_sealing_nodules"] is True
    assert by_sign["*301"]["metrology_verdict"] == "NULL"
