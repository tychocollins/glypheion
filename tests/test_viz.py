"""Tests for Phase 4 visual artifacts and standalone 3D Glyph Galaxy."""

from __future__ import annotations

from pathlib import Path

from PIL import Image


def test_visual_artifacts_rendered_and_nonempty() -> None:
    for png_path in (
        Path("outputs/linear_b_validation_grid.png"),
        Path("outputs/ht13_tablet_decoded_overlay.png"),
        Path("metrics/linear_b_confusion_heatmap.png"),
    ):
        assert png_path.exists(), f"Missing {png_path}"
        with Image.open(png_path) as img:
            w, h = img.size
            assert w >= 1000 and h >= 900

    for html_path in (Path("outputs/glyph_galaxy.html"), Path("demo/index.html")):
        assert html_path.exists(), f"Missing {html_path}"
        text = html_path.read_text(encoding="utf-8")
        assert '<meta name="color-scheme" content="dark">' in text
        assert "GLYPHEION // 3D LINEAR A GLYPH GALAXY" in text
        assert "const DATA =" in text
