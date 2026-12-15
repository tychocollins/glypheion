# GLYPHEION

**Strictly empirical computational decipherment, tablet computer vision, and statistical epigraphy for Bronze Age Aegean scripts (Linear A, Linear B, and Cretan Hieroglyphic).**

> **Core Scientific Rule — Zero LLM Hallucinations:**  
> GLYPHEION never prompts an LLM (OpenAI, Claude, Gemini, etc.) to guess, translate, or interpret ancient scripts. Every discovery across all 8 phases is deterministic mathematics, computer vision, or unsupervised sequence modeling—gated by a **zero-leakage blind Linear B control benchmark** and **1,000–2,000-shuffle Monte Carlo permutation tests**.

![HT 13 Tablet CV Scanner & Minoan Ledger Solver](outputs/ht13_tablet_decoded_overlay.png)

---

## Executive Summary: What Passed vs. What Failed Our Permutation Gates

### Verified Positive Findings
| Phase | Empirical Finding | Metric / Effect Size | Gate / Proof |
| :--- | :--- | :--- | :--- |
| **Phase 2** | **Blind Linear B 5-Vowel Ventris Grid** (`mwenge/linearb.xyz`, 5,832 tablets) | **`71.4%`** (`50/70` signs), `190` Kober triplets | **`z = +13.44σ`, `p = 0.000999`** (AST + UUID scramble invariant) |
| **Phase 2** | **Blind MIT CSAIL `NeuroDecipher` Benchmark** (`919` cognates) | **`67.7%`** 5-vowel grid | **`z = +11.14σ`, `p = 0.000999`** |
| **Phase 3** | **`HT 13` Chipped-Clay Algebra Solve** (`131` vs `130.5` discrepancy) | **`x(RE-ZA) = 5`** (`J` cancels identically) | Exact rational arithmetic (`5+56+27.5+18+19+5 = 130.5`) |
| **Phase 3** | **Independent Minoan Fraction Derivation** | `J = 1/2` (`HT 104`), `B = 1/5` (`HT 27a`: `L2+B<1`) | Exact linear constraints (reproduces Corazza et al. 2020) |
| **Phase 3** | **Broken-Clay Lacuna Inpainting** (SigLA certainty-masked) | **`44.1%` Top-5** Markov+Skip-Frame (**`43.3%`** ensemble; `18.8%` Top-1) | Beats PyTorch Transformer (`20.0%` Top-5) & unigram (`19.7%`) |
| **Phase 5** | **Linear A ↔ Knossos Linear B City Locks** | `13` exact `≥3`-sign anchors (`PA-I-TO` 47 KN / 0 Mainland) | **`z = +8.72σ`, `p = 0.000999`** |
| **Phase 5** | **Productive Minoan Suffixes & Prefixes** | `-JA, -TE, -RA, -RO, -ME, -RE` & `A-, I-, SI-, QE-` | Suffix **`+11.09σ`**, Prefix **`+6.72σ`** (`p = 0.000999`) |
| **Phase 6** | **7-Slot `Za` Stone Libation Prayer MSA** | **`100%`** syntactic order concordance across sanctuaries | **`z = +6.76σ`, `p = 0.0005`** + lockstep `JA- → A-` agreement |
| **Phase 7** | **MDL Minoan Grammar Compression** (`944` clean words) | **`+275.04 bits`** saved (`15` prefixes, `18` suffixes, `118` paradigms) | **`z = +5.91σ`, `p = 0.000999`** (vs. `+86.0b` null) |
| **Phase 7** | **`HT 13` Header Physics (`KA-U-DE-TA · VIN · TE`)** | Clusters directly with `SA-RA₂` (**Standardized Ration Disbursement**) | Silhouette `0.283` vs `0.169` (**`z = +3.44σ`, `p = 0.0050`**) |
| **Phase 7** | **Minoan Back-Vowel Merger (`o/u` Neutralization)** | Word-final `-o`: **`3.0%`** LA vs **`47.9%`** LB (`44.8 pp` gap) | **`p = 0.0005`** (`N = 2,000` shuffles) |
| **Phase 8** | **Trade *Wanderwort* Vessel Stratum (`HT 31/38`)** | Pure vessels vs Pooled Med. *Wanderwort*: **`z = +2.14σ`** | **`p = 0.0025`** (`<0.005`); broad trade Hurrian **`p = 0.0055`** |
| **Phase 8** | **Hagia Triada Standardized Ration Parity** | **`GRA : OLE` `r = +0.866`** (`2:1`); `GRA : NI` `r = +0.720` (`2:1`) | **`p = 0.0030`** (`GRA:OLE`), `p = 0.0110` (`GRA:NI`) |
| **Phase 8** | **Empirical Shannon Decipherability Ceiling** | Linear B downsampling: **`R² = 0.976`** (`+22.5%` / decade) | At LA's `5,948` tok: **`49.0%` acc & `0.0` Kober triplets**; `85%` lock needs **`~239k` tok (`40.2×`)** |

### Explicit Negative Controls (Failed Our Permutation Gates)
| Hypothesis Tested | Empirical Result | Gate Decision |
| :--- | :--- | :--- |
| **Pure Non-Toponym Language-Family Dictionary Match** (`n = 29`, place names removed) | Pre-Greek `p = 0.1254`, NW Semitic `p = 0.1129`, Anatolian `p = 0.0815`, Egyptian `p = 0.3968`, Hurrian `p = 0.0155` | **REJECTED (`p ≥ 0.01`)** — Phase 6's `p = 0.0060` was driven by Cretan toponyms (`Ida`, `Dikte`, `Phaistos`, `p = 0.0105`) |
| **Indigenous Core Domestic & `Za` Ritual External Affinity** (`n = 16`) | Pre-Greek `p = 0.1299`, Anatolian `p = 0.1529`, Hurrian `p = 0.5437`, NW Semitic `p = 0.7536`, Wanderwort `p = 1.0000` | **REJECTED** — confirms an indigenous Aegean isolate core |
| **Wildcard Mystery Sign Sound Values** (`*118`, `*301`, `*22`, `*79/ZU`, `*86`) | `*301 p_FWER = 0.0749`, `*79/ZU p = 0.2488`, `*86 p = 0.4096`, `*118 p = 0.7682`, `*22 p = 0.9301` | **REJECTED [NULL]** — mystery signs kept undeciphered |
| **CHIC Cretan Hieroglyphic → Linear A Graphic Sequence Collisions** (`331` CHIC records) | `4` exact 2-sign hits vs `3.07 ± 1.72` null (`z = +0.54σ`, `p = 0.3653`); `0` hits of length `≥ 3` | **REJECTED [NULL]** — blocked on unmapped `CH 044` (`044-049`, `71×`) |
| **Stem-to-Suffix Vowel Harmony & CV Reduplication** | Vowel harmony `MI = 0.018b, p = 0.2499`; reduplication `4.1%` (`z = -0.6σ`) | **REJECTED [NULL]** |

---

## Visual Overview

| Blind Linear B Control (`+13.44σ`) | Bedrock Synthesis & Shannon Ceiling (`R² = 0.976`) |
| :---: | :---: |
| ![Blind Linear B Validation Grid](outputs/linear_b_validation_grid.png) | ![Phase 8 Bedrock Synthesis](outputs/minoan_bedrock_synthesis.png) |

| Cretan Bridge & `HT 13` Network (`+8.72σ`) | MDL Grammar, Headers & Non-Toponym Audit |
| :---: | :---: |
| ![Cretan Bridge Network](outputs/cretan_bridge_network.png) | ![Minoan Grammar and Lexicon](outputs/minoan_grammar_and_lexicon.png) |

---

## Interactive Research Microsite (`docs/`)

The `docs/` folder contains a zero-build-step interactive dark-mode research microsite featuring:
- Interactive clickable **`HT 13` Wine Ledger Explorer**
- Zoomable high-resolution figure lightbox across all 6 publication renders
- Searchable & filterable **100-Word Empirical Minoan Functional Lexicon**
- Embedded interactive **3D Linear A Glyph Galaxy** (`docs/glyph_galaxy.html`)
- Collapsible **What Failed Our Permutation Gates** transparency drawer

### Preview Locally
```bash
python3 -m http.server -d docs 8000
# Open http://localhost:8000
```

### Deploy to Vercel or GitHub Pages
- **Vercel:** Included [`vercel.json`](vercel.json) sets `"outputDirectory": "docs"`. Connect the repository in Vercel or run `vercel --prod` for instant deployment.
- **GitHub Pages:** In repository **Settings → Pages**, set Source to **Deploy from a branch** → `main` → `/docs`.

---

## Quick-Start Reproduction (All 8 Phases)

```bash
# 1. Install in a Python 3.11+ virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Phase 1 — Ingest open-access Aegean corpora (Linear A, Linear B, SigLA, MIT NeuroDecipher, CHIC)
glypheion ingest

# 3. Phase 2 — Blind Linear B ground-truth benchmark (zero phonetic labels + MIT NeuroDecipher)
glypheion benchmark linear-b --n-permutations 1000

# 4. Phase 3 — Linear A allograph merger, SigLA-masked lacuna inpainter & Minoan ledger solver
glypheion analyze

# 5. Phase 5 — Cross-corpus Linear A <-> Knossos Linear B bridge & HT 13 cliques
glypheion bridge --n-permutations 1000

# 6. Phase 6 — Za libation formula MSA, semantic strata & 7-feature typological fingerprint
glypheion decipher --n-permutations 2000

# 7. Phase 7 — Pre-Greek non-toponym audit, header accounting physics, MDL grammar & 100-word lexicon
glypheion lexicon --n-permutations 2000

# 8. Phase 8 — Trade Wanderwort split, CHIC Hieroglyphic bridge, HT economy & Shannon ceiling
glypheion bedrock --n-permutations 2000

# 9. Render all 6 publication PNGs + interactive 3D Glyph Galaxy & print full report
glypheion render
glypheion report

# 10. Run strict zero-leakage & scientific gate test suite (23 tests)
ruff check glypheion tests
pytest -v
```

---

## Repository Structure

```text
glypheion/
├── data/
│   ├── schema.py              # Normalized corpus Pydantic/dataclass schema
│   ├── ingest.py              # Reproducible GitHub corpus fetchers & parsers
│   └── sigla.py               # SigLA certainty, erasure & paleography index
├── benchmarks/
│   └── blind_kober_ventris.py # Zero-leakage blind Linear B & MIT NeuroDecipher gate
├── engine/
│   ├── allograph.py           # ResNet-18 + context allographs with same-scribe minimal-pair veto
│   ├── inpaint.py             # SigLA-masked Bidirectional Markov + Skip-Frame + Transformer
│   ├── accounting.py          # Exact rational KU-RO/KI-RO & Minoan fraction solver
│   ├── cross_reference.py     # Phase 5 Linear A <-> Knossos Linear B bridge & HT 13 graph
│   ├── deep_decipher.py       # Phase 6 Za MSA, semantic strata & typological fingerprint
│   ├── minoan_lexicon.py      # Phase 7 non-toponym audit, header physics, MDL grammar, LOOCV
│   └── bedrock.py             # Phase 8 Wanderwort split, CHIC bridge, HT economy, Shannon ceiling
├── viz/
│   └── render_demo.py         # All 6 dark-mode publication figures + 3D Glyph Galaxy HTML
└── cli.py                     # Typer CLI (`glypheion`)
docs/                          # Zero-build static research microsite (Vercel / GitHub Pages ready)
outputs/                       # Rendered high-resolution PNG figures & glyph_galaxy.html
tests/                         # 23 deterministic unit tests incl. AST + UUID zero-leakage audit
```

---

## Open-Access Data Sources & Acknowledgments
- **Linear A Corpus & Drawings:** [`mwenge/lineara.xyz`](https://github.com/mwenge/lineara.xyz) (GORILA digitized inscriptions, tablet photos, facsimiles, and glyph bounding boxes).
- **Linear B Ground-Truth Control:** [`mwenge/linearb.xyz`](https://github.com/mwenge/linearb.xyz) (`5,832` inscriptions) and MIT CSAIL [`j-luo93/NeuroDecipher`](https://github.com/j-luo93/NeuroDecipher) (`linear_b-greek.cog`).
- **Linear A Paleography & Certainty Masks:** SigLA (`sigla.phis.me`) and [`ryanpavlicek/pyaegean`](https://github.com/ryanpavlicek/pyaegean).
- **Reconciled Corpus & Digitized CHIC Cretan Hieroglyphic Records:** [`plasma-ai/kaphtor`](https://github.com/plasma-ai/kaphtor) (Apache-2.0; Olivier & Godart 1996 CHIC inscriptions & Ferrara, Montecchi & Valério 2022 / Davis 2024 graphic homomorph tables — GLYPHEION uses strictly the raw inscription & paleographic tables, independent of Semitic translation proposals).
