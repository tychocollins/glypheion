# GLYPHEION

**An open-source, unsupervised AI pipeline for ancient tablet segmentation, allograph clustering, and lost-script decipherment.**

Live interactive explorer: **[glypheion.vercel.app](https://glypheion.vercel.app)**

> **Core Engineering Rule — Zero LLM Guessing:**  
> GLYPHEION never prompts an LLM (OpenAI, Claude, Gemini, etc.) to translate or interpret ancient scripts. Every module is deterministic mathematics, computer vision, or unsupervised sequence modeling—verified blind on a deciphered control script (Linear B) and gated by 1,000–2,000-shuffle permutation tests.

---

## How the Pipeline Works (Script-Agnostic Architecture)

GLYPHEION treats any undeciphered script as a structured vision, graph, and statistical inference problem:

1. **Tablet Vision & Allograph Clustering (`glypheion/engine/allograph.py`, `viz/`)**  
   Segments carved glyphs from tablet photographs and facsimiles, fuses ResNet-18 visual topology with contextual sign embeddings, and applies a same-scribe minimal-pair veto to detect handwriting variants (allographs) without merging distinct letters.
2. **Blind Ground-Truth Verification Gate (`glypheion/benchmarks/blind_kober_ventris.py`)**  
   Before touching an undeciphered script, strips all known phonetic labels from a deciphered control corpus (`Linear B`, 5,832 tablets + MIT CSAIL `NeuroDecipher`) and proves the engine recovers real linguistic structure blind (verified invariant under random UUID symbol scrambling).
3. **Unsupervised Structure, Inpainting & Accounting (`glypheion/engine/`)**  
   Discovers inflectional prefixes/suffixes via two-part Minimum Description Length (MDL), aligns ritual/formulaic sentences via Multiple Sequence Alignment (MSA), restores broken clay lacunae with certainty-masked Markov + Skip-Frame models, and solves accounting totals/fractions via exact rational linear algebra.
4. **Permutation Gates & Information-Theoretic Limits (`bedrock.py`)**  
   Tests every candidate cross-script anchor, loanword stratum, and mystery-sign match against 1,000–2,000 null shuffles—publishing both discoveries and explicit negative controls, plus an empirical corpus-size curve measuring the minimum text required for blind decipherment.

---

## Script Coverage & Roadmap

| Script | Status | Corpus Size | Role in GLYPHEION |
| :--- | :--- | :--- | :--- |
| **Linear B** (Mycenaean Greek) | ✅ Verified | `5,832` tablets + `919` MIT cognates | Blind ground-truth control (`71.4%` 5-vowel grid, `+13.44σ`) |
| **Linear A** (Minoan Crete) | ✅ Case Study #1 | `1,721` inscriptions (`~5,948` tokens) | Full 8-phase structural, paleographic, and economic analysis |
| **Cretan Hieroglyphic** (CHIC) | ✅ Cross-Script Test | `331` seals & archival clay bars | Graphic homomorph & register comparison against Linear A |
| **Proto-Elamite / Cypro-Minoan / Indus** | 🔜 Planned | Open CDLI / corpus feeds | Next undeciphered targets for the same zero-LLM pipeline |

---

## Case Study #1: Bronze Age Aegean Benchmark (Linear B, Linear A & CHIC)

| Blind Linear B Control (`+13.44σ`) | Bedrock Synthesis & Shannon Ceiling (`R² = 0.976`) |
| :---: | :---: |
| ![Blind Linear B Validation Grid](outputs/linear_b_validation_grid.png) | ![Phase 8 Bedrock Synthesis](outputs/minoan_bedrock_synthesis.png) |

### Key Verified Findings
- **Blind Linear B Sanity Check:** `71.4%` 5-vowel grid reconstruction (`50/70` signs, `z = +13.44σ`, `p = 0.000999`, `190` Kober triplets) and `67.7%` (`+11.14σ`) on MIT CSAIL `NeuroDecipher`, passing both static AST and dynamic UUID-scramble zero-leakage tests.
- **Minoan Grammar & Back-Vowel Merger:** Two-part MDL compresses 944 clean Linear A words into `15` prefixes + roots + `18` suffixes (`+275.04 bits`, `z = +5.91σ`, `p = 0.000999`, `118` paradigms). Linear A uses word-final `-o` only `3.0%` of the time vs. `47.9%` in Linear B (`p = 0.0005`).
- **7-Slot Mountain Sanctuary Prayers:** Multiple Sequence Alignment across `Za` stone libation tables achieves `100%` slot order concordance (`+6.76σ`, `p = 0.0005`) and captures lockstep `JA- → A-` prefix agreement.
- **Two-Layer Vocabulary (Trade Loanwords on an Isolate Core):** `HT 31/38` luxury vessel labels match an Eastern Mediterranean *Wanderwort* trade lexicon (`p = 0.0025`), while indigenous domestic and ritual words match zero known Bronze Age language families (`p ≥ 0.13`).
- **Palace Accounting & Tablet `HT 13`:** Exact rational algebra independently proves Minoan fractions (`J = 1/2`, `B = 1/5`), resolves `HT 13`'s `131 vs. 130.5` mismatch as a clay chip (`x(RE-ZA) = 5`), detects standardized Hagia Triada staple ration parity (`GRA:OLE r = +0.866`, `p = 0.0030`), and classifies `HT 13`'s header `KA-U-DE-TA` alongside ration operator `SA-RA₂` (`p = 0.0050`).
- **Broken-Clay Inpainting:** Classical Bidirectional Markov + Skip-Frame hits **`44.1%` Top-5** (**`43.3%`** calibrated ensemble; `18.8%` Top-1), outperforming a PyTorch Transformer (`20.0%` Top-5) on ultra-low-resource clay.
- **Empirical Information-Theoretic Ceiling:** Downsampling Linear B down to Linear A's `5,948`-token budget drops blind accuracy from `71.4%` to `49.0%` and collapses Kober triplets from `190` to **`0.0`**. Crossing `85%` blind lock without a Rosetta Stone requires **`~239,000` tokens (`40.2×` surviving Linear A, `R² = 0.976`)**.

### Explicit Negative Controls (Failed Permutation Gates)
- **Single-family non-toponym dictionary claims:** Once 3 shared Cretan place names (`Ida`, `Dikte`, `Phaistos`, `p = 0.0105`) are removed, every language family fails `p < 0.01` (`Pre-Greek p = 0.125`, `NW Semitic p = 0.113`, `Anatolian p = 0.082`, `Egyptian p = 0.397`, `Hurrian p = 0.016` → `0.544` on ritual core).
- **Wildcard mystery-sign solves (`*118`, `*301`, `*22`, `*79/ZU`, `*86`):** All fail FWER gating (`p = 0.075–0.930`) and remain undeciphered.
- **CHIC → Linear A graphic lexical collisions (`331` inscriptions):** Only `4` short 2-sign hits vs. `3.07` null (`p = 0.365`); archival bar structure mirrors Linear A admin, but lexical reads stay blocked on unmapped `CH 044`.
- **Vowel harmony & reduplication:** No significant stem-suffix vowel harmony (`p = 0.250`) or above-chance CV reduplication (`z = -0.6σ`).

<details>
<summary><strong>More Case Study Figures (HT 13 Tablet Vision, Knossos Bridge & MDL Grammar)</strong></summary>

![HT 13 Tablet CV Scanner & Minoan Ledger Solver](outputs/ht13_tablet_decoded_overlay.png)

| Cretan Bridge & `HT 13` Network (`+8.72σ`) | MDL Grammar, Headers & Non-Toponym Audit |
| :---: | :---: |
| ![Cretan Bridge Network](outputs/cretan_bridge_network.png) | ![Minoan Grammar and Lexicon](outputs/minoan_grammar_and_lexicon.png) |

</details>

---

## Quick-Start Reproduction

```bash
# 1. Install in a Python 3.11+ virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run the full 8-phase pipeline end-to-end
glypheion ingest
glypheion benchmark linear-b --n-permutations 1000
glypheion analyze
glypheion bridge --n-permutations 1000
glypheion decipher --n-permutations 2000
glypheion lexicon --n-permutations 2000
glypheion bedrock --n-permutations 2000
glypheion render
glypheion report

# 3. Run linter & zero-leakage test suite (23 tests)
ruff check glypheion tests
pytest -v

# 4. Preview the interactive microsite locally
python3 -m http.server -d docs 8000
```

---

## Repository Structure

```text
glypheion/
├── data/          # Normalized schema, open-corpus fetchers, SigLA certainty masks
├── benchmarks/    # Zero-leakage blind Linear B & MIT NeuroDecipher verification gate
├── engine/        # Allograph CV, lacuna inpainting, rational accounting, bridge, MSA, MDL, bedrock
├── viz/           # Publication dark-mode renderers & 3D Glyph Galaxy HTML exporter
└── cli.py         # Typer CLI (`glypheion`)
docs/              # Zero-build static research site (deployed via vercel.json)
outputs/           # Rendered PNG figures & interactive glyph_galaxy.html
tests/             # 23 deterministic unit tests incl. AST + UUID zero-leakage audit
```

## Open-Access Data Sources
- **Linear A:** [`mwenge/lineara.xyz`](https://github.com/mwenge/lineara.xyz) (GORILA transcriptions, photos, facsimiles, glyph boxes)
- **Linear B Control:** [`mwenge/linearb.xyz`](https://github.com/mwenge/linearb.xyz) (`5,832` tablets) & MIT CSAIL [`j-luo93/NeuroDecipher`](https://github.com/j-luo93/NeuroDecipher)
- **Paleography & CHIC:** SigLA (`sigla.phis.me`), [`ryanpavlicek/pyaegean`](https://github.com/ryanpavlicek/pyaegean), and [`plasma-ai/kaphtor`](https://github.com/plasma-ai/kaphtor) (Apache-2.0 raw inscription & paleographic tables only, independent of translation claims)
