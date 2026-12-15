/* GLYPHEION Civilizations Data Registry
   Extensible schema: one object per civilization. Currently ships with the two Bronze Age
   Aegean civilizations backed by real, verified GLYPHEION results (Minoan Crete & Mycenaean Greece). */

window.GLYPHEION_CIVILIZATIONS = [
  {
    id: "minoan",
    name: "Minoan Crete",
    dates: "c. 1800 to 1450 BCE",
    span_bce: [1800, 1450],
    region: "Crete (Knossos, Phaistos, Hagia Triada, Zakros)",
    scripts: [
      { name: "Linear A", status: "UNDECIPHERED" },
      { name: "Cretan Hieroglyphic", status: "UNDECIPHERED" }
    ],
    status: "UNDECIPHERED",
    status_tone: "rose",
    has_data: true,
    tagline: "Europe's earliest palace civilization, leaving behind 1,721 clay ledgers and stone mountain altars in a lost Aegean language.",
    hero_image: "/img/civ/minoan_knossos.jpg",
    hero_alt: "North Portico of the Minoan Palace of Knossos on Crete, showing tapered red columns and bull relief fresco",
    image_credit: {
      caption: "North Portico, Palace of Knossos, Crete",
      author: "Bernard Gagnon",
      license: "CC BY-SA 3.0",
      source_url: "https://commons.wikimedia.org/wiki/File%3AKnossos_-_North_Portico_02.jpg"
    },
    map_pins: [
      { label: "Knossos", x: 186, y: 171, primary: true },
      { label: "Hagia Triada", x: 173, y: 182, primary: true },
      { label: "Phaistos", x: 177, y: 183, primary: false },
      { label: "Zakros", x: 229, y: 181, primary: false },
      { label: "Khania", x: 141, y: 169, primary: false }
    ],
    script_specs: {
      sign_count: "~90 core syllabograms + ~100 ideograms & fractions (Linear A); ~96 signs (Cretan Hieroglyphic)",
      writing_direction: "Predominantly left-to-right (Linear A); boustrophedon / variable on seals (Hieroglyphic)",
      corpus_size: "1,721 Linear A inscriptions (~5,948 clean syllabic tokens) + 331 Cretan Hieroglyphic objects",
      sample_signs: [
        { glyph: "𐘇", reading: "A", note: "Double-axe / labrys silhouette; most frequent word-initial prefix" },
        { glyph: "𐘾", reading: "KA", note: "Circle with crosshairs; first carved sign on Tablet HT 13" },
        { glyph: "𐙂", reading: "KU", note: "Opens KU-RO ('Total') across 35 clay ledgers" },
        { glyph: "𐘁", reading: "RO", note: "Closes KU-RO ('Total') and KI-RO ('Deficit')" },
        { glyph: "𐙍", reading: "VIN", note: "Wine ideogram (*131a), inherited into Greek Linear B" },
        { glyph: "𐝆", reading: "J (1/2)", note: "Minoan half-fraction, algebraically proven from HT 104" }
      ]
    },
    what_we_know: [
      "Approximate phonetic sound values for ~60 shared syllabograms transferred cautiously via Linear B homomorphs (keeping Minoan phonological differences such as o/u neutralization in mind).",
      "Base-10 decimal numerals and key unit fractions: J = 1/2 (proven algebraically from HT 104) and B = 1/5 (reproducing Corazza et al., 2020 via HT 27a ligature inequalities).",
      "Administrative ideograms for staple palace goods and personnel: wine (VIN), grain (GRA), olive oil (OLE), figs (NI), cyperus spice (CYP), olives (OLIV), and men/personnel (VIR).",
      "Core accounting keywords locked by arithmetic physics: KU-RO ('Total', verified across 35 ledgers), PO-TO-KU-RO ('Grand Total'), and KI-RO ('Deficit / Owed', verified across 13 debtor accounts).",
      "Cretan place names and mountain sanctuaries shared with Knossos Linear B: PA-I-TO (Phaistos), SU-KI-RI-TA (Sybrita), SE-TO-I-JA, KU-ZU-NI (linked to Kydonia), I-DA (Mount Ida), and DI-KI-TE (Mount Dikte)."
    ],
    whats_unknown: [
      "The language family: no proposed genetic affiliation (Semitic, Indo-European/Luwian, Hurrian, Hattic, or Egyptian) survives strict pre-registered statistical controls.",
      "The meanings of most non-accounting words, personal names, and the religious verbs inside the 7-slot mountain sanctuary dedication formula.",
      "Full inflectional grammar: although prefixes and suffixes are clearly active, exact case functions, verbal tense/mood markers, and syntax remain undeciphered.",
      "The sound values of Linear A-only mystery signs (*118, *301, *22, *86, *79/ZU) and the phonetic relationship between Cretan Hieroglyphic seal groups (such as 044-049) and Linear A."
    ],
    history: [
      { year: "1900", title: "Arthur Evans Excavates Knossos", detail: "Uncovers three distinct Aegean scripts (Cretan Hieroglyphic, Linear A, Linear B) in Bronze Age Crete." },
      { year: "1952", title: "Linear B Cracked, Linear A Remains Silent", detail: "Michael Ventris proves Linear B writes Mycenaean Greek, showing that applying those sounds to Linear A yields a non-Greek language." },
      { year: "1976 to 1985", title: "GORILA Corpus Published", detail: "Louis Godart and Jean-Pierre Olivier publish the five-volume standard edition of all Linear A inscriptions." },
      { year: "2020", title: "Minoan Fraction System Solved", detail: "Corazza, Ferrara, Montecchi, Tamburini & Valerio use combinatorial constraints to refine the Minoan fraction values (including B = 1/5)." },
      { year: "2021 to 2026", title: "Open Digital Epigraphy", detail: "SigLA, lineara.xyz, and Plasma AI's kaphtor digitize paleographic crops, certainty flags, and reconciled corpora, enabling permutation-gated statistical testing." }
    ],
    findings: [
      {
        title: "HT 13 Chipped-Clay Ledger Solve (RE-ZA = 5)",
        verdict: "CONFIRMED",
        metric: "5 + 56 + 27.5 + 18 + 19 + 5 = 130.5 (J cancels identically)",
        detail: "Exact rational conservation algebra proves the disputed 1/2 scratch on Line 2 sits on damaged clay rather than being a scribe arithmetic error, and independently derives J = 1/2 and B = 1/5.",
        href: "/discoveries/ht13-wine-ledger"
      },
      {
        title: "Linear A to Knossos Linear B Bridge (13 Exact Anchors)",
        verdict: "CONFIRMED",
        metric: "z = +8.72 sigma, p = 0.000999 (PA-I-TO: 47 KN / 0 Mainland)",
        detail: "Cross-matching 1,721 Linear A inscriptions against 5,832 Linear B tablets locks 13 exact 3+-sign Cretan place and personal anchors, alongside a 2:1 grain-to-oil palace ration parity (r = +0.866, p = 0.003).",
        href: "/discoveries/palace-economy"
      },
      {
        title: "Minoan Prefixes, Suffixes & Missing -o Vowel",
        verdict: "CONFIRMED",
        metric: "+275.04 bits MDL compression (+5.91 sigma) · 15 prefixes, 18 suffixes",
        detail: "Minimum Description Length grammar induction recovers 118 inflected word families (p = 0.000999) and quantifies a 44.8-percentage-point word-final -o deficit compared to Linear B (3.0% vs 47.9%, p = 0.0005).",
        href: "/discoveries/mountain-prayers"
      },
      {
        title: "Za Stone Libation Formula Alignment (59 Sanctuaries)",
        verdict: "CONFIRMED",
        metric: "100% 7-slot order concordance (z = +6.76 sigma, p = 0.0005)",
        detail: "Multiple-sequence alignment across Cretan peak sanctuaries isolates a rigid 7-slot dedication template with lockstep JA- to A- prefix agreement across slots.",
        href: "/discoveries/mountain-prayers"
      },
      {
        title: "Broken-Clay Lacuna Restorer (SigLA Certainty-Masked)",
        verdict: "CONFIRMED",
        metric: "44.1% Top-5 / 18.8% Top-1 (beats Transformer 20.0% Top-5)",
        detail: "Bidirectional Markov + Skip-Frame modeling trained strictly on intact SigLA-verified signs outperforms a 2-layer neural Transformer by more than 2x and restores broken KU-RO / KI-RO headers.",
        href: "/discoveries/ht13-wine-ledger"
      },
      {
        title: "Empirical Shannon Decipherability Ceiling",
        verdict: "CONFIRMED",
        metric: "R^2 = 0.976 · 0.0 Kober triplets at 5,948 tokens (~239k needed)",
        detail: "Downsampling solved Linear B to Linear A's surviving 5,948-token budget collapses blind inflectional triplets from 190 to zero, showing why ~40x more clay is needed without a bilingual key.",
        href: "/discoveries/rosetta-limit"
      },
      {
        title: "HT 31 Trade Vessel Loanwords vs. Pre-Registered Language Tests",
        verdict: "SUGGESTIVE",
        metric: "HT 31 cups p = 0.0025 · Dev MCF Hurrian/Hittite/Pre-Greek fail 20% holdout",
        detail: "Picture-labeled HT 31 luxury cups match Eastern Mediterranean trade terms (p = 0.0025), and pre-registered MCF-EM testing shows weak suggestive dev phonetics for Hurrian, Hittite/Luwian, and Pre-Greek, but zero language survives the 20% holdout, decoy dominance, or semantic slot checks (p_holm = 1.00).",
        href: "/discoveries/trade-cups-vs-isolate"
      },
      {
        title: "Cretan Hieroglyphic Bridge, Semitic Claims & Mystery Signs",
        verdict: "NULL",
        metric: "CHIC p = 0.365 · NW Semitic z_Hold = -0.80 · *118/*301 p = 0.075 to 0.93",
        detail: "Direct CHIC-to-Linear A graphic sequence collisions, Northwest Semitic readings, vowel harmony (p = 0.25), and wildcard sound guesses for *118 and *301 all fail our permutation gates.",
        href: "/rejected"
      }
    ],
    explore_links: [
      { label: "Touch Interactive HT 13 Tablet →", href: "/", primary: true },
      { label: "Browse 100-Word Dictionary →", href: "/dictionary", primary: false },
      { label: "Enter 3D Symbol Galaxy →", href: "/galaxy", primary: false },
      { label: "Read All 6 Discoveries →", href: "/discoveries", primary: false }
    ]
  },
  {
    id: "mycenaean",
    name: "Mycenaean Greece",
    dates: "c. 1450 to 1200 BCE",
    span_bce: [1450, 1200],
    region: "Knossos, Pylos, Mycenae, Thebes",
    scripts: [
      { name: "Linear B", status: "DECIPHERED" }
    ],
    status: "DECIPHERED",
    status_tone: "emerald",
    has_data: true,
    tagline: "Late Bronze Age Greek palaces that adapted Crete's Linear A into Linear B, giving GLYPHEION its strict blind validation answer key.",
    hero_image: "/img/civ/mycenaean_lion_gate.jpg",
    hero_alt: "The monumental cyclopean Lion Gate entrance to the Bronze Age citadel of Mycenae in Greece",
    image_credit: {
      caption: "Path up to the Lion Gate, Citadel of Mycenae, Greece",
      author: "Andy Hay",
      license: "CC BY 2.0",
      source_url: "https://commons.wikimedia.org/wiki/File%3APath_upto_the_Lion_Gate%2C_Mycenae_%2828693130016%29.jpg"
    },
    map_pins: [
      { label: "Mycenae", x: 112, y: 108, primary: true },
      { label: "Pylos", x: 79, y: 132, primary: true },
      { label: "Thebes", x: 121, y: 86, primary: true },
      { label: "Knossos", x: 186, y: 171, primary: true }
    ],
    script_specs: {
      sign_count: "87 syllabograms (open CV / V syllables) + ~100 administrative ideograms",
      writing_direction: "Left-to-right on unfired clay palm-leaf and page-shaped palace tablets",
      corpus_size: "5,832 digitized Linear B tablets in GLYPHEION (~55,000+ syllabic tokens)",
      sample_signs: [
        { glyph: "𐀀", reading: "A", note: "Inherited from Linear A *08; pure word-initial vowel sign" },
        { glyph: "𐀟", reading: "PE", note: "Used in palace textile, bronze, and landholding records" },
        { glyph: "𐀪", reading: "RI", note: "Frequent liquid CV sign (Linear B merges Greek r and l)" },
        { glyph: "𐀵", reading: "TO", note: "Core inflectional ending sign in Kober's triplets (-to / -ta / -ti)" },
        { glyph: "𐀍", reading: "JO", note: "High-frequency Mycenaean genitive/ethnic suffix (-jo / -ja)" },
        { glyph: "𐁀", reading: "WA", note: "Opens wa-na-ka (wanax, 'king') on Pylos and Knossos tablets" }
      ]
    },
    what_we_know: [
      "Linear B writes Mycenaean Greek, the oldest attested form of the Greek language, predating Homer by roughly five centuries.",
      "Mycenaean scribes adapted the older Minoan Linear A syllabary around 1450 BCE, adding a few signs while inheriting open-syllable spelling rules (merging r/l and stop voicing/aspiration).",
      "Surviving clay tablets were baked accidentally when palace archives burned, preserving detailed tax assessments, chariot inventories, wool rations, bronze distributions, and deity offerings (Poseidon, Athena, Zeus).",
      "Crucial role in GLYPHEION: Linear B serves as our blind ground-truth 'answer key'. Every algorithm in our repository must recover real Greek linguistic structure from Linear B with all sound labels erased before it is allowed to make claims about Linear A."
    ],
    whats_unknown: [
      "Around a dozen rare numbered Linear B syllabograms (such as *18, *19, *22, *47, *56, *63, *64, *65, *79, *82, *83, *86) remain disputed or undeciphered due to low corpus frequency.",
      "No literary texts, royal decrees, or diplomatic letters in Linear B survive; the entire corpus consists of short-term palace administrative receipts.",
      "Exact pronunciation details of the Mycenaean labiovelar series (qa/qe/qi/qo) and subtle regional dialect variations between Knossos, Pylos, and Thebes."
    ],
    history: [
      { year: "1900", title: "Knossos Archive Discovered", detail: "Arthur Evans uncovers thousands of Linear B clay tablets in the destroyed palace at Knossos." },
      { year: "1939", title: "Carl Blegen Excavates Pylos", detail: "Discovers over 600 mainland Linear B tablets in the 'Palace of Nestor', proving the script was widespread on mainland Greece." },
      { year: "1945 to 1948", title: "Alice Kober's Triplets", detail: "Proves Linear B is an inflected language and links signs sharing vowels and consonants without guessing a single sound." },
      { year: "1951", title: "Emmett Bennett Jr. Standardizes Sign List", detail: "Publishes the Pylos tablets with a rigorous sign inventory that separates distinct signs from handwriting variants." },
      { year: "1952", title: "Michael Ventris Deciphers Linear B", detail: "Combines Kober's grid with Cretan place names (Knossos, Amnisos, Phaistos) and proves with John Chadwick that Linear B is archaic Greek." }
    ],
    findings: [
      {
        title: "Blind 5-Vowel Ventris Grid Reconstruction",
        verdict: "CONFIRMED",
        metric: "71.4% (50/70 signs) · z = +13.44 sigma, p = 0.000999",
        detail: "With all Greek sound labels stripped and replaced by random UUIDs (verified by static AST + dynamic UUID-scramble tests), GLYPHEION reconstructs 71.4% of the 5-vowel Ventris grid across 5,832 tablets.",
        href: "/discoveries/blind-linear-b"
      },
      {
        title: "Blind Rediscovery of Alice Kober's Triplets & Consonant Pairs",
        verdict: "CONFIRMED",
        metric: "190 Kober inflectional triplets · Pure-Vowel P@5 = 100%",
        detail: "Purely from opaque sign transition probabilities and alternating word endings, the solver automatically rediscovers 190 inflectional paradigms, isolates word-initial pure vowels, and groups shared-consonant pairs.",
        href: "/discoveries/blind-linear-b"
      },
      {
        title: "MIT CSAIL NeuroDecipher Blind Benchmark",
        verdict: "CONFIRMED",
        metric: "67.7% 5-vowel grid · z = +11.14 sigma, p = 0.000999",
        detail: "Running the exact same zero-leakage blind solver on MIT CSAIL's published 919-cognate Linear B dataset independently replicates the blind grid recovery.",
        href: "/discoveries/blind-linear-b"
      },
      {
        title: "Phase 9 Blind Minimum-Cost Flow Cognate Recovery (LB to Greek)",
        verdict: "CONFIRMED",
        metric: "91.8% (844/919 cognates) · z = +58.52 sigma, p = 0.000999",
        detail: "Using universal IPA sound classes and randomly scrambled opaque Linear B sign IDs, our Luo-Cao-Barzilay MCF-EM solver recovers 91.8% of known Mycenaean Greek cognates (91.3% under +400 noisy tablet distractors; 0.15% on shuffled-lexicon nulls).",
        href: "/discoveries/blind-linear-b"
      },
      {
        title: "Controlled Downsampling Benchmark (Shannon Ceiling)",
        verdict: "CONFIRMED",
        metric: "R^2 = 0.976 (+22.5% accuracy per 10x token scale)",
        detail: "Repeatedly shrinking Linear B down to Linear A's tiny 5,948-token volume measures the exact empirical data floor for blind syllabary decipherment without a bilingual key.",
        href: "/discoveries/rosetta-limit"
      }
    ],
    explore_links: [
      { label: "Read the Blind Validation Proof →", href: "/discoveries/blind-linear-b", primary: true },
      { label: "See Linear A to Knossos City Bridges →", href: "/discoveries/palace-economy", primary: false },
      { label: "Explore the Rosetta Limit Curve →", href: "/discoveries/rosetta-limit", primary: false },
      { label: "Download Raw Verification JSON →", href: "/glypheion_results.json", primary: false }
    ]
  }
];
