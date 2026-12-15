/* GATE: Only add CONFIRMED or clearly labeled SUGGESTIVE results that passed the pipeline's permutation and holdout gates.
   Every entry in window.GLYPHEION_DISCOVERIES is scoped by `script` ("linear-a", "linear-b", "cretan-hieroglyphic")
   so each script hub (/discoveries/linear-a, /discoveries/linear-b, /discoveries/cretan-hieroglyphic) renders its own
   strictly scoped progress meter and discoveries without mixing counts across scripts. */

window.GLYPHEION_SCRIPTS = [
  {
    id: "linear-a",
    name: "Linear A",
    subtitle: "Minoan Crete · c. 1800 to 1450 BCE · 1,721 inscriptions",
    role: "PRIMARY CORPUS",
    status: "UNDECIPHERED",
    status_tone: "rose",
    href: "/discoveries/linear-a",
    image: "/img/scripts/linear_a_tablet.webp",
    image_alt: "Page-shaped Minoan Linear A clay tablet with horizontal ruled lines and carved syllabic signs",
    summary: "Europe's oldest unread writing system. Open this hub for the strictly Linear A progress meter, the exact HT 13 wine-receipt proof, our pre-registered test of six candidate languages, what it will take to read the full archive, and Lab Notebook notes.",
    progress_label: "Linear A Decipher Progress",
    progress_items: [
      { label: "Known meanings", value: "12 / 944", pct: 2.5, tone: "cyan" },
      { label: "Confirmed signs", value: "15 / 92", pct: 16.3, tone: "emerald" },
      { label: "Balanced ledgers", value: "18 / 35", pct: 51.4, tone: "amber" },
      { label: "Languages tested", value: "6 tested (none matched)", pct: null, tone: "violet" }
    ],
    cta: "Explore Linear A Discoveries ->"
  },
  {
    id: "linear-b",
    name: "Linear B",
    subtitle: "Mycenaean Greece & Knossos · c. 1450 to 1200 BCE · 5,832 tablets",
    role: "BLIND VALIDATION CONTROL",
    status: "DECIPHERED (1952)",
    status_tone: "emerald",
    href: "/discoveries/linear-b",
    image: "/img/scripts/linear_b_tablet.webp",
    image_alt: "Elongated Mycenaean Linear B palm-leaf clay tablet with carved syllabograms and vessel ideograms",
    summary: "Our blind positive control on solved Mycenaean Greek. Before making any claim on unread Linear A, we wipe every Greek letter off 5,832 Linear B tablets and prove our algorithms recover the vowel grid and Greek cognates from scratch.",
    progress_label: "Linear B Control Benchmarks",
    progress_items: [
      { label: "Control corpus", value: "5,832 tablets", pct: null, tone: "cyan" },
      { label: "Blind vowel grid", value: "71.4% (+13.44σ)", pct: 71.4, tone: "emerald" },
      { label: "Blind Greek cognates", value: "91.8% (+58.52σ)", pct: 91.8, tone: "emerald" }
    ],
    cta: "Explore Linear B Validation ->"
  },
  {
    id: "cretan-hieroglyphic",
    name: "Cretan Hieroglyphic & Future Scripts",
    subtitle: "Early Minoan Crete (CHIC) & Upcoming Multi-Script Runs",
    role: "SISTER SCRIPT + ROADMAP",
    status: "UNDECIPHERED",
    status_tone: "amber",
    href: "/discoveries/cretan-hieroglyphic",
    image: "/img/scripts/cretan_hieroglyphic_bar.webp",
    image_alt: "Four-sided Cretan Hieroglyphic clay bar and stamped seal medallions showing pictorial signs",
    summary: "Crete's earlier pictorial script (331 seals and clay bars in the CHIC archive) plus our pipeline roadmap for Cypro-Minoan and Proto-Elamite. Each new script earns its own hub once its corpus passes our blind control and permutation gates.",
    progress_label: "Corpus & Pipeline Status",
    progress_items: [
      { label: "CHIC archive", value: "331 records", pct: null, tone: "cyan" },
      { label: "Linear A shape bridge", value: "NULL (p = 0.365)", pct: null, tone: "rose" },
      { label: "Upcoming scripts", value: "Cypro-Minoan · Proto-Elamite", pct: null, tone: "amber" }
    ],
    cta: "Explore Script & Roadmap ->"
  }
];

window.GLYPHEION_PROGRESS_BASE = {
  script: "linear-a",
  total_clean_words: 944,
  total_core_signs: 92,
  total_kuro_tablets: 35,
  total_languages_tested: 6,

  // Linear A words with established meaning, place identity, or picture-labeled vessel identity
  confirmed_words: [
    "KU-RO",
    "PO-TO-KU-RO",
    "KI-RO",
    "PA-I-TO",
    "I-DA",
    "DI-KI-TE",
    "KU-ZU-NI",
    "QA-PA3",
    "SU-PU",
    "KA-RO-PA3",
    "PA-TA-QE",
    "SU-PA3-RA"
  ],

  // Linear A non-syllabic signs with algebraically solved fraction values (metrics/linear_a_accounting.json)
  // or unambiguous commodity picture meanings
  confirmed_signs: [
    "J (1/2)",
    "E (1/4)",
    "L2 (3/4)",
    "F (1/8)",
    "D (1/5)",
    "B (1/5)",
    "A (1/6)",
    "H (constrained)",
    "K (1/16)",
    "W (3/10)",
    "VIN (wine)",
    "GRA (grain)",
    "OLE (olive oil)",
    "NI (figs)",
    "VIR (people)"
  ],

  // 7 intact exact-sum + 11 uniquely solved damaged Linear A KU-RO tablets (metrics/linear_a_accounting.json)
  balanced_tablets: [
    "HT 9b",
    "HT 11b",
    "HT 25b",
    "HT 89",
    "HT 94b",
    "HT 104",
    "HT 117a",
    "HT 11a",
    "HT 13",
    "HT 27a",
    "HT 39",
    "HT 40",
    "HT 85a",
    "HT 100",
    "HT 102",
    "HT 110a",
    "HT 122b",
    "HT 127b"
  ],

  // Candidate Bronze Age families evaluated on Linear A pre-registered 20% holdout & semantic-slot checks (Phase 9)
  languages_tested: [
    "Hattic",
    "Hurrian",
    "Hittite / Luwian",
    "Northwest Semitic",
    "Egyptian",
    "Pre-Greek (Beekes)"
  ]
};

window.GLYPHEION_DISCOVERIES = [
  {
    id: "ht13-wine-ledger",
    script: "linear-a",
    date: "2026-12-10",
    title: "Balancing a 3,500-year-old wine receipt",
    status: "CONFIRMED",
    featured: true,
    lead: true,
    image: "/assets/ht13_tablet_decoded_overlay.png",
    image_alt: "Tablet HT 13 wine receipt computer vision and algebra overlay",
    summary: "Confirms the long-assumed balance on Tablet HT 13 with an exact algebraic proof: the disputed fraction sign cancels on both sides, showing RE-ZA must be integer 5 (not a scribe error), while our classical probability model predicts chipped-edge signs at 44.1% Top-5.",
    why_it_matters: "It is concrete, visual, and checkable by hand in 30 seconds, proving a famous 131 vs. 130.5 mismatch was cracked clay rather than bad ancient math.",
    evidence_link: "/discoveries/ht13-wine-ledger",
    cta: "Read the HT 13 Proof ->",
    stats: "130.5 = 130.5 exact · 44.1% Top-5 edge fill-in"
  },
  {
    id: "no-language-match",
    script: "linear-a",
    date: "2026-12-15",
    title: "No known language matches Linear A",
    status: "NULL",
    extra_pill: "Power audit in progress",
    featured: true,
    image: "/assets/cognate_decipher_dashboard.png",
    image_alt: "Pre-registered cognate decipherment dashboard comparing blind Linear B Greek recovery against six candidate languages on Linear A",
    summary: "We tested six proposed Bronze Age languages (Hattic, Hurrian, Hittite/Luwian, NW Semitic, Egyptian, Pre-Greek) plus two decoys using a pre-registered blind cognate solver. No tested language matched; this does not prove it is an isolate.",
    why_it_matters: "A tested, pre-registered null explains why decades of cherry-picked translations fail when held to the same math that solves Greek.",
    evidence_link: "/discoveries/no-language-match",
    cta: "Inspect Cognate Study ->",
    stats: "0/6 families pass holdout + slot check (p_holm = 1.00)"
  },
  {
    id: "rosetta-limit",
    script: "linear-a",
    date: "2026-12-14",
    title: "What it will take to read Linear A",
    status: "CONFIRMED",
    featured: true,
    image: "/assets/thumb_shannon_ceiling.png",
    image_alt: "Scaling curve measuring how much text blind decipherment requires versus today's 5,948-symbol Linear A archive",
    summary: "Our model shows how much text a blind decipherment needs. Today's archive (~5,948 symbols) is about 40x short of a fully blind read. That gap can close: new tablets are excavated regularly, and a single bilingual inscription would change everything.",
    why_it_matters: "It turns 'unsolvable' into a measurable target, and tells us exactly what new evidence would unlock it.",
    evidence_link: "/discoveries/rosetta-limit",
    cta: "Read the Roadmap Target ->",
    stats: "R² = 0.976 · ~239k symbols for blind read (or 1 bilingual)"
  },
  {
    id: "mountain-prayers",
    script: "linear-a",
    date: "2026-12-12",
    title: "Stone altars & grammar",
    status: "CONFIRMED",
    featured: false,
    image: "/assets/minoan_grammar_and_lexicon.png",
    image_alt: "MDL grammar compression, 118 word families, and missing -o vowel deficit",
    summary: "Across 59 stone offering tables, Minoan follows a strict 7-word slot order, compresses into 15 prefixes and 18 suffixes (+275 bits), and almost never ends words in -o.",
    why_it_matters: "Even before translation, math recovers Minoan word order and how the language bends stems with prefixes and suffixes.",
    evidence_link: "/discoveries/mountain-prayers",
    cta: "Read note ->",
    stats: "100% 7-slot order (p = 0.0005) · +275 bits saved"
  },
  {
    id: "trade-cups-vs-isolate",
    script: "linear-a",
    date: "2026-12-12",
    title: "Some cup names may be trade loanwords",
    status: "SUGGESTIVE",
    featured: false,
    image: "/assets/thumb_trade_vs_isolate.png",
    image_alt: "Exploratory comparison of HT 31 vessel words against Eastern Mediterranean trade lists",
    summary: "Picture-labeled luxury vessel names on Tablet HT 31 show a suggestive resemblance to Eastern Mediterranean trade terms, though the sample is small.",
    why_it_matters: "Borrowed trade words for luxury vessels can create misleading false leads if mixed with native grammar.",
    evidence_link: "/discoveries/trade-cups-vs-isolate",
    cta: "Read note ->",
    stats: "Exploratory split: p = 0.0025 (small vessel sample)"
  },
  {
    id: "palace-economy",
    script: "linear-a",
    date: "2026-12-11",
    title: "Cretan cities & rations",
    status: "CONFIRMED",
    featured: false,
    image: "/assets/cretan_bridge_network.png",
    image_alt: "Linear A to Knossos Linear B city bridges and Hagia Triada network",
    summary: "Confirms previously known Cretan place names shared with Knossos Linear B (like Phaistos and Kydonia) and measures a steady 2:1 grain-to-olive-oil ration ratio at Hagia Triada.",
    why_it_matters: "Accounting ratios reveal how Minoan storerooms functioned day to day even without translating every word.",
    evidence_link: "/discoveries/palace-economy",
    cta: "Read note ->",
    stats: "13 shared Cretan anchors (+8.72σ) · 2:1 GRA:OLE (p = 0.003)"
  },
  {
    id: "blind-linear-b",
    script: "linear-b",
    date: "2026-12-08",
    title: "How we know the method works",
    status: "METHOD",
    status_label: "METHOD VALIDATION",
    featured: true,
    lead: true,
    image: "/assets/linear_b_validation_grid.png",
    image_alt: "Blind Linear B validation control scorecard",
    summary: "Not a discovery about Minoan, but our proof of method: after wiping every Greek sound off 5,832 Linear B tablets, our blind solvers recovered 71.4% of Ventris's vowel chart (+13.44 sigma) and 91.8% of Greek cognates (+58.52 sigma).",
    why_it_matters: "Passing a blind exam on solved Greek is what makes our roadmap targets and null results on unread Linear A trustworthy.",
    evidence_link: "/discoveries/blind-linear-b",
    cta: "See Proof of Method ->",
    stats: "71.4% vowel grid (+13.44σ) · 91.8% cognates (+58.52σ)"
  }
];
