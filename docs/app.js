/* GLYPHEION: Shared Multi-Page Controller
   Powers: Hover-on-Clay HT 13 SVG Stage, Discovery Interactive Modules,
   Minoan Dictionary + Word Dossier Modal, Lightbox & BibTeX Copy */

(() => {
  "use strict";

  const DATA = window.GLYPHEION_DATA;

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function normalizeGalaxySign(sign) {
    return String(sign || "")
      .trim()
      .toUpperCase()
      .replaceAll("PA3", "PA₃")
      .replaceAll("RA2", "RA₂")
      .replaceAll("TA2", "TA₂")
      .replaceAll("PU2", "PU₂");
  }

  function attachLightDismissFallback(dlg) {
    if (!dlg || "closedBy" in HTMLDialogElement.prototype) return;
    const outside = (e) => {
      const r = dlg.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    dlg.addEventListener("pointerdown", (e) => {
      pressedOutside = outside(e);
    });
    dlg.addEventListener("pointerup", (e) => {
      if (pressedOutside && outside(e)) dlg.close();
    });
  }

  // =========================================================================
  // 1. INTERACTIVE HOVER-ON-CLAY HT 13 STAGE (Optical Scanner + RTI + Leader Beam)
  // =========================================================================
  function initHt13ClayStage() {
    const stageEl = document.getElementById("ht13-stage");
    const opticalLeftEl = document.getElementById("ht13-optical-left");
    const tiltWrapEl = document.getElementById("ht13-tilt-wrap");
    const leaderSvgEl = document.getElementById("ht13-leader-svg");
    const svgEl = document.getElementById("ht13-svg");
    const inspectorEl = document.getElementById("ht13-inspector");
    const eqTermsEl = document.getElementById("ht13-equation");
    const quickWordsEl = document.getElementById("ht13-quick-words");
    if (!svgEl || !DATA || !DATA.ht13_stage) return;

    const stage = DATA.ht13_stage;
    const hotspots = stage.hotspots;
    let mode = "ar"; // Default: AR Optical Scan on real excavated clay!
    let activeId = "re-za";
    let lockedId = null;

    const modeBtns = Array.from(document.querySelectorAll("[data-tablet-mode]"));
    const svgNS = "http://www.w3.org/2000/svg";

    const STATUS_COLORS = {
      solved: "#fbbf24",
      total: "#34d399",
      mystery: "#fb7185",
      bridge: "#38bdf8",
      header: "#a78bfa",
    };

    function isClayMode() {
      return mode === "ar" || mode === "raw";
    }

    function currentAsset() {
      const raw = isClayMode() ? stage.photo : stage.facsimile;
      const src = raw.src.startsWith("/") ? raw.src : "/" + raw.src;
      return { ...raw, src };
    }

    function rectsFor(hs) {
      return isClayMode() ? hs.photo_rects : hs.facsimile_rects;
    }

    function updateLeaderBeam() {
      if (!leaderSvgEl || !stageEl || !inspectorEl) return;
      if (window.innerWidth <= 960) {
        leaderSvgEl.innerHTML = "";
        return;
      }
      const activeGroup = svgEl.querySelector(`.hotspot-group[data-hotspot-id="${CSS.escape(activeId)}"]`);
      const hs = hotspots.find((h) => h.id === activeId);
      if (!activeGroup || !hs) {
        leaderSvgEl.innerHTML = "";
        return;
      }

      const stageRect = stageEl.getBoundingClientRect();
      const boxRect = activeGroup.getBoundingClientRect();
      const hudRect = inspectorEl.getBoundingClientRect();
      if (!boxRect.width || !hudRect.width) return;

      const x1 = boxRect.right - stageRect.left;
      const y1 = boxRect.top + boxRect.height * 0.5 - stageRect.top;
      const x2 = hudRect.left - stageRect.left;
      const y2 = hudRect.top + Math.min(46, hudRect.height * 0.24) - stageRect.top;
      const elbowX = x1 + Math.max(24, (x2 - x1) * 0.45);
      const col = STATUS_COLORS[hs.status] || "#38bdf8";

      leaderSvgEl.setAttribute("viewBox", `0 0 ${stageRect.width} ${stageRect.height}`);
      leaderSvgEl.innerHTML = `
        <defs>
          <filter id="beam-glow" x="-20%" y="-20%" width="140%" height="140%">
            <feGaussianBlur stdDeviation="2.6" result="blur"/>
            <feMerge>
              <feMergeNode in="blur"/>
              <feMergeNode in="SourceGraphic"/>
            </feMerge>
          </filter>
        </defs>
        <path d="M ${x1.toFixed(1)} ${y1.toFixed(1)} L ${elbowX.toFixed(1)} ${y1.toFixed(1)} L ${elbowX.toFixed(1)} ${y2.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)}"
              fill="none" stroke="${col}" stroke-opacity="0.72" stroke-width="1.5" stroke-dasharray="4 3" filter="url(#beam-glow)"/>
        <circle cx="${x1.toFixed(1)}" cy="${y1.toFixed(1)}" r="4" fill="${col}" filter="url(#beam-glow)"/>
        <circle cx="${x1.toFixed(1)}" cy="${y1.toFixed(1)}" r="8" fill="none" stroke="${col}" stroke-opacity="0.45" stroke-width="1.2"/>
        <rect x="${(x2 - 3.5).toFixed(1)}" y="${(y2 - 3.5).toFixed(1)}" width="7" height="7" rx="1.5" fill="${col}" filter="url(#beam-glow)"/>
      `;
    }

    function renderSvg() {
      const asset = currentAsset();
      svgEl.setAttribute("viewBox", `0 0 ${asset.width} ${asset.height}`);
      svgEl.classList.toggle("mode-raw", mode === "raw");
      svgEl.classList.toggle("mode-ar", mode === "ar");
      svgEl.classList.toggle("mode-blueprint", mode === "blueprint");
      svgEl.innerHTML = "";

      const img = document.createElementNS(svgNS, "image");
      img.setAttribute("href", asset.src);
      img.setAttribute("x", "0");
      img.setAttribute("y", "0");
      img.setAttribute("width", String(asset.width));
      img.setAttribute("height", String(asset.height));
      svgEl.appendChild(img);

      for (const hs of hotspots) {
        const g = document.createElementNS(svgNS, "g");
        g.setAttribute("class", `hotspot-group status-${hs.status}${hs.id === activeId ? " is-active" : ""}`);
        g.setAttribute("tabindex", "0");
        g.setAttribute("role", "button");
        g.setAttribute("aria-label", `${hs.word}: ${hs.badge}`);
        g.dataset.hotspotId = hs.id;

        for (const r of rectsFor(hs)) {
          const rect = document.createElementNS(svgNS, "rect");
          rect.setAttribute("class", "hotspot-rect");
          rect.setAttribute("x", String(r.x));
          rect.setAttribute("y", String(r.y));
          rect.setAttribute("width", String(r.w));
          rect.setAttribute("height", String(r.h));
          g.appendChild(rect);
        }

        g.addEventListener("mouseenter", () => {
          if (!lockedId) selectHotspot(hs.id);
        });
        g.addEventListener("focus", () => selectHotspot(hs.id));
        g.addEventListener("click", () => {
          lockedId = lockedId === hs.id ? null : hs.id;
          selectHotspot(hs.id);
        });
        g.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            lockedId = hs.id;
            selectHotspot(hs.id);
          }
        });
        svgEl.appendChild(g);
      }
      requestAnimationFrame(updateLeaderBeam);
    }

    function renderInspector(id) {
      const hs = hotspots.find((h) => h.id === id) || hotspots[3];
      if (!inspectorEl || !hs) return;
      inspectorEl.dataset.status = hs.status || "bridge";

      const asset = currentAsset();
      const firstRect = rectsFor(hs)[0];
      const pad = 6;
      const vx = Math.max(0, firstRect.x - pad);
      const vy = Math.max(0, firstRect.y - pad);
      const vw = Math.min(asset.width - vx, firstRect.w + pad * 2);
      const vh = Math.min(asset.height - vy, firstRect.h + pad * 2);

      const wordCls =
        hs.status === "solved"
          ? "inspector-word solved"
          : hs.status === "total"
            ? "inspector-word total"
            : hs.status === "mystery"
              ? "inspector-word mystery"
              : "inspector-word";

      const badgeCls =
        hs.status === "solved"
          ? "proof-pill amber"
          : hs.status === "total"
            ? "proof-pill emerald"
            : hs.status === "mystery"
              ? "proof-pill rose"
              : hs.status === "bridge"
                ? "proof-pill cyan"
                : "proof-pill violet";

      const linksHtml = (hs.links || [])
        .map((l) => `<span class="link-chip">${escapeHtml(l)}</span>`)
        .join("");

      const dictQuery = encodeURIComponent(hs.dict_query || hs.word);
      const primarySign = hs.primary_sign || hs.word.split("-")[0];
      const galaxyQuery = encodeURIComponent(primarySign);

      inspectorEl.innerHTML = `
        <div class="inspector-top">
          <div>
            <div class="${wordCls}">${escapeHtml(hs.word)}</div>
            <div class="inspector-syllables">${escapeHtml(hs.syllables)}</div>
          </div>
          <span class="${badgeCls}">${escapeHtml(hs.badge)}</span>
        </div>

        <div class="crop-preview-wrap">
          <svg class="crop-svg" viewBox="${vx} ${vy} ${vw} ${vh}" aria-hidden="true">
            <image href="${asset.src}" x="0" y="0" width="${asset.width}" height="${asset.height}" />
          </svg>
          <div class="crop-qty-box">
            <div class="crop-qty-label">Carved Value</div>
            <div class="crop-qty-val">${escapeHtml(hs.qty_label)}</div>
          </div>
        </div>

        <p class="inspector-summary">${escapeHtml(hs.summary)}</p>

        <div class="proof-row">
          <span class="${badgeCls}">${escapeHtml(hs.proof)}</span>
        </div>

        <div class="link-chips">${linksHtml}</div>

        <div class="inspector-actions">
          <a class="inspector-btn" href="/dictionary?q=${dictQuery}">Open in Dictionary →</a>
          <a class="inspector-btn secondary" href="/galaxy?sign=${galaxyQuery}">View “${escapeHtml(primarySign)}” in 3D Galaxy →</a>
        </div>
      `;
      requestAnimationFrame(updateLeaderBeam);
    }

    function syncActiveStates() {
      svgEl.querySelectorAll(".hotspot-group").forEach((g) => {
        g.classList.toggle("is-active", g.dataset.hotspotId === activeId);
      });
      if (eqTermsEl) {
        eqTermsEl.querySelectorAll(".eq-term").forEach((btn) => {
          btn.classList.toggle("is-active", btn.dataset.hotspotId === activeId);
        });
      }
      if (quickWordsEl) {
        quickWordsEl.querySelectorAll(".qw-btn").forEach((btn) => {
          btn.setAttribute("aria-pressed", String(btn.dataset.hotspotId === activeId));
        });
      }
    }

    function selectHotspot(id) {
      activeId = id;
      syncActiveStates();
      renderInspector(id);
    }

    // Subtle 3D Micro-Tilt (+/- 2deg) + RTI Raking-Light Cursor Spotlight
    if (opticalLeftEl && tiltWrapEl && window.matchMedia("(prefers-reduced-motion: no-preference)").matches) {
      opticalLeftEl.addEventListener("pointermove", (e) => {
        if (e.pointerType !== "mouse") return;
        const rect = tiltWrapEl.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
        const tiltY = (nx - 0.5) * 4.0; // +/- 2.0deg max
        const tiltX = (0.5 - ny) * 4.0; // +/- 2.0deg max
        tiltWrapEl.style.setProperty("--tilt-x", `${tiltX.toFixed(2)}deg`);
        tiltWrapEl.style.setProperty("--tilt-y", `${tiltY.toFixed(2)}deg`);
        tiltWrapEl.style.setProperty("--rti-x", `${(nx * 100).toFixed(1)}%`);
        tiltWrapEl.style.setProperty("--rti-y", `${(ny * 100).toFixed(1)}%`);
        tiltWrapEl.style.setProperty("--rti-opacity", "1");
        updateLeaderBeam();
      });

      opticalLeftEl.addEventListener("pointerleave", () => {
        tiltWrapEl.style.setProperty("--tilt-x", "0deg");
        tiltWrapEl.style.setProperty("--tilt-y", "0deg");
        tiltWrapEl.style.setProperty("--rti-opacity", "0");
        requestAnimationFrame(updateLeaderBeam);
      });
    }

    window.addEventListener("resize", () => requestAnimationFrame(updateLeaderBeam));

    if (eqTermsEl) {
      const terms = [
        { id: "re-za", label: "5", cls: "is-solved" },
        { id: "te-tu", label: "56", cls: "" },
        { id: "te-ki", label: "27.5", cls: "" },
        { id: "ku-zu-ni", label: "18", cls: "" },
        { id: "da-si-118", label: "19", cls: "" },
        { id: "i-du-ne-si", label: "5", cls: "" },
      ];
      eqTermsEl.innerHTML = "";
      terms.forEach((t, idx) => {
        if (idx > 0) {
          const op = document.createElement("span");
          op.className = "eq-op";
          op.textContent = "+";
          eqTermsEl.appendChild(op);
        }
        const b = document.createElement("button");
        b.type = "button";
        b.className = `eq-term ${t.cls}`;
        b.dataset.hotspotId = t.id;
        b.textContent = t.label;
        b.addEventListener("mouseenter", () => { if (!lockedId) selectHotspot(t.id); });
        b.addEventListener("click", () => { lockedId = t.id; selectHotspot(t.id); });
        eqTermsEl.appendChild(b);
      });
      const eqOp = document.createElement("span");
      eqOp.className = "eq-op";
      eqOp.textContent = "=";
      eqTermsEl.appendChild(eqOp);

      const totBtn = document.createElement("button");
      totBtn.type = "button";
      totBtn.className = "eq-term is-total";
      totBtn.dataset.hotspotId = "ku-ro";
      totBtn.textContent = "130.5 (KU-RO)";
      totBtn.addEventListener("mouseenter", () => { if (!lockedId) selectHotspot("ku-ro"); });
      totBtn.addEventListener("click", () => { lockedId = "ku-ro"; selectHotspot("ku-ro"); });
      eqTermsEl.appendChild(totBtn);
    }

    if (quickWordsEl) {
      quickWordsEl.innerHTML = "";
      for (const hs of hotspots) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `qw-btn ${hs.status}`;
        btn.dataset.hotspotId = hs.id;
        btn.setAttribute("aria-pressed", String(hs.id === activeId));
        btn.textContent = hs.word;
        btn.addEventListener("click", () => {
          lockedId = null;
          selectHotspot(hs.id);
        });
        quickWordsEl.appendChild(btn);
      }
    }

    modeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        mode = btn.dataset.tabletMode || "ar";
        modeBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        renderSvg();
        renderInspector(activeId);
      });
    });

    renderSvg();
    selectHotspot(activeId);
  }

  // =========================================================================
  // 2. DISCOVERY INTERACTIVE CARDS (HT 31 Cups, Za Altars, Broken Fragments)
  // =========================================================================
  function initDiscoveryWidgets() {
    if (!DATA) return;

    const vGrid = document.getElementById("ht31-vessels-grid");
    if (vGrid && DATA.ht31_vessels) {
      vGrid.innerHTML = DATA.ht31_vessels
        .map(
          (v) => `
          <article class="vessel-card">
            <div class="vessel-head">
              <span class="vessel-word">${escapeHtml(v.word)}</span>
              <span class="vessel-qty">qty ${escapeHtml(v.qty)}</span>
            </div>
            <div class="vessel-icon">Drawn icon: ${escapeHtml(v.icon)}</div>
            <div class="vessel-match"><strong>Trade match:</strong> ${escapeHtml(v.trade_match)}</div>
            <p class="vessel-note">${escapeHtml(v.note)}</p>
          </article>
        `
        )
        .join("");
    }

    const zaWrap = document.getElementById("za-compare");
    if (zaWrap && DATA.za_altars) {
      const slotNames = ["S1 Open", "S2 Peak", "S3 Donor", "S4 Formula", "S5 Verb", "S6 Clause", "S7 Close"];
      zaWrap.innerHTML = DATA.za_altars
        .map((row) => {
          const slotsHtml = row.slots
            .map((val, i) => {
              const isShift = row.highlight && (i === 1 || i === 3 || i === 4);
              return `
                <div class="za-slot ${isShift ? "shift-cell" : ""}">
                  <span class="za-slot-lbl">${slotNames[i]}</span>
                  <span class="za-slot-val">${escapeHtml(val)}</span>
                </div>
              `;
            })
            .join("");
          return `
            <article class="za-row-card ${row.highlight ? "is-shift" : ""}">
              <div class="za-row-head">
                <strong class="mono" style="color:${row.highlight ? "var(--amber)" : "var(--cyan)"}">${escapeHtml(row.id)}</strong>
                <span class="proof-pill ${row.highlight ? "amber" : ""}">${escapeHtml(row.site)}</span>
              </div>
              <div class="za-slots">${slotsHtml}</div>
              <p class="za-note">${escapeHtml(row.note)}</p>
            </article>
          `;
        })
        .join("");
    }

    const bGrid = document.getElementById("broken-grid");
    if (bGrid && DATA.broken_fragments) {
      bGrid.innerHTML = DATA.broken_fragments
        .map((f) => {
          const ctxHtml = escapeHtml(f.context).replace("[?]", "<mark>[?]</mark>");
          const barsHtml = f.preds
            .map(
              (p, i) => `
              <div class="pred-bar-row">
                <span style="color:${i === 0 ? "var(--emerald)" : "var(--text)"};font-weight:${i === 0 ? "700" : "400"}">#${i + 1} ${escapeHtml(p.sign)}</span>
                <div class="pred-track"><div class="pred-fill" style="width:${Math.min(100, Math.round(p.pct * 1.6))}%"></div></div>
                <span style="text-align:right;color:var(--muted)">${p.pct.toFixed(1)}%</span>
              </div>
            `
            )
            .join("");
          return `
            <article class="broken-card">
              <div class="vessel-head">
                <strong class="mono" style="color:var(--cyan)">${escapeHtml(f.id)} · ${escapeHtml(f.site)}</strong>
                <span class="proof-pill">${escapeHtml(f.kind)}</span>
              </div>
              <div class="broken-ctx">${ctxHtml}</div>
              <div class="pred-bars">${barsHtml}</div>
              <p class="vessel-note">${escapeHtml(f.explain)}</p>
            </article>
          `;
        })
        .join("");
    }
  }

  // =========================================================================
  // 3. COMPLETE MINOAN DICTIONARY + WORD DOSSIER MODAL (dictionary.html)
  // =========================================================================
  function initDictionary() {
    const lexTbody = document.getElementById("lex-tbody");
    if (!lexTbody || !DATA || !DATA.lexicon) return;

    const lexSearch = document.getElementById("lex-search");
    const lexCount = document.getElementById("lex-count");
    const filterBtns = Array.from(document.querySelectorAll(".dict-view-btn"));
    const grammarPanel = document.getElementById("dict-grammar-panel");
    const commodityPanel = document.getElementById("dict-commodity-panel");
    const tableWrap = document.getElementById("dict-table-wrap");

    const wordModal = document.getElementById("word-modal");
    const wmTitle = document.getElementById("wm-title");
    const wmBody = document.getElementById("wm-body");
    attachLightDismissFallback(wordModal);

    const galaxySignSet = new Set((DATA.galaxy_signs || []).map((s) => normalizeGalaxySign(s)));

    let currentView = "all";
    let currentQuery = "";

    // Read ?q= deep-link from URL (e.g. from HT 13 inspector or 3D Galaxy)
    const params = new URLSearchParams(window.location.search);
    const initialQ = params.get("q");
    const initialTab = params.get("tab");
    if (initialQ && lexSearch) {
      currentQuery = initialQ;
      lexSearch.value = initialQ;
    }
    if (initialTab && ["all", "cups", "places", "grammar", "ritual"].includes(initialTab)) {
      currentView = initialTab;
      filterBtns.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === currentView)));
    }

    function tierBadgeClass(cat) {
      switch (cat) {
        case "math": return "status-badge status-total";
        case "vessel": return "status-badge status-solved";
        case "knossos": return "status-badge status-bridge";
        case "ritual": return "status-badge status-header";
        case "header": return "status-badge status-solved";
        default: return "status-badge status-intact";
      }
    }

    function openWordModal(entry) {
      if (!wordModal || !wmTitle || !wmBody) return;
      wmTitle.textContent = entry.word;

      // Build clickable per-sign 3D Galaxy jump pills
      const parts = String(entry.word || "")
        .split("-")
        .map((p) => p.trim())
        .filter(Boolean);
      const seen = new Set();
      const signLinks = [];
      for (const part of parts) {
        const norm = normalizeGalaxySign(part);
        if (galaxySignSet.has(norm) && !seen.has(norm)) {
          seen.add(norm);
          signLinks.push(
            `<a class="inspector-btn secondary" href="/galaxy?sign=${encodeURIComponent(norm)}">View “${escapeHtml(norm)}” in 3D Galaxy →</a>`
          );
        }
      }

      const sitesText = entry.sites && entry.sites.length ? entry.sites.join(", ") : "Multiple Cretan sites";
      const commText = entry.commodities && entry.commodities.length ? entry.commodities.join(", ") : "None locked";
      const rootText = entry.paradigm_root || "Standalone stem";

      wmBody.innerHTML = `
        <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:0.65rem">
          <div style="font-size:1.05rem;font-weight:700;color:#fff">${escapeHtml(entry.functional_class)}</div>
          <span class="${tierBadgeClass(entry.category)}">${escapeHtml(entry.tier)}</span>
        </div>

        <p style="margin:0;color:#cbd5e1;line-height:1.65">${escapeHtml(entry.evidence)}</p>

        <div class="word-modal-meta">
          <div class="wm-stat">
            <div class="wm-stat-label">Corpus Count</div>
            <div class="wm-stat-val">${entry.attestations} tablets</div>
          </div>
          <div class="wm-stat">
            <div class="wm-stat-label">Root Family</div>
            <div class="wm-stat-val">${escapeHtml(rootText)}</div>
          </div>
          <div class="wm-stat">
            <div class="wm-stat-label">Commodities</div>
            <div class="wm-stat-val">${escapeHtml(commText)}</div>
          </div>
        </div>

        <div>
          <div class="wm-stat-label" style="margin-bottom:0.35rem">Find-Sites in Crete</div>
          <div style="font-size:0.88rem;color:var(--text)">${escapeHtml(sitesText)}</div>
        </div>

        ${
          signLinks.length
            ? `<div>
                <div class="wm-stat-label" style="margin-bottom:0.45rem">Inspect Individual Carved Symbols in 3D</div>
                <div class="sign-galaxy-links">${signLinks.join("")}</div>
              </div>`
            : ""
        }
      `;

      wordModal.showModal();
    }

    // Render Grammar Affixes & Top Word Families Panel once
    function renderGrammarPanel() {
      if (!grammarPanel || !DATA.grammar_affixes) return;
      const g = DATA.grammar_affixes;
      const prefHtml = g.prefixes
        .map(
          (p) => `
          <a class="affix-card" href="/galaxy?sign=${encodeURIComponent(p.sign)}" title="Inspect ${escapeHtml(p.sign)} in 3D Galaxy">
            <div class="affix-card-head">
              <span style="color:var(--emerald)">${escapeHtml(p.affix)}</span>
              <span style="font-size:0.72rem;color:var(--muted)">${p.paradigm_count} roots</span>
            </div>
            <div class="affix-card-ex">${escapeHtml((p.examples || []).slice(0, 2).join(", "))}</div>
          </a>
        `
        )
        .join("");

      const suffHtml = g.suffixes
        .map(
          (s) => `
          <a class="affix-card" href="/galaxy?sign=${encodeURIComponent(s.sign)}" title="Inspect ${escapeHtml(s.sign)} in 3D Galaxy">
            <div class="affix-card-head">
              <span style="color:var(--violet)">${escapeHtml(s.affix)}</span>
              <span style="font-size:0.72rem;color:var(--muted)">${s.paradigm_count} roots</span>
            </div>
            <div class="affix-card-ex">${escapeHtml((s.examples || []).slice(0, 2).join(", "))}</div>
          </a>
        `
        )
        .join("");

      const parHtml = g.paradigms
        .map(
          (par) => `
          <article class="paradigm-card">
            <div class="vessel-head">
              <span class="mono" style="color:var(--cyan);font-weight:700;font-size:0.96rem">Root: ${escapeHtml(par.root)}</span>
              <span class="proof-pill">${par.form_count} forms</span>
            </div>
            <div class="form-chips">
              ${par.forms.map((f) => `<span class="form-chip">${escapeHtml(f)}</span>`).join("")}
            </div>
          </article>
        `
        )
        .join("");

      grammarPanel.innerHTML = `
        <div class="proof-box" style="margin-top:0">
          <div class="proof-box-title">Verified Grammar Compression · +${g.summary.compression_gain_bits} Bits Saved (z = +${g.summary.z_score}σ, p = ${g.summary.p_value})</div>
          <p>Splitting 944 clean Minoan words into <strong>15 prefixes</strong>, a root stem, and <strong>18 suffixes</strong> compressed the corpus by +275.04 bits (more than 3× random chance at +86.2 bits), revealing <strong>118 multi-form word families</strong>. Click any prefix or suffix below to inspect that symbol in 3D.</p>
        </div>

        <div class="affix-split">
          <div class="affix-box">
            <span class="proof-pill emerald">15 Productive Prefixes</span>
            <div class="affix-chips">${prefHtml}</div>
          </div>
          <div class="affix-box">
            <span class="proof-pill violet">18 Productive Suffixes</span>
            <div class="affix-chips">${suffHtml}</div>
          </div>
        </div>

        <div>
          <p class="eyebrow" style="margin-bottom:0.35rem">Inflected Word Families</p>
          <h3 style="margin:0 0 0.85rem">Top Minoan Root Paradigms</h3>
          <div class="paradigm-grid">${parHtml}</div>
        </div>
      `;
    }

    // Render Commodities & Fractions Panel once
    function renderCommodityPanel() {
      if (!commodityPanel || !DATA.commodity_logograms) return;
      const cardsHtml = DATA.commodity_logograms
        .map(
          (c) => `
          <article class="commodity-card">
            <div class="vessel-head">
              <span class="mono" style="color:var(--amber);font-weight:800;font-size:1.04rem">${escapeHtml(c.sign)}</span>
              <span class="proof-pill">${escapeHtml(c.kind)}</span>
            </div>
            <div style="font-weight:700;color:#fff;font-size:0.96rem">${escapeHtml(c.name)}</div>
            <p class="vessel-note">${escapeHtml(c.note)}</p>
            <div class="proof-row"><span class="proof-pill emerald">${escapeHtml(c.proof)}</span></div>
            ${
              c.galaxy_sign
                ? `<div style="margin-top:0.3rem"><a class="inspector-btn secondary" href="/galaxy?sign=${encodeURIComponent(c.galaxy_sign)}">View ${escapeHtml(c.galaxy_sign)} in 3D Galaxy →</a></div>`
                : ""
            }
          </article>
        `
        )
        .join("");

      commodityPanel.innerHTML = `
        <div>
          <p class="eyebrow" style="margin-bottom:0.35rem">Visual Accounting Signs &amp; Fractions</p>
          <h3 style="margin:0 0 0.85rem">Minoan Commodities &amp; Solved Fractions</h3>
          <div class="commodity-grid">${cardsHtml}</div>
        </div>
      `;
    }

    function matchesView(e) {
      if (currentView === "all") return true;
      if (currentView === "cups") return e.category === "vessel" || e.category === "math" || e.category === "header";
      if (currentView === "places") {
        return e.category === "knossos" || /ida|dikte|phaistos|kydonia|peak|sanctuary|toponym/i.test(e.evidence + " " + e.functional_class);
      }
      if (currentView === "ritual") return e.category === "ritual";
      if (currentView === "grammar") return Boolean(e.paradigm_root) || e.category === "morph";
      return true;
    }

    function render() {
      const q = currentQuery.trim().toLowerCase();
      const filtered = DATA.lexicon.filter((e) => {
        if (!matchesView(e)) return false;
        if (!q) return true;
        const hay = [
          e.word,
          e.functional_class,
          e.tier,
          e.evidence,
          (e.sites || []).join(" "),
          (e.commodities || []).join(" "),
          e.paradigm_root || "",
        ]
          .join(" ")
          .toLowerCase();
        return hay.includes(q);
      });

      if (grammarPanel) grammarPanel.hidden = currentView !== "grammar";
      if (commodityPanel) commodityPanel.hidden = currentView !== "cups";
      if (tableWrap) tableWrap.hidden = false;

      if (lexCount) {
        lexCount.textContent = `Showing ${filtered.length} of ${DATA.lexicon.length} anchored Minoan words · Click any row to inspect & jump to 3D symbols`;
      }

      const frag = document.createDocumentFragment();
      if (filtered.length === 0) {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td colspan="5" style="text-align:center;color:var(--muted);padding:1.5rem">No dictionary entries match “${escapeHtml(currentQuery)}” in this tab. Try switching to “All 100 Words”.</td>`;
        frag.appendChild(tr);
      } else {
        for (const e of filtered) {
          const tr = document.createElement("tr");
          tr.className = "dict-row";
          tr.tabIndex = 0;
          tr.setAttribute("role", "button");
          tr.setAttribute("aria-label", `Inspect ${e.word}: ${e.functional_class}`);
          const sitesNote = e.sites && e.sites.length ? ` (${e.sites.slice(0, 2).join(", ")})` : "";
          tr.innerHTML = `
            <th scope="row">${escapeHtml(e.word)}<span class="dict-row-hint" aria-hidden="true">↗</span></th>
            <td>${escapeHtml(e.functional_class)}</td>
            <td><span class="${tierBadgeClass(e.category)}">${escapeHtml(e.tier)}</span></td>
            <td class="mono">${e.attestations}</td>
            <td>${escapeHtml(e.evidence)}${escapeHtml(sitesNote)}</td>
          `;
          tr.addEventListener("click", () => openWordModal(e));
          tr.addEventListener("keydown", (ev) => {
            if (ev.key === "Enter" || ev.key === " ") {
              ev.preventDefault();
              openWordModal(e);
            }
          });
          frag.appendChild(tr);
        }
      }

      lexTbody.innerHTML = "";
      lexTbody.appendChild(frag);
    }

    renderGrammarPanel();
    renderCommodityPanel();

    if (lexSearch) {
      lexSearch.addEventListener("input", (e) => {
        currentQuery = e.target.value;
        render();
      });
    }

    filterBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        currentView = btn.dataset.view || "all";
        filterBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        render();
      });
    });

    render();
  }

  // =========================================================================
  // 4. NATIVE <dialog closedby="any"> LIGHTBOX + BIBTEX COPY
  // =========================================================================
  function initLightboxAndCopy() {
    const lightbox = document.getElementById("lightbox");
    const lightboxImg = document.getElementById("lightbox-img");
    const lightboxTitle = document.getElementById("lightbox-title");

    if (lightbox && lightboxImg && lightboxTitle) {
      document.querySelectorAll("[data-lightbox-src]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const src = btn.getAttribute("data-lightbox-src");
          const title = btn.getAttribute("data-lightbox-title") || "Figure Preview";
          const img = btn.querySelector("img");
          lightboxImg.src = src;
          lightboxImg.alt = img ? img.alt : title;
          lightboxTitle.textContent = title;
          lightbox.showModal();
        });
      });

      lightbox.addEventListener("close", () => {
        lightbox.returnValue = "";
      });
      attachLightDismissFallback(lightbox);
    }

    const copyBtn = document.getElementById("copy-bibtex");
    const bibCode = document.getElementById("bibtex-code");
    if (copyBtn && bibCode && navigator.clipboard) {
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(bibCode.textContent || "");
          copyBtn.textContent = "Copied!";
          setTimeout(() => {
            copyBtn.textContent = "Copy BibTeX";
          }, 1800);
        } catch {
          copyBtn.textContent = "Select & Copy";
        }
      });
    }
  }

  initHt13ClayStage();
  initDiscoveryWidgets();
  initDictionary();
  initLightboxAndCopy();
})();
