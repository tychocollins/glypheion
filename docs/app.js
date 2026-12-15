/* GLYPHEION — Shared Multi-Page Controller
   Powers: Hover-on-Clay HT 13 SVG Stage, Tablets Explorer, 100-Word Lexicon, Lightbox & BibTeX */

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

  // =========================================================================
  // 1. INTERACTIVE HOVER-ON-CLAY HT 13 STAGE (Home & Tablets Pages)
  // =========================================================================
  function initHt13ClayStage() {
    const svgEl = document.getElementById("ht13-svg");
    const inspectorEl = document.getElementById("ht13-inspector");
    const eqTermsEl = document.getElementById("ht13-equation");
    const quickWordsEl = document.getElementById("ht13-quick-words");
    if (!svgEl || !DATA || !DATA.ht13_stage) return;

    const stage = DATA.ht13_stage;
    const hotspots = stage.hotspots;
    let mode = "facsimile"; // Default crisp dark vector blueprint; toggleable to real clay photo!
    let activeId = "re-za"; // Default pulsing amber highlight: the 131 vs 130.5 chipped clay mystery!
    let lockedId = null;

    const modeBtns = Array.from(document.querySelectorAll("[data-tablet-mode]"));
    const svgNS = "http://www.w3.org/2000/svg";

    function currentAsset() {
      return mode === "photo" ? stage.photo : stage.facsimile;
    }

    function rectsFor(hs) {
      return mode === "photo" ? hs.photo_rects : hs.facsimile_rects;
    }

    function renderSvg() {
      const asset = currentAsset();
      svgEl.setAttribute("viewBox", `0 0 ${asset.width} ${asset.height}`);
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
          if (!lockedId) selectHotspot(hs.id, false);
        });
        g.addEventListener("focus", () => selectHotspot(hs.id, false));
        g.addEventListener("click", () => {
          lockedId = lockedId === hs.id ? null : hs.id;
          selectHotspot(hs.id, true);
        });
        g.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            lockedId = hs.id;
            selectHotspot(hs.id, true);
          }
        });
        svgEl.appendChild(g);
      }
    }

    function renderInspector(id) {
      const hs = hotspots.find((h) => h.id === id) || hotspots[3];
      if (!inspectorEl || !hs) return;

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
      `;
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

    // Build interactive running-sum equation bar: 5 + 56 + 27.5 + 18 + 19 + 5 = 130.5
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

    // Build quick word chips for easy mobile tapping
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

    // Mode toggle (Vector Blueprint vs Real Clay Photo)
    modeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        mode = btn.dataset.tabletMode || "facsimile";
        modeBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        renderSvg();
        renderInspector(activeId);
      });
    });

    renderSvg();
    selectHotspot(activeId);
  }

  // =========================================================================
  // 2. ACCESSIBLE TABS (Tablets Page)
  // =========================================================================
  function initTabs() {
    const tablist = document.querySelector('[role="tablist"]');
    if (!tablist) return;
    const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
    const panels = tabs.map((t) =>
      document.querySelector(`[role="tabpanel"][aria-labelledby="${CSS.escape(t.id)}"]`)
    );

    function activateTab(idx, focusTab = false) {
      tabs.forEach((t, i) => {
        const selected = i === idx;
        t.setAttribute("aria-selected", String(selected));
        t.tabIndex = selected ? 0 : -1;
        const panel = panels[i];
        if (panel) {
          if (selected) {
            panel.hidden = false;
            panel.tabIndex = 0;
          } else {
            panel.hidden = "until-found";
            panel.removeAttribute("tabindex");
          }
        }
      });
      if (focusTab) tabs[idx].focus();
      tabs[idx].scrollIntoView({ block: "nearest", inline: "nearest" });
    }

    tabs.forEach((tab, idx) => {
      tab.tabIndex = idx === 0 ? 0 : -1;
      tab.addEventListener("click", () => activateTab(idx, false));
      tab.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight") {
          e.preventDefault();
          activateTab((idx + 1) % tabs.length, true);
        } else if (e.key === "ArrowLeft") {
          e.preventDefault();
          activateTab((idx - 1 + tabs.length) % tabs.length, true);
        } else if (e.key === "Home") {
          e.preventDefault();
          activateTab(0, true);
        } else if (e.key === "End") {
          e.preventDefault();
          activateTab(tabs.length - 1, true);
        }
      });
    });

    panels.forEach((panel, idx) => {
      if (!panel) return;
      panel.addEventListener("beforematch", () => activateTab(idx, false));
    });

    // Support URL hash deep links like /tablets.html#ht31
    const hashMap = { "#ht13": 0, "#ht31": 1, "#za": 2, "#broken": 3 };
    if (window.location.hash in hashMap) {
      activateTab(hashMap[window.location.hash], false);
    }
  }

  // =========================================================================
  // 3. TABLETS PAGE RENDERERS (HT 31 Vessels, Za Altars, Broken Fragments)
  // =========================================================================
  function initTabletsRenderers() {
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
  // 4. SEARCHABLE 100-WORD LEXICON (Lexicon Page)
  // =========================================================================
  function initLexicon() {
    const lexTbody = document.getElementById("lex-tbody");
    if (!lexTbody || !DATA || !DATA.lexicon) return;

    const lexSearch = document.getElementById("lex-search");
    const lexCount = document.getElementById("lex-count");
    const filterBtns = Array.from(document.querySelectorAll(".filter-btn"));
    let currentCat = "all";
    let currentQuery = "";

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

    function render() {
      const q = currentQuery.trim().toLowerCase();
      const filtered = DATA.lexicon.filter((e) => {
        if (currentCat !== "all" && e.category !== currentCat) return false;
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

      if (lexCount) {
        lexCount.textContent = `Showing ${filtered.length} of ${DATA.lexicon.length} anchored Minoan words`;
      }

      const frag = document.createDocumentFragment();
      for (const e of filtered) {
        const tr = document.createElement("tr");
        const sitesNote = e.sites && e.sites.length ? ` (${e.sites.slice(0, 2).join(", ")})` : "";
        tr.innerHTML = `
          <th scope="row">${escapeHtml(e.word)}</th>
          <td>${escapeHtml(e.functional_class)}</td>
          <td><span class="${tierBadgeClass(e.category)}">${escapeHtml(e.tier)}</span></td>
          <td class="mono">${e.attestations}</td>
          <td>${escapeHtml(e.evidence)}${escapeHtml(sitesNote)}</td>
        `;
        frag.appendChild(tr);
      }
      lexTbody.innerHTML = "";
      lexTbody.appendChild(frag);
    }

    if (lexSearch) {
      lexSearch.addEventListener("input", (e) => {
        currentQuery = e.target.value;
        render();
      });
    }

    filterBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        currentCat = btn.dataset.cat || "all";
        filterBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        render();
      });
    });

    render();
  }

  // =========================================================================
  // 5. NATIVE <dialog closedby="any"> LIGHTBOX + BIBTEX COPY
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

      if (!("closedBy" in HTMLDialogElement.prototype)) {
        const outside = (e, dlg) => {
          const r = dlg.getBoundingClientRect();
          return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
        };
        let pressedOutside = false;
        lightbox.addEventListener("pointerdown", (e) => {
          pressedOutside = outside(e, lightbox);
        });
        lightbox.addEventListener("pointerup", (e) => {
          if (pressedOutside && outside(e, lightbox)) lightbox.close();
        });
      }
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
  initTabs();
  initTabletsRenderers();
  initLexicon();
  initLightboxAndCopy();
})();
