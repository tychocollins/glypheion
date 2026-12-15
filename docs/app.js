/* GLYPHEION — Interactive Research Microsite Controller
   Zero external dependencies · Follows Modern Web Guidance patterns */

(() => {
  "use strict";

  const DATA = window.GLYPHEION_DATA;
  if (!DATA) return;

  // =========================================================================
  // 1. INTERACTIVE HT 13 WINE LEDGER EXPLORER
  // =========================================================================
  const ht13Tbody = document.getElementById("ht13-tbody");
  const ht13Detail = document.getElementById("ht13-detail");
  let activeHt13Index = 1; // Default highlight: L2 RE-ZA (chipped-clay solve!)

  function statusClass(status) {
    return `status-badge status-${status || "intact"}`;
  }

  function renderHt13Detail(idx) {
    const row = DATA.ht13_rows[idx];
    if (!row || !ht13Detail) return;

    const tagsHtml = row.cross_tablets
      .map((t) => `<span class="mini-tag">${escapeHtml(t)}</span>`)
      .join("");

    ht13Detail.innerHTML = `
      <div class="ht13-detail-head">
        <span class="ht13-detail-word">${escapeHtml(row.line)} · ${escapeHtml(row.word)}</span>
        <span class="${statusClass(row.status)}">${escapeHtml(row.status_label)}</span>
      </div>
      <p><strong>Palace Network Role:</strong> ${escapeHtml(row.role)}</p>
      <p>${escapeHtml(row.plain_english)}</p>
      <div class="ht13-algebra">${escapeHtml(row.algebra)}</div>
      <div class="tag-list">${tagsHtml}</div>
    `;
  }

  function renderHt13Table() {
    if (!ht13Tbody) return;
    ht13Tbody.innerHTML = "";
    DATA.ht13_rows.forEach((row, idx) => {
      const tr = document.createElement("tr");
      tr.className = "interactive-row";
      tr.tabIndex = 0;
      tr.setAttribute("aria-selected", String(idx === activeHt13Index));

      tr.innerHTML = `
        <th scope="row">${escapeHtml(row.line)}</th>
        <td class="mono">${escapeHtml(row.word)}</td>
        <td class="mono">${escapeHtml(row.reading)}</td>
        <td><span class="${statusClass(row.status)}">${escapeHtml(row.status_label)}</span></td>
      `;

      const select = () => {
        activeHt13Index = idx;
        for (const el of ht13Tbody.querySelectorAll("tr")) {
          el.setAttribute("aria-selected", "false");
        }
        tr.setAttribute("aria-selected", "true");
        renderHt13Detail(idx);
      };

      tr.addEventListener("click", select);
      tr.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          select();
        }
      });
      ht13Tbody.appendChild(tr);
    });
    renderHt13Detail(activeHt13Index);
  }

  // =========================================================================
  // 2. ACCESSIBLE TABS (aria-selected + hidden="until-found" + beforematch sync)
  // =========================================================================
  const tablist = document.querySelector('[role="tablist"]');
  if (tablist) {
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

    // Reveal matching tab panel automatically on browser Find-in-Page
    panels.forEach((panel, idx) => {
      if (!panel) return;
      panel.addEventListener("beforematch", () => activateTab(idx, false));
    });
  }

  // =========================================================================
  // 3. SEARCHABLE & FILTERABLE 100-WORD EMPIRICAL MINOAN LEXICON
  // =========================================================================
  const lexTbody = document.getElementById("lex-tbody");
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

  function renderLexicon() {
    if (!lexTbody) return;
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
      lexCount.textContent = `Showing ${filtered.length} of ${DATA.lexicon.length} constrained Linear A entries`;
    }

    const frag = document.createDocumentFragment();
    for (const e of filtered) {
      const tr = document.createElement("tr");
      const sitesNote = e.sites && e.sites.length ? ` · ${e.sites.slice(0, 2).join(", ")}` : "";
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
      renderLexicon();
    });
  }

  filterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      currentCat = btn.dataset.cat || "all";
      filterBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      renderLexicon();
    });
  });

  // =========================================================================
  // 4. NATIVE <dialog closedby="any"> HIGH-RES LIGHTBOX + SAFARI FALLBACK
  // =========================================================================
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

    // Reset returnValue on close (Modern Web Guidance dialog best practice)
    lightbox.addEventListener("close", () => {
      lightbox.returnValue = "";
    });

    // Fallback for browsers without native closedby="any" (e.g. Safari)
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

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  renderHt13Table();
  renderLexicon();
})();
