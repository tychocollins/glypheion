/* GLYPHEION — Interactive Research Microsite Controller
   Zero external dependencies · Follows Modern Web Guidance patterns */

(() => {
  "use strict";

  const DATA = window.GLYPHEION_DATA;
  if (!DATA) return;

  // =========================================================================
  // 1. HERO INTERACTIVE HT 13 WINE RECEIPT WIDGET
  // =========================================================================
  const ht13Lines = document.getElementById("ht13-lines");
  const ht13Detail = document.getElementById("ht13-detail");
  let activeHt13Index = 1; // Default: Line 2 RE-ZA (the 131 vs. 130.5 chipped-clay mystery!)

  function renderHt13Detail(idx) {
    const row = DATA.ht13_rows[idx];
    if (!row || !ht13Detail) return;

    const carvedCls =
      row.status === "solved"
        ? "ht13-carved solved"
        : row.status === "total"
          ? "ht13-carved total"
          : "ht13-carved";

    const proofCls =
      row.status === "solved"
        ? "proof-pill amber"
        : row.status === "total"
          ? "proof-pill emerald"
          : row.status === "mystery"
            ? "proof-pill rose"
            : "proof-pill cyan";

    ht13Detail.innerHTML = `
      <p class="ht13-detail-row">
        <strong>Carved on clay (${escapeHtml(row.line)}):</strong>
        <span class="${carvedCls}">${escapeHtml(row.carved)}</span>
      </p>
      <p class="ht13-detail-row">
        <strong>In plain English:</strong> ${escapeHtml(row.plain_english)}
      </p>
      <div class="proof-row" style="margin-top:0.2rem">
        <span class="${proofCls}">${escapeHtml(row.proof_pill)}</span>
      </div>
    `;
  }

  function renderHt13Widget() {
    if (!ht13Lines) return;
    ht13Lines.innerHTML = "";

    DATA.ht13_rows.forEach((row, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.setAttribute("role", "option");
      btn.setAttribute("aria-selected", String(idx === activeHt13Index));
      btn.className = "ht13-line-btn";
      if (row.status === "solved") btn.classList.add("is-solved");
      if (row.status === "total") btn.classList.add("is-total");

      btn.innerHTML = `
        <span class="ht13-btn-top">
          <span>${escapeHtml(row.line)}</span>
          <span class="ht13-btn-qty">${escapeHtml(row.reading)}</span>
        </span>
        <span class="ht13-btn-word">${escapeHtml(row.short_label)}</span>
      `;

      btn.addEventListener("click", () => {
        activeHt13Index = idx;
        for (const b of ht13Lines.querySelectorAll(".ht13-line-btn")) {
          b.setAttribute("aria-selected", "false");
        }
        btn.setAttribute("aria-selected", "true");
        renderHt13Detail(idx);
      });

      ht13Lines.appendChild(btn);
    });

    renderHt13Detail(activeHt13Index);
  }

  // =========================================================================
  // 2. ACCESSIBLE 5-TAB DISCOVERIES INTERFACE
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

    panels.forEach((panel, idx) => {
      if (!panel) return;
      panel.addEventListener("beforematch", () => activateTab(idx, false));
    });
  }

  // =========================================================================
  // 3. SEARCHABLE 100 ANCHORED MINOAN WORDS TABLE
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

  // =========================================================================
  // 5. COPY BIBTEX BUTTON
  // =========================================================================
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

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  renderHt13Widget();
  renderLexicon();
})();
