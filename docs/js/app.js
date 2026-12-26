/* Interactive 3D Web Portal for the Human CaV1.1-3.3 Peptide Toxin Structural Atlas */
(function () {
  "use strict";

  // High-contrast isoform colors on white canvas (harmonized with channel_palette_v2.csv)
  const ISOFORM_DISPLAY_HEX = {
    "Cav1.1": "#26407A",
    "Cav1.2": "#3B66B2",
    "Cav1.3": "#5B89C8",
    "Cav1.4": "#7FA6DE",
    "Cav2.1": "#0D6E7A",
    "Cav2.2": "#1F9FB0",
    "Cav2.3": "#38B6C4",
    "Cav3.1": "#1A7A58",
    "Cav3.2": "#3CA377",
    "Cav3.3": "#6CC098",
    "minusNP": "#F1605D",
    "plusNP": "#721F81",
    "EXP": "#2D3748",
  };

  const DOMAIN_COLORS = {
    "Pore": "#6A3D9A",
    "VSD-I": "#2B7BBA",
    "VSD-II": "#159A88",
    "VSD-III": "#D97724",
    "VSD-IV": "#C83E73",
  };

  const REPEAT_COLORS = {
    "I": "#3B66B2",
    "II": "#159A88",
    "III": "#D97724",
    "IV": "#B73779",
  };

  const ALPHA1_NEUTRAL = "#334155";
  const ALPHA2DELTA_HEX = "#A78BFA";
  const DISULFIDE_GOLD = "#D49B00";

  const state = {
    atlas: null,
    allPosesById: new Map(),
    posesByToxin: new Map(),
    spliceByToxin: new Map(),
    expByToxin: new Map(),
    pdbTextCache: new Map(),
    contactJsonCache: new Map(),

    // Active table filters
    tierFilter: "stage2", // "strong" | "stage2" | "stage1" | "catalog"
    searchQuery: "",
    channelFilter: "ALL",
    siteFilter: "ALL",
    scaffoldFilter: "ALL",
    animalFilter: "ALL",
    sortKey: "default",
    sortAsc: true,
    filteredRows: [],

    // Active 3D selection & options
    activePoseId: null,
    activeCatalogToxinId: null,
    activeContactData: null,
    overlayIds: new Set(),
    activeSpotlightId: null,
    highlightToxinRange: null,
    focusedContactIdx: null,

    channelColorMode: "neutral", // "neutral" | "domains" | "repeats"
    showSurface: false,
    showA2D: true,
    showContacts: false,
    showMembrane: true,
    lastCameraView: "side",

    // 3Dmol viewer instance & active references
    viewer: null,
    primaryModel: null,
    overlayModels: new Map(),
    surfaceObj: null,
    renderToken: 0,
  };

  // -------------------------------------------------------------------------
  // Data Fetching & Gzip Decompression
  // -------------------------------------------------------------------------

  async function fetchPdbText(relPath) {
    if (state.pdbTextCache.has(relPath)) {
      return state.pdbTextCache.get(relPath);
    }
    const resp = await fetch(relPath);
    if (!resp.ok) {
      throw new Error("Failed to load structure: " + relPath + " (" + resp.status + ")");
    }
    const buf = await resp.arrayBuffer();
    const bytes = new Uint8Array(buf);
    let text;
    if (bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
      if (typeof DecompressionStream === "undefined") {
        throw new Error("Browser does not support native DecompressionStream('gzip').");
      }
      const ds = new DecompressionStream("gzip");
      const decompressedStream = new Blob([bytes]).stream().pipeThrough(ds);
      text = await new Response(decompressedStream).text();
    } else {
      text = new TextDecoder("utf-8").decode(bytes);
    }
    state.pdbTextCache.set(relPath, text);
    return text;
  }

  async function fetchContactData(relPath) {
    if (!relPath) return null;
    if (state.contactJsonCache.has(relPath)) {
      return state.contactJsonCache.get(relPath);
    }
    const resp = await fetch(relPath);
    if (!resp.ok) return null;
    const data = await resp.json();
    state.contactJsonCache.set(relPath, data);
    return data;
  }

  // -------------------------------------------------------------------------
  // Formatting Helpers
  // -------------------------------------------------------------------------

  function escapeHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function shortToxinName(rawName) {
    if (!rawName) return "";
    let s = String(rawName).split("(")[0].trim();
    if (s.includes(" / ")) s = s.split(" / ")[0].trim();
    return s;
  }

  function formatNarrative(text) {
    if (!text) return "";
    let s = String(text)
      .replace(/(\d)\s*A\^2\b/g, "$1 Å²")
      .replace(/(\d)\s*A\b/g, "$1 Å")
      .replace(/\bDelta I_sc\b/g, "ΔI_sc")
      .replace(/\balpha2delta\b/gi, "α₂δ")
      .replace(/\balpha1\b/gi, "α₁");
    return s.charAt(0).toUpperCase() + s.slice(1);
  }

  function heteroatomColorFunc(carbonHex) {
    return function (atom) {
      const el = (atom.elem || "").toUpperCase();
      if (el === "N") return "#2563EB";
      if (el === "O") return "#DC2626";
      if (el === "S") return "#EAB308";
      if (el === "P") return "#EA580C";
      return carbonHex;
    };
  }

  function formatCaVHtml(escapedHtml) {
    return String(escapedHtml || "").replace(/\bCa[Vv](?=[0-9.\s–-]|$|[),])/g, "Ca<sub>V</sub>");
  }

  function formatNum(val, digits) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    return Number(val).toFixed(digits);
  }

  function tierBadgeClass(tierText) {
    const t = String(tierText || "");
    if (t.includes("Strong")) return "badge-strong";
    if (t.includes("Stage 2") || t.includes("Good Funnel")) return "badge-stage2";
    if (t.includes("Stage 1") || t.includes("Converged")) return "badge-stage1";
    return "badge-unconv";
  }

  function overlayColorForPose(poseObj) {
    if (!poseObj) return "#721f81";
    if (poseObj.is_exp) return ISOFORM_DISPLAY_HEX.EXP;
    if (poseObj.isoform && ISOFORM_DISPLAY_HEX[poseObj.isoform]) {
      return ISOFORM_DISPLAY_HEX[poseObj.isoform];
    }
    return ISOFORM_DISPLAY_HEX[poseObj.channel] || poseObj.hex_code || "#721f81";
  }

  function overlayShortLabel(poseObj) {
    if (!poseObj) return "";
    if (poseObj.is_exp) {
      return "Cryo-EM " + poseObj.pdb_id + " (" + poseObj.channel + ")";
    }
    if (poseObj.isoform_label) {
      return poseObj.channel + " " + poseObj.isoform_label;
    }
    const cSuffix = poseObj.cluster_rank && poseObj.cluster_rank > 1 ? " (c" + poseObj.cluster_rank + ")" : "";
    const vTag = poseObj.complex_id && poseObj.complex_id.includes("__onetemplate") ? " [1-tmpl]" : "";
    return poseObj.channel + cSuffix + vTag + (poseObj.site_label ? " · " + poseObj.site_label : "");
  }

  // -------------------------------------------------------------------------
  // Initialization
  // -------------------------------------------------------------------------

  async function init() {
    const viewerEl = document.getElementById("mol-viewer");
    state.viewer = $3Dmol.createViewer(viewerEl, {
      backgroundColor: "#ffffff",
      antialias: true,
      cartoonQuality: 8,
    });

    const resp = await fetch("data/atlas_index.json");
    if (!resp.ok) {
      throw new Error("Could not load data/atlas_index.json (" + resp.status + ")");
    }
    state.atlas = await resp.json();

    // Index all 158 main poses
    for (const p of state.atlas.poses) {
      state.allPosesById.set(p.pose_id, p);
      if (!state.posesByToxin.has(p.toxin_id)) {
        state.posesByToxin.set(p.toxin_id, []);
      }
      state.posesByToxin.get(p.toxin_id).push(p);
    }

    // Index 6 exon 31a +/-NP splice poses
    for (const sp of state.atlas.splice_benchmark || []) {
      const normalized = Object.assign({}, sp, {
        complex_id: sp.pose_id,
        channel_family: sp.channel.slice(0, 4),
        cluster_rank: 1,
        tier_badge: "Splice Benchmark",
        source_kind: "FlexPepDock Exon 31a Splice (1,000 decoys)",
        is_splice: true,
      });
      state.allPosesById.set(normalized.pose_id, normalized);
      if (!state.spliceByToxin.has(normalized.toxin_id)) {
        state.spliceByToxin.set(normalized.toxin_id, []);
      }
      state.spliceByToxin.get(normalized.toxin_id).push(normalized);
    }

    // Index 3 experimental cryo-EM reference complexes
    for (const ex of state.atlas.experimental_benchmarks || []) {
      const tMeta = state.atlas.toxins[ex.toxin_id] || {};
      const normalized = {
        pose_id: ex.pose_id,
        pdb_id: ex.pdb_id,
        toxin_id: ex.toxin_id,
        toxin_name: tMeta.toxin_name || ex.toxin_id,
        channel: ex.channel,
        resolution_A: ex.resolution_A,
        com_xyz: ex.com_xyz,
        pdb_file: ex.pdb_file,
        is_exp: true,
        hex_code: ISOFORM_DISPLAY_HEX.EXP,
      };
      state.allPosesById.set(normalized.pose_id, normalized);
      if (!state.expByToxin.has(ex.toxin_id)) {
        state.expByToxin.set(ex.toxin_id, []);
      }
      state.expByToxin.get(ex.toxin_id).push(normalized);
    }

    renderSpotlightBar();
    renderOverviewSpotlights();
    renderTaxonomyView();
    bindEvents();
    syncToolbarButtons();
    applyFiltersAndRenderTable();

    const deepPoseId = readPoseFromHash();
    if (deepPoseId && state.allPosesById.has(deepPoseId)) {
      switchView("explorer");
      await selectPose(deepPoseId);
      return;
    }

    // Launch default spotlight preset: Emergent Membrane Loop T059 PnTx3-6!
    const defaultSpot = (state.atlas.spotlights || []).find((s) => s.id === "membrane_t059") || state.atlas.spotlights[0];
    if (defaultSpot) {
      await activateSpotlight(defaultSpot.id);
    } else if (state.filteredRows.length > 0) {
      await selectPose(state.filteredRows[0].pose_id);
    }
  }

  // Deep link: #pose=<pose_id> opens the explorer on that pose
  function readPoseFromHash() {
    const m = /[#&]pose=([^&]+)/.exec(location.hash);
    return m ? decodeURIComponent(m[1]) : null;
  }

  function switchView(viewName) {
    document.body.classList.toggle("is-compact", viewName !== "overview");
    const ov = document.getElementById("view-overview");
    const ex = document.getElementById("view-explorer");
    const tx = document.getElementById("view-taxonomy");
    if (ov) ov.style.display = viewName === "overview" ? "block" : "none";
    if (ex) ex.style.display = viewName === "explorer" ? "block" : "none";
    if (tx) tx.style.display = viewName === "taxonomy" ? "block" : "none";
    document.querySelectorAll(".nav-tab[data-view]").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-view") === viewName);
    });
    if (viewName === "explorer" && state.viewer) {
      requestAnimationFrame(() => {
        state.viewer.resize();
        orientCamera(state.lastCameraView || "side");
      });
    }
  }

  function renderOverviewSpotlights() {
    const grid = document.getElementById("overview-spotlights-grid");
    if (!grid || !state.atlas) return;
    grid.innerHTML = (state.atlas.spotlights || [])
      .map((sp) => {
        const p = state.allPosesById.get(sp.primary_pose_id);
        const accent = (p && p.hex_code) || "#721f81";
        const chColor = (p && ISOFORM_DISPLAY_HEX[p.channel]) || "#3f3f46";
        const chLabel = p ? p.channel.replace("Cav", "CaV") : "";
        return (
          '<button type="button" class="overview-spot-card" data-ov-spotlight="' +
          escapeHtml(sp.id) +
          '" style="--spot-accent:' +
          escapeHtml(accent) +
          ';">' +
          '<div class="ov-spot-top">' +
          '<span class="ov-spot-dot" style="background:' +
          escapeHtml(accent) +
          '"></span>' +
          (chLabel
            ? '<span class="badge-channel" style="background:' +
              escapeHtml(chColor) +
              '; font-size:10px; padding:1px 7px;">' +
              formatCaVHtml(escapeHtml(chLabel)) +
              "</span>"
            : "") +
          "</div>" +
          '<div class="ov-spot-title">' +
          formatCaVHtml(escapeHtml(formatNarrative(sp.title || sp.pill || sp.id))) +
          "</div>" +
          '<div class="ov-spot-desc">' +
          formatCaVHtml(escapeHtml(formatNarrative(sp.narrative || ""))) +
          "</div>" +
          '<div class="ov-spot-cta">Inspect in 3D &rarr;</div>' +
          "</button>"
        );
      })
      .join("");

    grid.querySelectorAll(".overview-spot-card[data-ov-spotlight]").forEach((card) => {
      card.addEventListener("click", async () => {
        const sid = card.getAttribute("data-ov-spotlight");
        switchView("explorer");
        await activateSpotlight(sid);
      });
    });
  }

  // -------------------------------------------------------------------------
  // Spotlights Bar
  // -------------------------------------------------------------------------

  function renderSpotlightBar() {
    const bar = document.getElementById("spotlight-bar-pills");
    const labelHtml = '<span class="spotlight-label">Reviewer Spotlights:</span>';
    const buttons = (state.atlas.spotlights || [])
      .map(
        (sp) =>
          '<button type="button" class="spotlight-pill" data-spotlight-id="' +
          escapeHtml(sp.id) +
          '">' +
          formatCaVHtml(escapeHtml(sp.pill)) +
          "</button>"
      )
      .join("");
    bar.innerHTML = labelHtml + buttons;

    bar.querySelectorAll(".spotlight-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        activateSpotlight(btn.getAttribute("data-spotlight-id"));
      });
    });
  }

  async function activateSpotlight(spotlightId) {
    const sp = (state.atlas.spotlights || []).find((s) => s.id === spotlightId);
    if (!sp) return;

    state.activeSpotlightId = sp.id;
    state.showMembrane = Boolean(sp.show_membrane);
    state.showContacts = Boolean(sp.show_contacts);
    state.highlightToxinRange = sp.highlight_toxin_range || null;
    state.focusedContactIdx = null;
    syncToolbarButtons();

    document.querySelectorAll(".spotlight-pill").forEach((el) => {
      el.classList.toggle("active", el.getAttribute("data-spotlight-id") === sp.id);
    });

    const banner = document.getElementById("story-banner");
    document.getElementById("story-title").innerHTML = formatCaVHtml(escapeHtml(formatNarrative(sp.title)));
    document.getElementById("story-text").innerHTML = formatCaVHtml(escapeHtml(formatNarrative(sp.narrative)));
    banner.classList.add("visible");

    // Ensure if primary pose is Stage-1-only or weak-funnel (e.g. T001 onetemplate or T117 Cav2.2),
    // table highlights it cleanly if visible
    const overlays = new Set(sp.overlay_pose_ids || []);
    await loadPoseScene(sp.primary_pose_id, overlays, sp.camera_view || "side");
  }

  // -------------------------------------------------------------------------
  // Table Filtering, Sorting & Rendering
  // -------------------------------------------------------------------------

  function applyFiltersAndRenderTable() {
    const q = state.searchQuery.trim().toLowerCase();
    const chF = state.channelFilter;
    const siteF = state.siteFilter;
    const scafF = state.scaffoldFilter;
    const animF = state.animalFilter;
    const isCatalogMode = state.tierFilter === "catalog";

    let rows = [];
    if (isCatalogMode) {
      rows = (state.atlas.catalog || []).filter((item) => {
        if (scafF !== "ALL" && item.scaffold_group !== scafF) return false;
        if (animF !== "ALL" && item.animal_group !== animF) return false;
        if (siteF !== "ALL") {
          if (!item.sites_observed || !item.sites_observed.includes(siteF)) return false;
        }
        if (chF !== "ALL") {
          const allCh = (item.converged_channels || []).concat(item.modeled_channels || []);
          if (chF.startsWith("FAM:")) {
            const fam = chF.slice(4);
            if (!allCh.some((c) => c.startsWith(fam)) && !String(item.confirmed_subtypes || "").toLowerCase().includes(fam.toLowerCase())) {
              return false;
            }
          } else if (!allCh.includes(chF) && !String(item.confirmed_subtypes || "").includes(chF.replace("Cav", "CaV"))) {
            return false;
          }
        }
        if (q) {
          const hay = [
            item.toxin_id,
            item.toxin_name,
            item.aliases,
            item.organism,
            item.uniprot,
            item.family_fold,
            item.scaffold_group,
            item.status_tier,
            item.confirmed_subtypes,
          ]
            .join(" ")
            .toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });
    } else {
      rows = (state.atlas.poses || []).filter((p) => {
        if (state.tierFilter === "strong" && !p.is_strong) return false;
        if (state.tierFilter === "stage2" && !p.is_stage2) return false;
        if (scafF !== "ALL" && p.scaffold_group !== scafF) return false;
        if (animF !== "ALL" && p.animal_group !== animF) return false;
        if (siteF !== "ALL" && p.site_label !== siteF) return false;
        if (chF !== "ALL") {
          if (chF.startsWith("FAM:")) {
            if (p.channel_family !== chF.slice(4)) return false;
          } else if (p.channel !== chF) {
            return false;
          }
        }
        if (q) {
          const tMeta = state.atlas.toxins[p.toxin_id] || {};
          const hay = [
            p.toxin_id,
            p.toxin_name,
            tMeta.aliases,
            p.organism,
            tMeta.uniprot,
            p.channel,
            p.site_label,
            p.detailed_site,
            p.scaffold_group,
            p.family_fold,
            p.tier_badge,
          ]
            .join(" ")
            .toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });
    }

    // Apply sorting
    rows.sort((a, b) => {
      if (state.sortKey === "isc") {
        const va = (isCatalogMode ? a.best_med10_I_sc : a.med10_I_sc) ?? 999;
        const vb = (isCatalogMode ? b.best_med10_I_sc : b.med10_I_sc) ?? 999;
        return state.sortAsc ? va - vb : vb - va;
      }
      if (state.sortKey === "channel" && !isCatalogMode) {
        return state.sortAsc ? a.channel.localeCompare(b.channel) : b.channel.localeCompare(a.channel);
      }
      if (state.sortKey === "site" && !isCatalogMode) {
        return state.sortAsc ? a.site_label.localeCompare(b.site_label) : b.site_label.localeCompare(a.site_label);
      }
      const cmp = a.toxin_id.localeCompare(b.toxin_id);
      if (cmp !== 0) return state.sortAsc ? cmp : -cmp;
      if (!isCatalogMode) return a.channel.localeCompare(b.channel);
      return 0;
    });

    state.filteredRows = rows;
    renderTableDOM(isCatalogMode);
  }

  function renderTableDOM(isCatalogMode) {
    const thead = document.getElementById("atlas-thead");
    const tbody = document.getElementById("atlas-tbody");
    const countLabel = document.getElementById("table-count-label");

    if (isCatalogMode) {
      const uTox = state.filteredRows.length;
      countLabel.textContent = "Showing " + uTox + " of 205 curated active toxins";
      thead.innerHTML =
        "<tr>" +
        '<th data-sort="default">Toxin</th>' +
        "<th>Scaffold / Organism</th>" +
        "<th>Atlas Status</th>" +
        "<th>Converged Channels</th>" +
        '<th data-sort="isc">Best I_sc</th>' +
        "<th>Evid.</th>" +
        "</tr>";

      tbody.innerHTML = state.filteredRows
        .map((item) => {
          const isSel =
            state.activeCatalogToxinId === item.toxin_id ||
            (state.activePoseId && state.allPosesById.get(state.activePoseId)?.toxin_id === item.toxin_id);
          const swatchColor = item.n_stage1_poses > 0 ? item.hex_code : "#969696";
          const chList =
            item.converged_channels && item.converged_channels.length
              ? item.converged_channels.join(", ")
              : item.species_group;
          return (
            '<tr data-catalog-tid="' +
            escapeHtml(item.toxin_id) +
            '" class="' +
            (isSel ? "selected" : "") +
            '">' +
            '<td><div class="toxin-cell"><span class="swatch-dot" style="background:' +
            escapeHtml(swatchColor) +
            '"></span><div><span class="tid-mono">' +
            escapeHtml(item.toxin_id) +
            "</span> · <strong>" +
            escapeHtml(item.toxin_name) +
            "</strong></div></div></td>" +
            "<td><div>" +
            escapeHtml(item.scaffold_group) +
            '</div><div style="font-size:10.8px;color:var(--ink-muted);font-style:italic;">' +
            escapeHtml(item.organism || "--") +
            "</div></td>" +
            '<td><span class="badge ' +
            tierBadgeClass(item.status_tier) +
            '">' +
            escapeHtml(item.status_tier) +
            "</span></td>" +
            "<td>" +
            escapeHtml(chList) +
            "</td>" +
            '<td style="font-family:var(--font-mono);">' +
            (item.best_med10_I_sc != null ? formatNum(item.best_med10_I_sc, 1) : "--") +
            "</td>" +
            '<td><span class="badge badge-site">Tier ' +
            escapeHtml(item.evidence_tier) +
            "</span></td>" +
            "</tr>"
          );
        })
        .join("");
    } else {
      const uniqueT = new Set(state.filteredRows.map((r) => r.toxin_id)).size;
      const uniqueC = new Set(state.filteredRows.map((r) => r.complex_id)).size;
      countLabel.textContent =
        "Showing " + state.filteredRows.length + " poses (" + uniqueC + " complexes · " + uniqueT + " unique toxins)";

      thead.innerHTML =
        "<tr>" +
        '<th data-sort="default">Toxin</th>' +
        '<th data-sort="channel">Channel</th>' +
        '<th data-sort="site">Binding Site</th>' +
        "<th>Scaffold</th>" +
        '<th data-sort="isc">med10 I_sc</th>' +
        "<th>rmsBB_if</th>" +
        "<th>Tier</th>" +
        "</tr>";

      tbody.innerHTML = state.filteredRows
        .map((p) => {
          const isSel = state.activePoseId === p.pose_id;
          const chColor = ISOFORM_DISPLAY_HEX[p.channel] || "#4a3a63";
          const cTag = p.cluster_rank > 1 ? " (c" + p.cluster_rank + ")" : "";
          return (
            '<tr data-pose-id="' +
            escapeHtml(p.pose_id) +
            '" class="' +
            (isSel ? "selected" : "") +
            '">' +
            '<td><div class="toxin-cell"><span class="swatch-dot" style="background:' +
            escapeHtml(p.hex_code) +
            '"></span><div><span class="tid-mono">' +
            escapeHtml(p.toxin_id) +
            "</span> · <strong>" +
            escapeHtml(p.toxin_name) +
            escapeHtml(cTag) +
            "</strong></div></div></td>" +
            '<td><span class="badge-channel" style="background:' +
            escapeHtml(chColor) +
            '">' +
            formatCaVHtml(escapeHtml(p.channel.replace("Cav", "CaV"))) +
            "</span></td>" +
            '<td><span class="badge badge-site">' +
            escapeHtml(p.site_label) +
            "</span></td>" +
            "<td>" +
            escapeHtml(p.scaffold_group) +
            "</td>" +
            '<td style="font-family:var(--font-mono);font-weight:600;">' +
            (p.med10_I_sc != null ? formatNum(p.med10_I_sc, 1) : "--") +
            "</td>" +
            '<td style="font-family:var(--font-mono);">' +
            (p.med10_rmsBB_if != null ? formatNum(p.med10_rmsBB_if, 2) + " Å" : "--") +
            "</td>" +
            '<td><span class="badge ' +
            tierBadgeClass(p.tier_badge) +
            '">' +
            escapeHtml(p.tier_badge.replace("Stage 2 ", "S2 ").replace("Stage 1 ", "S1 ")) +
            "</span></td>" +
            "</tr>"
          );
        })
        .join("");
    }

    // Bind sort headers
    thead.querySelectorAll("th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const key = th.getAttribute("data-sort");
        if (state.sortKey === key) {
          state.sortAsc = !state.sortAsc;
        } else {
          state.sortKey = key;
          state.sortAsc = true;
        }
        applyFiltersAndRenderTable();
      });
    });

    // Bind row clicks
    tbody.querySelectorAll("tr[data-pose-id]").forEach((tr) => {
      tr.addEventListener("click", () => {
        clearSpotlightBanner();
        selectPose(tr.getAttribute("data-pose-id"));
      });
    });

    tbody.querySelectorAll("tr[data-catalog-tid]").forEach((tr) => {
      tr.addEventListener("click", () => {
        clearSpotlightBanner();
        selectCatalogToxin(tr.getAttribute("data-catalog-tid"));
      });
    });
  }

  function clearSpotlightBanner() {
    state.activeSpotlightId = null;
    state.highlightToxinRange = null;
    document.getElementById("story-banner").classList.remove("visible");
    document.querySelectorAll(".spotlight-pill").forEach((el) => el.classList.remove("active"));
  }

  // -------------------------------------------------------------------------
  // Pose & Catalog Selection
  // -------------------------------------------------------------------------

  async function selectPose(poseId) {
    state.focusedContactIdx = null;
    state.activeCatalogToxinId = null;
    await loadPoseScene(poseId, new Set(), "side");
  }

  async function selectCatalogToxin(toxinId) {
    state.activeCatalogToxinId = toxinId;
    const catItem = (state.atlas.catalog || []).find((c) => c.toxin_id === toxinId);
    if (catItem && catItem.best_pose_id) {
      await loadPoseScene(catItem.best_pose_id, new Set(), "side");
    } else {
      // Unconverged or queued catalog toxin: show curated detail inspector and clear/keep notice
      renderUnconvergedInspector(catItem);
      highlightSelectedTableRow();
    }
  }

  function highlightSelectedTableRow() {
    document.querySelectorAll("#atlas-tbody tr").forEach((tr) => {
      const pid = tr.getAttribute("data-pose-id");
      const tid = tr.getAttribute("data-catalog-tid");
      if (pid) {
        tr.classList.toggle("selected", pid === state.activePoseId);
      } else if (tid) {
        const activeTid =
          state.activeCatalogToxinId || (state.activePoseId && state.allPosesById.get(state.activePoseId)?.toxin_id);
        tr.classList.toggle("selected", tid === activeTid);
      }
    });
  }

  // -------------------------------------------------------------------------
  // 3D Scene Loading & Rendering (3Dmol.js)
  // -------------------------------------------------------------------------

  async function loadPoseScene(primaryPoseId, overlayPoseIdsSet, cameraView) {
    const pose = state.allPosesById.get(primaryPoseId);
    if (!pose) return;
    history.replaceState(null, "", "#pose=" + encodeURIComponent(primaryPoseId));

    const myToken = ++state.renderToken;
    const loadingEl = document.getElementById("viewer-loading");
    loadingEl.classList.add("visible");

    try {
      const [primaryPdb, contactData] = await Promise.all([
        fetchPdbText(pose.pdb_file),
        fetchContactData(pose.contact_file),
      ]);

      const overlayList = Array.from(overlayPoseIdsSet || []).filter(
        (id) => id !== primaryPoseId && state.allPosesById.has(id)
      );
      const overlayPdbs = await Promise.all(
        overlayList.map(async (oid) => ({
          id: oid,
          pose: state.allPosesById.get(oid),
          pdbText: await fetchPdbText(state.allPosesById.get(oid).pdb_file),
        }))
      );

      if (myToken !== state.renderToken) return;

      state.activePoseId = primaryPoseId;
      state.activeContactData = contactData;
      state.overlayIds = new Set(overlayList);
      state.surfaceObj = null;

      // Rebuild 3Dmol models cleanly
      state.viewer.clear();
      state.overlayModels.clear();

      state.primaryModel = state.viewer.addModel(primaryPdb, "pdb", { keepH: false });
      for (const ov of overlayPdbs) {
        const m = state.viewer.addModel(ov.pdbText, "pdb", { keepH: false });
        state.overlayModels.set(ov.id, m);
      }

      apply3DStyling();
      orientCamera(cameraView || "side");

      updateViewportHeader(pose, contactData);
      renderOverlayStrip(pose);
      renderPoseInspector(pose, contactData);
      renderRelationalPanel(pose);
      highlightSelectedTableRow();
    } catch (err) {
      console.error("Error loading 3D pose scene:", err);
    } finally {
      if (myToken === state.renderToken) {
        loadingEl.classList.remove("visible");
      }
    }
  }

  function apply3DStyling() {
    if (!state.viewer || !state.primaryModel) return;
    const pose = state.allPosesById.get(state.activePoseId);
    const cData = state.activeContactData;
    const viewer = state.viewer;
    const pModel = state.primaryModel;

    viewer.removeAllShapes();
    viewer.removeAllLabels();
    viewer.removeAllSurfaces();
    state.surfaceObj = null;

    // 1. Style Primary Model Receptor (Chain B = alpha1, Chain D = alpha2delta, Chain G = NAG)
    pModel.setStyle({}, {}); // clear

    const scaffoldColor =
      (state.atlas &&
        state.atlas.channel_palette &&
        state.atlas.channel_palette[pose.channel] &&
        state.atlas.channel_palette[pose.channel].hex_scaffold) ||
      "#CED4DD";

    if (state.channelColorMode === "neutral" || !cData || !cData.channel_domain_ranges) {
      pModel.setStyle({ chain: "B" }, { cartoon: { color: scaffoldColor, opacity: 0.92, thickness: 0.34 } });
    } else if (state.channelColorMode === "domains") {
      pModel.setStyle({ chain: "B" }, { cartoon: { color: scaffoldColor, opacity: 0.82, thickness: 0.30 } });
      for (const seg of cData.channel_domain_ranges) {
        const col = DOMAIN_COLORS[seg.kind] || scaffoldColor;
        const resRange = [];
        for (let r = seg.start; r <= seg.end; r++) resRange.push(r);
        pModel.setStyle({ chain: "B", resi: resRange }, { cartoon: { color: col, opacity: 0.96, thickness: 0.38 } });
      }
    } else if (state.channelColorMode === "repeats") {
      pModel.setStyle({ chain: "B" }, { cartoon: { color: scaffoldColor, opacity: 0.82, thickness: 0.30 } });
      for (const seg of cData.channel_domain_ranges) {
        const col = REPEAT_COLORS[seg.repeat] || scaffoldColor;
        const resRange = [];
        for (let r = seg.start; r <= seg.end; r++) resRange.push(r);
        pModel.setStyle({ chain: "B", resi: resRange }, { cartoon: { color: col, opacity: 0.96, thickness: 0.38 } });
      }
    }

    if (state.showA2D) {
      pModel.setStyle({ chain: "D" }, { cartoon: { color: ALPHA2DELTA_HEX, opacity: 0.52, thickness: 0.25 } });
    } else {
      pModel.setStyle({ chain: "D" }, {});
    }

    // Glycosylation sites (Chain G NAG/glycans) in crisp heteroatom sticks (no spheres)
    pModel.setStyle(
      { chain: "G" },
      { stick: { colorfunc: heteroatomColorFunc("#D97706"), radius: 0.17 } }
    );

    // Optional translucent surface on Chain B (kept subtle so alpha1 cartoon backbone stays sharp)
    if (state.showSurface) {
      state.surfaceObj = viewer.addSurface(
        $3Dmol.SurfaceType.MS,
        { opacity: 0.06, color: "#94A3B8" },
        { model: pModel, chain: "B" },
        { model: pModel, chain: "B" }
      );
    }

    // 2. Style Primary Toxin (Chain A) + Disulfide Gold Sticks + Crisp Toxin Tag
    const hasOverlays = state.overlayModels.size > 0;
    const onlyExpOverlay =
      hasOverlays &&
      state.overlayModels.size === 1 &&
      Array.from(state.overlayModels.keys()).every((k) => state.allPosesById.get(k)?.is_exp);

    const primaryToxinColor = !hasOverlays || onlyExpOverlay ? pose.hex_code : overlayColorForPose(pose);

    pModel.setStyle(
      { chain: "A" },
      { cartoon: { color: primaryToxinColor, opacity: 1.0, thickness: 0.48 } }
    );
    pModel.setStyle(
      { chain: "A", resn: ["CYS", "CYX", "DCY"], atom: ["CA", "CB", "SG"] },
      { stick: { color: DISULFIDE_GOLD, radius: 0.21 } },
      true
    );

    // Clean tag for the primary toxin at its highest-z CA atom
    const toxCaAtoms = pModel.selectedAtoms({ chain: "A", atom: "CA" });
    if (toxCaAtoms && toxCaAtoms.length) {
      let topAtom = toxCaAtoms[0];
      for (const a of toxCaAtoms) {
        if (a.z > topAtom.z) topAtom = a;
      }
      const shortToxName = (pose.toxin_name || "").split("(")[0].split("/")[0].trim();
      const toxTagText = pose.toxin_id + (shortToxName ? " · " + shortToxName : "");
      viewer.addLabel(toxTagText, {
        position: { x: topAtom.x, y: topAtom.y, z: topAtom.z + 2.2 },
        backgroundColor: primaryToxinColor,
        backgroundOpacity: 0.92,
        fontColor: "#ffffff",
        fontSize: 11,
        borderRadius: 4,
        padding: 3,
      });
    }

    // Highlight T059 (or spotlight-specified) membrane-inserting hairpin residues when membrane plane is active
    if (state.showMembrane && cData && cData.toxin_residues) {
      const memResidues = cData.toxin_residues.filter((r) => r.min_z < 12.0);
      if (memResidues.length > 0 && (pose.toxin_id === "T059" || state.highlightToxinRange)) {
        const memResNums = memResidues.map((r) => r.resnum);
        if (pose.toxin_id === "T059") {
          memResNums.push(34); // K34 snorkeling residue at z ~ +15 A
        }
        pModel.setStyle(
          { chain: "A", resi: memResNums },
          { stick: { colorfunc: heteroatomColorFunc(primaryToxinColor), radius: 0.17 } },
          true
        );
        // Label key T059 membrane anchors cleanly (skip I32 to avoid overlapping L30)
        if (pose.toxin_id === "T059") {
          for (const tagRes of [30, 33, 34]) {
            const rInfo = cData.toxin_residues.find((x) => x.resnum === tagRes);
            if (rInfo) {
              const atoms = pModel.selectedAtoms({ chain: "A", resi: tagRes, atom: "CA" });
              if (atoms && atoms.length) {
                viewer.addLabel(rInfo.aa + tagRes + " (z=" + rInfo.min_z.toFixed(1) + "Å)", {
                  position: atoms[0],
                  backgroundColor: "#ffffff",
                  backgroundOpacity: 0.88,
                  fontColor: tagRes === 34 ? "#18181b" : "#0f766e",
                  fontSize: 10,
                  borderRadius: 3,
                  padding: 2,
                });
              }
            }
          }
        }
      }
    }

    // 3. Style Overlaid Isoforms / Benchmark Models (Toxin Chain A only; hide duplicate B/D/G)
    for (const [oid, oModel] of state.overlayModels.entries()) {
      const oPose = state.allPosesById.get(oid);
      const oColor = overlayColorForPose(oPose);
      oModel.setStyle({}, {}); // hide B, D, G
      oModel.setStyle(
        { chain: "A" },
        {
          cartoon: {
            color: oColor,
            opacity: oPose.is_exp ? 0.88 : 0.95,
            thickness: oPose.is_exp ? 0.36 : 0.42,
          },
        }
      );
      oModel.setStyle(
        { chain: "A", resn: ["CYS", "CYX", "DCY"], atom: ["CA", "CB", "SG"] },
        { stick: { color: DISULFIDE_GOLD, radius: 0.18 } },
        true
      );
    }

    // 4. Optional Interface Contacts (< 4.5 A) Ball-and-Stick & Dashed Lines
    if (state.showContacts && cData && cData.contacts && cData.contacts.length > 0) {
      const toxResSet = Array.from(new Set(cData.contacts.map((c) => c.tox_resnum)));
      const bResSet = Array.from(new Set(cData.contacts.filter((c) => c.ch_chain === "B").map((c) => c.ch_resnum)));
      const dResSet = Array.from(new Set(cData.contacts.filter((c) => c.ch_chain === "D").map((c) => c.ch_resnum)));

      const chCarbon = ISOFORM_DISPLAY_HEX[pose.channel] || "#475569";
      pModel.setStyle(
        { chain: "A", resi: toxResSet },
        { stick: { colorfunc: heteroatomColorFunc(primaryToxinColor), radius: 0.17 } },
        true
      );
      if (bResSet.length) {
        pModel.setStyle(
          { chain: "B", resi: bResSet },
          { stick: { colorfunc: heteroatomColorFunc(chCarbon), radius: 0.16 } },
          true
        );
      }
      if (dResSet.length && state.showA2D) {
        pModel.setStyle(
          { chain: "D", resi: dResSet },
          { stick: { colorfunc: heteroatomColorFunc("#8B5CF6"), radius: 0.16 } },
          true
        );
      }

      // Draw dashed contact cylinders for tightest <= 3.8 A interactions
      for (const c of cData.contacts.slice(0, 14)) {
        if (c.dist_A <= 3.85) {
          viewer.addCylinder({
            start: { x: c.tox_xyz[0], y: c.tox_xyz[1], z: c.tox_xyz[2] },
            end: { x: c.ch_xyz[0], y: c.ch_xyz[1], z: c.ch_xyz[2] },
            radius: 0.08,
            dashed: true,
            dashLength: 0.25,
            gapLength: 0.2,
            color: c.kind === "Salt bridge" ? "#D94862" : "#5B3E82",
            fromCap: 1,
            toCap: 1,
          });
        }
      }
    }

    // 5. Focused Single Contact Pair Highlight (crisp heteroatom sticks, no clunky spheres)
    if (state.focusedContactIdx !== null && cData && cData.contacts[state.focusedContactIdx]) {
      const fc = cData.contacts[state.focusedContactIdx];
      const chPairCarbon = fc.ch_chain === "D" ? "#8B5CF6" : ISOFORM_DISPLAY_HEX[pose.channel] || "#26407A";
      pModel.setStyle(
        { chain: "A", resi: fc.tox_resnum },
        { stick: { colorfunc: heteroatomColorFunc(primaryToxinColor), radius: 0.22 } },
        true
      );
      pModel.setStyle(
        { chain: fc.ch_chain, resi: fc.ch_resnum },
        { stick: { colorfunc: heteroatomColorFunc(chPairCarbon), radius: 0.22 } },
        true
      );
      viewer.addCylinder({
        start: { x: fc.tox_xyz[0], y: fc.tox_xyz[1], z: fc.tox_xyz[2] },
        end: { x: fc.ch_xyz[0], y: fc.ch_xyz[1], z: fc.ch_xyz[2] },
        radius: 0.14,
        dashed: true,
        dashLength: 0.3,
        gapLength: 0.18,
        color: "#D97706",
        fromCap: 2,
        toCap: 2,
      });
      viewer.addLabel(fc.tox_resname + fc.tox_resnum + ":" + fc.tox_atom, {
        position: { x: fc.tox_xyz[0], y: fc.tox_xyz[1], z: fc.tox_xyz[2] },
        backgroundColor: "#C83E73",
        backgroundOpacity: 0.92,
        fontColor: "#ffffff",
        fontSize: 11.5,
        borderRadius: 4,
        padding: 4,
      });
      viewer.addLabel(
        fc.ch_chain + ":" + fc.ch_resname + fc.ch_resnum + " (" + fc.dist_A.toFixed(2) + " Å)",
        {
          position: { x: fc.ch_xyz[0], y: fc.ch_xyz[1], z: fc.ch_xyz[2] },
          backgroundColor: "#1F1235",
          backgroundOpacity: 0.92,
          fontColor: "#ffffff",
          fontSize: 11.5,
          borderRadius: 4,
          padding: 4,
        }
      );
    }

    // 6. Toggleable OPM Membrane Bilayer Planes (z = +15 A & z = -15 A)
    if (state.showMembrane) {
      drawMembranePlanes(viewer);
    }

    // 7. Hover & Click Atom Labels
    viewer.setHoverable(
      {},
      true,
      function (atom, v) {
        if (!atom.label) {
          const chRole =
            atom.chain === "A" ? "Toxin" : atom.chain === "B" ? "α1" : atom.chain === "D" ? "α2δ" : atom.chain;
          atom.label = v.addLabel(
            chRole + " " + atom.resn + atom.resi + " · " + atom.atom + " (z=" + atom.z.toFixed(1) + "Å)",
            {
              position: atom,
              backgroundColor: "#1f1235",
              backgroundOpacity: 0.88,
              fontColor: "#ffffff",
              fontSize: 11,
              borderRadius: 4,
              padding: 3,
            }
          );
        }
      },
      function (atom, v) {
        if (atom.label) {
          v.removeLabel(atom.label);
          delete atom.label;
        }
      }
    );

    updateViewerHUD(pose, primaryToxinColor);
    viewer.render();
  }

  function drawMembranePlanes(viewer) {
    const outerR = 56.0;
    const innerR = 24.0;
    const nSegs = 40;

    // Translucent baby-yellow planar discs at z = +15.0 A (extracellular) and z = -15.0 A (intracellular)
    viewer.addCylinder({
      start: { x: 0, y: 0, z: 14.92 },
      end: { x: 0, y: 0, z: 15.08 },
      radius: outerR,
      fromCap: 1,
      toCap: 1,
      color: "#FDE047",
      alpha: 0.30,
    });
    viewer.addCylinder({
      start: { x: 0, y: 0, z: -15.08 },
      end: { x: 0, y: 0, z: -14.92 },
      radius: outerR,
      fromCap: 1,
      toCap: 1,
      color: "#FEF08A",
      alpha: 0.24,
    });

    // Subtle perimeter rings at z = +15 A and z = -15 A
    for (let i = 0; i < nSegs; i++) {
      if (i % 2 === 1) continue; // clean dashed ring aesthetic
      const a0 = (2 * Math.PI * i) / nSegs;
      const a1 = (2 * Math.PI * (i + 0.72)) / nSegs;
      const x0 = outerR * Math.cos(a0);
      const y0 = outerR * Math.sin(a0);
      const x1 = outerR * Math.cos(a1);
      const y1 = outerR * Math.sin(a1);

      viewer.addCylinder({
        start: { x: x0, y: y0, z: 15.0 },
        end: { x: x1, y: y1, z: 15.0 },
        radius: 0.24,
        color: "#CA8A04",
        alpha: 0.48,
        fromCap: 1,
        toCap: 1,
      });
      viewer.addCylinder({
        start: { x: x0, y: y0, z: -15.0 },
        end: { x: x1, y: y1, z: -15.0 },
        radius: 0.20,
        color: "#D97706",
        alpha: 0.36,
        fromCap: 1,
        toCap: 1,
      });

      // Subtle inner pore-vestibule ring at z = +15 A
      viewer.addCylinder({
        start: { x: innerR * Math.cos(a0), y: innerR * Math.sin(a0), z: 15.0 },
        end: { x: innerR * Math.cos(a1), y: innerR * Math.sin(a1), z: 15.0 },
        radius: 0.14,
        color: "#CA8A04",
        alpha: 0.28,
        fromCap: 1,
        toCap: 1,
      });
    }

    // Place membrane labels inside right-hand rim in current side view so they never clip
    const pose = state.allPosesById.get(state.activePoseId);
    const com = (pose && pose.com_xyz) || [20, -15, 25];
    const phi = Math.atan2(com[1], com[0]);
    const rx = Math.cos(phi + Math.PI / 2) * (outerR * 0.76);
    const ry = Math.sin(phi + Math.PI / 2) * (outerR * 0.76);

    viewer.addLabel("Extracellular (z = +15 Å)", {
      position: { x: rx, y: ry, z: 15.6 },
      backgroundColor: "#FEF9C3",
      backgroundOpacity: 0.88,
      fontColor: "#854D0E",
      fontSize: 10,
      borderRadius: 3,
      padding: 2,
    });
    viewer.addLabel("Intracellular (z = -15 Å)", {
      position: { x: rx, y: ry, z: -15.6 },
      backgroundColor: "#FEF9C3",
      backgroundOpacity: 0.82,
      fontColor: "#92400E",
      fontSize: 10,
      borderRadius: 3,
      padding: 2,
    });
  }

  function orientCamera(mode) {
    if (!state.viewer || !state.primaryModel) return;
    state.lastCameraView = mode || "side";
    const viewer = state.viewer;
    const pose = state.allPosesById.get(state.activePoseId);
    const com = (pose && pose.com_xyz) || [20, -15, 25];

    if (mode === "toxin") {
      viewer.zoomTo({ model: state.primaryModel, chain: "A" }, 350);
      return;
    }

    // Reset to deterministic Top View identity quaternion first
    if (mode === "side_membrane_t059" || mode === "vsd_ii_closeup" || mode === "vsd_ii_side" || mode === "shoulder_iii_iv") {
      viewer.zoomTo({ model: state.primaryModel, chain: "A" }, 0);
      viewer.zoom(0.45);
    } else if (mode === "top_pore") {
      viewer.zoomTo({ model: state.primaryModel, chain: "B" }, 0);
      viewer.zoom(1.25);
    } else {
      viewer.zoomTo({ model: state.primaryModel, chain: "B" }, 0);
      viewer.zoom(0.95);
    }

    const cur = viewer.getView();
    if (mode === "top" || mode === "top_overview" || mode === "top_pore") {
      // Identity quaternion (0,0,0,1) looks straight down -z from +z (OPM Top View)
      viewer.setView([cur[0], cur[1], cur[2], cur[3], 0, 0, 0, 1]);
      viewer.render();
      return;
    }

    // Side view (+z extracellular STRAIGHT UP, -z intracellular STRAIGHT DOWN):
    // Exact quaternion q = q_x(-90 deg) * q_z(alpha), where alpha brings toxin COM to -Y_world (facing viewer)
    const alpha = -Math.PI / 2 - Math.atan2(com[1], com[0]);
    const halfA = alpha / 2;
    const ca = Math.cos(halfA);
    const sa = Math.sin(halfA);
    const s = Math.SQRT1_2;
    const qx = -s * ca;
    const qy = s * sa;
    const qz = s * sa;
    const qw = s * ca;
    viewer.setView([cur[0], cur[1], cur[2], cur[3], qx, qy, qz, qw]);
    viewer.render();
  }

  // -------------------------------------------------------------------------
  // Viewport Header, Legend HUD & Multi-Channel Overlay Strip
  // -------------------------------------------------------------------------

  function updateViewportHeader(pose, contactData) {
    document.getElementById("vp-swatch").style.background = pose.hex_code || "#721f81";
    const chDisp = (pose.isoform_label ? pose.channel + " " + pose.isoform_label : pose.channel).replace("Cav", "CaV");
    const cTag = pose.cluster_rank && pose.cluster_rank > 1 ? " · Cluster " + pose.cluster_rank : "";
    document.getElementById("vp-title").innerHTML = formatCaVHtml(
      escapeHtml(pose.toxin_id + " " + pose.toxin_name + " + " + chDisp + cTag)
    );

    const alignNote = contactData
      ? "α1 core RMSD " + contactData.opm_align_rmsd_A + " Å (" + contactData.opm_align_inliers + " Cα) to Cav12_8fd7"
      : "Unified Cav12_8fd7 OPM Frame";
    document.getElementById("vp-subtitle").textContent =
      (pose.detailed_site || pose.site_label || "Extracellular") + " · " + pose.source_kind + " · " + alignNote;

    const chColor = ISOFORM_DISPLAY_HEX[pose.channel] || "#3f3f46";
    const badgesEl = document.getElementById("vp-badges");
    const bHtml = [
      '<span class="badge-channel" style="background:' + escapeHtml(chColor) + '">' + formatCaVHtml(escapeHtml(chDisp)) + "</span>",
      '<span class="badge ' + tierBadgeClass(pose.tier_badge) + '">' + escapeHtml(pose.tier_badge) + "</span>",
    ];
    if (pose.med10_I_sc != null) {
      bHtml.push('<span class="badge badge-site">I_sc ' + formatNum(pose.med10_I_sc, 1) + " REU</span>");
    }
    if (pose.has_a2d) {
      bHtml.push('<span class="badge badge-site">+ α2δ</span>');
    }
    badgesEl.innerHTML = bHtml.join("");

    const com = pose.com_xyz || [0, 0, 0];
    document.getElementById("viewer-coords").textContent =
      "Unified OPM COM: (" + com[0].toFixed(1) + ", " + com[1].toFixed(1) + ", " + com[2].toFixed(1) + ") Å";
  }

  function updateViewerHUD(pose, primaryToxinColor) {
    const leg = document.getElementById("viewer-legend");
    const items = [];

    // Primary toxin
    const pLabel = pose.isoform_label
      ? pose.toxin_id + " (" + pose.channel.replace("Cav", "CaV") + " " + pose.isoform_label + ")"
      : pose.toxin_id + " (" + pose.channel.replace("Cav", "CaV") + ")";
    items.push({ color: primaryToxinColor, label: pLabel });

    // Overlaid poses
    for (const oid of state.overlayModels.keys()) {
      const op = state.allPosesById.get(oid);
      if (op) {
        items.push({
          color: overlayColorForPose(op),
          label: overlayShortLabel(op).replace("Cav", "CaV"),
        });
      }
    }

    // Channel coloring legend items
    if (state.channelColorMode === "domains") {
      for (const [dName, dCol] of Object.entries(DOMAIN_COLORS)) {
        items.push({ color: dCol, label: "α1 " + dName });
      }
    } else if (state.channelColorMode === "repeats") {
      for (const [rName, rCol] of Object.entries(REPEAT_COLORS)) {
        items.push({ color: rCol, label: "Repeat " + rName });
      }
    } else {
      const scCol =
        (state.atlas &&
          state.atlas.channel_palette &&
          state.atlas.channel_palette[pose.channel] &&
          state.atlas.channel_palette[pose.channel].hex_scaffold) ||
        "#CED4DD";
      items.push({ color: scCol, label: "CaV α1" });
    }

    if (pose.has_a2d && state.showA2D) {
      items.push({ color: ALPHA2DELTA_HEX, label: "α2δ" });
    }
    if (state.primaryModel && state.primaryModel.selectedAtoms({ chain: "G" }).length > 0) {
      items.push({ color: "#3B82F6", label: "Glycans (NAG)" });
    }
    items.push({ color: DISULFIDE_GOLD, label: "Cys-Cys SS" });

    leg.innerHTML =
      '<div class="hud-title">3D Scene Legend</div><div class="hud-items">' +
      items
        .map(
          (it) =>
            '<span class="hud-item"><i class="hud-dot" style="background:' +
            escapeHtml(it.color) +
            '"></i>' +
            formatCaVHtml(escapeHtml(it.label)) +
            "</span>"
        )
        .join("") +
      "</div>";
  }

  function getCompanionPosesForToxin(pose) {
    const tid = pose.toxin_id;
    const companions = [];
    const seen = new Set();

    for (const p of state.posesByToxin.get(tid) || []) {
      if (!seen.has(p.pose_id)) {
        seen.add(p.pose_id);
        companions.push(p);
      }
    }
    for (const sp of state.spliceByToxin.get(tid) || []) {
      if (!seen.has(sp.pose_id)) {
        seen.add(sp.pose_id);
        companions.push(sp);
      }
    }
    for (const ex of state.expByToxin.get(tid) || []) {
      if (!seen.has(ex.pose_id)) {
        seen.add(ex.pose_id);
        companions.push(ex);
      }
    }
    return companions;
  }

  function renderOverlayStrip(pose) {
    const strip = document.getElementById("overlay-strip");
    const chipsEl = document.getElementById("overlay-chips");
    const btnAll = document.getElementById("btn-overlay-all-isoforms");
    const companions = getCompanionPosesForToxin(pose);

    if (companions.length <= 1) {
      chipsEl.innerHTML =
        '<span style="font-size:11.5px;color:var(--ink-muted);">Single converged channel pose in current freeze</span>';
      btnAll.style.display = "none";
      strip.style.display = "flex";
      return;
    }

    btnAll.style.display = "inline-flex";
    const otherIds = companions.filter((c) => c.pose_id !== pose.pose_id && !c.is_splice).map((c) => c.pose_id);
    const allActive = otherIds.length > 0 && otherIds.every((id) => state.overlayIds.has(id));

    let html = "";
    for (const comp of companions) {
      const isPrimary = comp.pose_id === pose.pose_id;
      const isActive = isPrimary || state.overlayIds.has(comp.pose_id);
      const swColor = overlayColorForPose(comp);
      html +=
        '<button type="button" class="overlay-chip ' +
        (isPrimary ? "primary-locked" : isActive ? "active" : "") +
        '" style="--chip-color:' +
        escapeHtml(swColor) +
        ';" data-overlay-id="' +
        escapeHtml(comp.pose_id) +
        '" ' +
        (isPrimary ? "disabled" : "") +
        ">" +
        '<span class="hud-dot" style="background:' +
        escapeHtml(swColor) +
        '"></span>' +
        formatCaVHtml(escapeHtml(overlayShortLabel(comp).replace("Cav", "CaV"))) +
        (isPrimary ? " (Ref)" : "") +
        "</button>";
    }

    if (otherIds.length > 1) {
      html +=
        '<button type="button" class="btn-tool" id="chip-toggle-all-overlays" style="margin-left:4px;">' +
        (allActive ? "Clear Overlays" : "Overlay All (" + otherIds.length + ")") +
        "</button>";
    }

    chipsEl.innerHTML = html;

    chipsEl.querySelectorAll(".overlay-chip[data-overlay-id]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const oid = btn.getAttribute("data-overlay-id");
        if (oid === state.activePoseId) return;
        const nextSet = new Set(state.overlayIds);
        if (nextSet.has(oid)) nextSet.delete(oid);
        else nextSet.add(oid);
        await toggleOverlaysInPlace(nextSet);
      });
    });

    const toggleAllBtn = document.getElementById("chip-toggle-all-overlays");
    if (toggleAllBtn) {
      toggleAllBtn.addEventListener("click", async () => {
        const nextSet = allActive ? new Set() : new Set(otherIds);
        await toggleOverlaysInPlace(nextSet);
      });
    }
  }

  async function toggleOverlaysInPlace(nextOverlaySet) {
    const pose = state.allPosesById.get(state.activePoseId);
    if (!pose) return;
    const savedView = state.viewer.getView();

    // Remove deselected models
    for (const [oid, m] of Array.from(state.overlayModels.entries())) {
      if (!nextOverlaySet.has(oid)) {
        state.viewer.removeModel(m);
        state.overlayModels.delete(oid);
      }
    }
    // Add newly selected models
    for (const oid of nextOverlaySet) {
      if (!state.overlayModels.has(oid) && state.allPosesById.has(oid)) {
        const oPose = state.allPosesById.get(oid);
        const pdbText = await fetchPdbText(oPose.pdb_file);
        const m = state.viewer.addModel(pdbText, "pdb", { keepH: false });
        state.overlayModels.set(oid, m);
      }
    }
    state.overlayIds = new Set(nextOverlaySet);
    apply3DStyling();
    state.viewer.setView(savedView);
    state.viewer.render();
    renderOverlayStrip(pose);
  }

  // -------------------------------------------------------------------------
  // Detail Inspector Panel (Right Column)
  // -------------------------------------------------------------------------

  function renderPoseInspector(pose, contactData) {
    const tMeta = state.atlas.toxins[pose.toxin_id] || {};
    document.getElementById("insp-swatch").style.background = pose.hex_code || "#721f81";
    const chLabel = (pose.isoform_label ? pose.channel + " " + pose.isoform_label : pose.channel).replace("Cav", "CaV");
    document.getElementById("insp-name").innerHTML = formatCaVHtml(
      escapeHtml(pose.toxin_id + " · " + pose.toxin_name + " on " + chLabel)
    );

    const metaParts = [];
    if (tMeta.organism) metaParts.push("<em>" + escapeHtml(tMeta.organism) + "</em>");
    if (tMeta.scaffold_group) metaParts.push(escapeHtml(tMeta.scaffold_group));
    if (tMeta.uniprot) {
      const upFirst = tMeta.uniprot.split(/[;, ]+/)[0];
      metaParts.push(
        'UniProt: <a href="https://www.uniprot.org/uniprotkb/' +
          encodeURIComponent(upFirst) +
          '" target="_blank" rel="noopener">' +
          escapeHtml(tMeta.uniprot) +
          "</a>"
      );
    }
    document.getElementById("insp-meta").innerHTML = metaParts.join(" · ");

    const evBadge = document.getElementById("insp-evidence-badge");
    evBadge.style.display = "inline-flex";
    evBadge.textContent = "Evidence Tier " + (tMeta.evidence_tier || "E");
    evBadge.title = tMeta.evidence_tier_full || "";

    document.getElementById("btn-download-pdb").disabled = false;

    // Quantitative Metrics Grid
    document.getElementById("m-isc").textContent = pose.med10_I_sc != null ? formatNum(pose.med10_I_sc, 2) : "Pending";
    document.getElementById("m-isc-note").textContent =
      pose.iqr10_I_sc != null ? "med10 REU (IQR " + formatNum(pose.iqr10_I_sc, 2) + ")" : "Stage-1 medoid";

    document.getElementById("m-rmsbb").textContent =
      pose.med10_rmsBB_if != null ? formatNum(pose.med10_rmsBB_if, 2) + " Å" : "--";
    document.getElementById("m-rmsbb-note").textContent =
      pose.asbs_frac_lt2A != null ? "ASBS <2Å: " + Math.round(pose.asbs_frac_lt2A * 100) + "%" : "med10 rmsBB_if";

    document.getElementById("m-bsa").textContent =
      pose.med10_I_bsa != null ? Math.round(pose.med10_I_bsa).toLocaleString() : "--";
    document.getElementById("m-bsa-note").textContent =
      pose.med10_I_hb != null ? "Å² · " + formatNum(pose.med10_I_hb, 1) + " H-bonds" : "med10 I_bsa (Å²)";

    document.getElementById("m-iptm").textContent = pose.boltz_iptm != null ? formatNum(pose.boltz_iptm, 3) : "--";
    document.getElementById("m-iptm-note").textContent =
      pose.toxin_plddt != null ? "Toxin pLDDT " + formatNum(pose.toxin_plddt, 1) : "Boltz-2 interface pTM";

    document.getElementById("m-cfrac").textContent =
      pose.cluster_frac != null ? Math.round(pose.cluster_frac * 100) + "%" : "--";
    document.getElementById("m-cfrac-note").textContent =
      pose.cluster_size != null ? "n=" + pose.cluster_size + " · seed " + pose.medoid_seed : "cluster fraction";

    const minZ = contactData ? contactData.min_tox_z_A : pose.min_tox_z_A;
    document.getElementById("m-minz").textContent =
      minZ != null ? (minZ >= 0 ? "+" : "") + formatNum(minZ, 1) + " Å" : "--";
    document.getElementById("m-minz-note").textContent =
      minZ != null && minZ < 14.5 ? "Inserts below +15 Å plane!" : "Extracellular (> +15 Å)";

    // Sequence & Disulfide / Paratope Tiles
    renderSequenceTiles(tMeta, contactData);

    // Curated Metadata KV
    const ssPairs =
      contactData && contactData.disulfides && contactData.disulfides.length
        ? contactData.disulfides.map((d) => "C" + d.res1 + "–C" + d.res2 + " (" + d.dist_A + " Å)").join(" · ")
        : tMeta.disulfides_curated || "None";

    const dsBadge = tMeta.disulfide_source_badge || "Model-inferred";
    const dsBadgeClass =
      dsBadge === "Experimental" ? "badge-good" : dsBadge === "By similarity" ? "badge-stage1" : "badge-gray";
    const dsStripEl = document.getElementById("insp-disulfide-strip");
    if (dsStripEl) {
      dsStripEl.innerHTML =
        '<div class="ds-strip-row">' +
        '<span class="ds-strip-label">Disulfide Bridges:</span>' +
        '<span class="ds-strip-pairs">' +
        escapeHtml(ssPairs) +
        "</span>" +
        '<span class="badge ' +
        dsBadgeClass +
        '" title="' +
        escapeHtml(tMeta.disulfide_status || dsBadge) +
        '">' +
        escapeHtml(dsBadge) +
        "</span>" +
        "</div>";
    }

    const kvRows = [
      ["Binding Site", escapeHtml(pose.detailed_site || pose.site_label || "--")],
      ["Animal / Source", escapeHtml(tMeta.animal_group || pose.animal_group || "--")],
      ["PTMs", escapeHtml(tMeta.ptms || "None")],
      ["Family / Fold", escapeHtml(tMeta.family_fold || tMeta.fold_superfamily || "--")],
      ["Active Subtypes", escapeHtml(tMeta.confirmed_subtypes || "--")],
      ["Evidence Tier", escapeHtml(tMeta.evidence_tier_full || "--")],
    ];
    if (tMeta.key_toxin_residues) {
      kvRows.push(["Key Toxin Res.", escapeHtml(tMeta.key_toxin_residues)]);
    }
    if (tMeta.lit_channel_residues) {
      kvRows.push(["Lit. Ch. Res.", escapeHtml(tMeta.lit_channel_residues)]);
    }
    document.getElementById("insp-curated-kv").innerHTML = kvRows
      .map((kv) => '<div class="meta-kv-k">' + kv[0] + '</div><div class="meta-kv-v">' + kv[1] + "</div>")
      .join("");

    // Curated Literature References
    renderInspectorReferences(tMeta);

    // Residue Contact Table
    renderContactsTable(contactData);
  }

  function renderInspectorReferences(tMeta) {
    const sec = document.getElementById("insp-refs-section");
    const listEl = document.getElementById("insp-refs-list");
    if (!sec || !listEl) return;
    const refs = (tMeta && tMeta.references) || [];
    if (!refs.length) {
      sec.style.display = "none";
      listEl.innerHTML = "";
      return;
    }
    sec.style.display = "block";
    listEl.innerHTML = refs
      .slice(0, 8)
      .map((r) => {
        const yr = r.year ? " (" + escapeHtml(r.year) + ")" : "";
        let firstAuth = r.authors ? r.authors.split(",")[0].trim() : "PubMed";
        if (firstAuth !== "PubMed" && !/et al\.?$/i.test(firstAuth)) {
          firstAuth += " et al.";
        }
        const auth = escapeHtml(firstAuth);
        const url = r.url || "https://pubmed.ncbi.nlm.nih.gov/" + encodeURIComponent(r.pmid) + "/";
        return (
          '<div class="ref-item">' +
          '<a href="' +
          escapeHtml(url) +
          '" target="_blank" rel="noopener" class="ref-link">' +
          auth +
          yr +
          " · PMID " +
          escapeHtml(r.pmid) +
          "</a>" +
          (r.title ? '<div class="ref-title">' + escapeHtml(r.title) + "</div>" : "") +
          (r.journal ? '<div class="ref-journal">' + escapeHtml(r.journal) + "</div>" : "") +
          "</div>"
        );
      })
      .join("");
  }

  function renderUnconvergedInspector(catItem) {
    if (!catItem) return;
    document.getElementById("insp-swatch").style.background = "#969696";
    document.getElementById("insp-name").textContent = catItem.toxin_id + " · " + catItem.toxin_name;
    document.getElementById("insp-meta").innerHTML =
      "<em>" + escapeHtml(catItem.organism || "Unknown organism") + "</em> · " + escapeHtml(catItem.scaffold_group);
    document.getElementById("insp-evidence-badge").textContent = "Evidence Tier " + (catItem.evidence_tier || "E");
    document.getElementById("btn-download-pdb").disabled = true;

    for (const id of ["m-isc", "m-rmsbb", "m-bsa", "m-iptm", "m-cfrac", "m-minz"]) {
      document.getElementById(id).textContent = "--";
    }
    document.getElementById("m-isc-note").textContent = catItem.status_tier;

    renderSequenceTiles(catItem, null);

    const kvRows = [
      ["Catalog Status", escapeHtml(catItem.status_tier)],
      ["Species Group", escapeHtml(catItem.species_group)],
      ["Modeled Runs", escapeHtml(String(catItem.n_modeled_complexes) + " complexes (" + (catItem.modeled_channels || []).join(", ") + ")")],
      ["Curated SS", escapeHtml(catItem.disulfides_curated || "--")],
      ["PTMs", escapeHtml(catItem.ptms || "None")],
      ["Active Subtypes", escapeHtml(catItem.confirmed_subtypes || "--")],
      ["Evidence Tier", escapeHtml(catItem.evidence_tier_full || "--")],
    ];
    document.getElementById("insp-curated-kv").innerHTML = kvRows
      .map((kv) => '<div class="meta-k">' + kv[0] + '</div><div class="meta-v">' + kv[1] + "</div>")
      .join("");

    document.getElementById("contacts-section-title").textContent = "Residue Contact Network (< 4.5 Å)";
    document.getElementById("insp-contacts-container").innerHTML =
      '<div class="empty-notice">No converged 3D complex structure in the Dec 7-8 pre-maintenance freeze (' +
      escapeHtml(catItem.status_tier) +
      ").</div>";
  }

  function renderSequenceTiles(tMeta, contactData) {
    const container = document.getElementById("insp-seq-tiles");
    const residues =
      contactData && contactData.toxin_residues && contactData.toxin_residues.length
        ? contactData.toxin_residues
        : Array.from(tMeta.sequence || "").map((aa, idx) => ({
            resnum: idx + 1,
            aa: aa,
            in_ss: aa === "C",
            is_contact: false,
            min_z: 25.0,
          }));

    if (!residues.length) {
      container.innerHTML = '<span style="color:var(--ink-muted);font-size:12px;">Sequence pending curation</span>';
      return;
    }

    container.innerHTML = residues
      .map((r) => {
        const cls = ["seq-tile"];
        if (r.in_ss || r.aa === "C") cls.push("is-cys");
        if (r.is_contact) cls.push("is-contact");
        if (r.min_z != null && r.min_z < 15.0) cls.push("in-membrane");
        const tipParts = [r.aa + r.resnum];
        if (r.in_ss) tipParts.push("Disulfide Cys");
        if (r.is_contact) tipParts.push("Paratope contact (" + r.min_dist_A + " Å)");
        if (r.min_z != null) tipParts.push("min z = " + r.min_z + " Å");
        return (
          '<div class="' +
          cls.join(" ") +
          '" data-seq-resnum="' +
          r.resnum +
          '" title="' +
          escapeHtml(tipParts.join(" · ")) +
          '">' +
          '<span class="aa">' +
          escapeHtml(r.aa) +
          "</span>" +
          '<span class="rnum">' +
          r.resnum +
          "</span>" +
          "</div>"
        );
      })
      .join("");

    if (contactData) {
      container.querySelectorAll(".seq-tile[data-seq-resnum]").forEach((tile) => {
        tile.addEventListener("click", () => {
          const rnum = Number(tile.getAttribute("data-seq-resnum"));
          zoomToToxinResidue(rnum);
        });
      });
    }
  }

  function zoomToToxinResidue(resnum) {
    if (!state.viewer || !state.primaryModel) return;
    state.focusedContactIdx = null;
    apply3DStyling();
    const atoms = state.primaryModel.selectedAtoms({ chain: "A", resi: resnum });
    if (atoms && atoms.length) {
      state.primaryModel.setStyle(
        { chain: "A", resi: resnum },
        { stick: { colorfunc: heteroatomColorFunc("#C83E73"), radius: 0.22 } },
        true
      );
      const ca = atoms.find((a) => a.atom === "CA") || atoms[0];
      state.viewer.addLabel("Toxin " + ca.resn + resnum + " (z=" + ca.z.toFixed(1) + " Å)", {
        position: ca,
        backgroundColor: "#1F1235",
        backgroundOpacity: 0.92,
        fontColor: "#ffffff",
        fontSize: 11.5,
        borderRadius: 4,
        padding: 4,
      });
      state.viewer.zoomTo({ model: state.primaryModel, chain: "A", resi: resnum }, 350);
      state.viewer.zoom(0.52);
      state.viewer.render();
    }
  }

  function renderContactsTable(contactData) {
    const titleEl = document.getElementById("contacts-section-title");
    const wrap = document.getElementById("insp-contacts-container");
    const clearBtn = document.getElementById("btn-clear-contact-zoom");
    clearBtn.style.display = state.focusedContactIdx !== null ? "inline-block" : "none";

    if (!contactData || !contactData.contacts || contactData.contacts.length === 0) {
      titleEl.textContent = "Residue Contact Network (< 4.5 Å)";
      wrap.innerHTML = '<div class="empty-notice">No heavy-atom residue pairs within 4.5 Å.</div>';
      return;
    }

    titleEl.textContent = "Residue Contact Network (< 4.5 Å · " + contactData.contacts.length + " pairs)";

    const rowsHtml = contactData.contacts
      .map((c, idx) => {
        const isFoc = state.focusedContactIdx === idx;
        const chPrefix = c.ch_chain === "D" ? "α2δ:" : "α1:";
        return (
          '<tr data-contact-idx="' +
          idx +
          '" class="' +
          (isFoc ? "active-contact" : "") +
          '" title="Click to zoom 3D camera onto this contacting residue pair">' +
          "<td>" +
          escapeHtml(c.tox_aa + c.tox_resnum) +
          ' <span style="color:var(--ink-muted);font-size:10px;">(' +
          escapeHtml(c.tox_atom) +
          ")</span></td>" +
          "<td>" +
          escapeHtml(chPrefix + c.ch_aa + c.ch_resnum) +
          ' <span style="color:var(--ink-muted);font-size:10px;">(' +
          escapeHtml(c.ch_atom) +
          ")</span></td>" +
          '<td class="sans-cell">' +
          escapeHtml(c.domain) +
          "</td>" +
          '<td style="font-weight:700;">' +
          formatNum(c.dist_A, 2) +
          " Å</td>" +
          '<td class="sans-cell">' +
          escapeHtml(c.kind) +
          "</td>" +
          "</tr>"
        );
      })
      .join("");

    wrap.innerHTML =
      '<div class="contacts-table-wrap"><table class="contacts-table">' +
      "<thead><tr><th>Toxin</th><th>Channel</th><th>Domain</th><th>Dist</th><th>Interaction</th></tr></thead>" +
      "<tbody>" +
      rowsHtml +
      "</tbody></table></div>";

    wrap.querySelectorAll("tr[data-contact-idx]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const idx = Number(tr.getAttribute("data-contact-idx"));
        zoomToContactPair(idx);
      });
    });
  }

  function zoomToContactPair(contactIdx) {
    if (!state.activeContactData || !state.activeContactData.contacts[contactIdx]) return;
    state.focusedContactIdx = contactIdx;
    document.getElementById("btn-clear-contact-zoom").style.display = "inline-block";

    document.querySelectorAll(".contacts-table tbody tr").forEach((tr) => {
      tr.classList.toggle("active-contact", Number(tr.getAttribute("data-contact-idx")) === contactIdx);
    });

    const fc = state.activeContactData.contacts[contactIdx];
    apply3DStyling();
    state.viewer.zoomTo(
      {
        model: state.primaryModel,
        or: [
          { chain: "A", resi: fc.tox_resnum },
          { chain: fc.ch_chain, resi: fc.ch_resnum },
        ],
      },
      350
    );
    state.viewer.zoom(0.68);
    state.viewer.render();
  }

  // -------------------------------------------------------------------------
  // Downloads (Aligned PDB & Filtered CSV)
  // -------------------------------------------------------------------------

  async function downloadAlignedPdb() {
    if (!state.activePoseId) return;
    const pose = state.allPosesById.get(state.activePoseId);
    if (!pose) return;
    const pdbText = await fetchPdbText(pose.pdb_file);
    const blob = new Blob([pdbText], { type: "chemical/x-pdb;charset=utf-8" });
    triggerDownload(blob, pose.pose_id + "__unified_OPM.pdb");
  }

  function downloadFilteredCsv() {
    const isCatalogMode = state.tierFilter === "catalog";
    const rows = state.filteredRows || [];
    if (!rows.length) return;

    let headers, lines;
    if (isCatalogMode) {
      headers = [
        "toxin_id",
        "toxin_name",
        "organism",
        "scaffold_group",
        "family_fold",
        "status_tier",
        "species_group",
        "evidence_tier",
        "length",
        "n_cys",
        "ptms",
        "converged_channels",
        "best_med10_I_sc",
        "uniprot",
      ];
      lines = rows.map((r) =>
        headers
          .map((h) => {
            const v = Array.isArray(r[h]) ? r[h].join(";") : r[h];
            return '"' + String(v == null ? "" : v).replace(/"/g, '""') + '"';
          })
          .join(",")
      );
    } else {
      headers = [
        "pose_id",
        "toxin_id",
        "toxin_name",
        "channel",
        "cluster_rank",
        "tier_badge",
        "site_label",
        "detailed_site",
        "scaffold_group",
        "evidence_tier",
        "boltz_iptm",
        "cluster_frac",
        "med10_I_sc",
        "med10_rmsBB_if",
        "med10_I_bsa",
        "com_xyz",
        "min_tox_z_A",
        "n_contacts_45A",
      ];
      lines = rows.map((r) =>
        headers
          .map((h) => {
            const v = Array.isArray(r[h]) ? r[h].join(";") : r[h];
            return '"' + String(v == null ? "" : v).replace(/"/g, '""') + '"';
          })
          .join(",")
      );
    }

    const csvText = [headers.join(",")].concat(lines).join("\n") + "\n";
    const blob = new Blob([csvText], { type: "text/csv;charset=utf-8" });
    triggerDownload(blob, "CaV_Toxin_Atlas_" + state.tierFilter + "_filtered.csv");
  }

  function triggerDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // -------------------------------------------------------------------------
  // UI Event Wiring
  // -------------------------------------------------------------------------

  function syncToolbarButtons() {
    document.getElementById("btn-toggle-surface").classList.toggle("active", state.showSurface);
    document.getElementById("btn-toggle-a2d").classList.toggle("active", state.showA2D);
    document.getElementById("btn-toggle-contacts").classList.toggle("active", state.showContacts);
    document.getElementById("btn-toggle-membrane").classList.toggle("active", state.showMembrane);

    document.querySelectorAll("[data-ch-style]").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-ch-style") === state.channelColorMode);
    });
  }

  function setTierFilter(newTier) {
    state.tierFilter = newTier;
    document.querySelectorAll(".tier-tab").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-tier") === newTier);
    });
    document.querySelectorAll(".counter-card").forEach((c) => c.classList.remove("active"));
    if (newTier === "catalog") document.getElementById("card-catalog")?.classList.add("active");
    else if (newTier === "stage1") document.getElementById("card-stage1")?.classList.add("active");
    else document.getElementById("card-stage2")?.classList.add("active");

    applyFiltersAndRenderTable();
  }

  // -------------------------------------------------------------------------
  // Relational Explorer (Below 3D Viewer) & Taxonomic Viewer
  // -------------------------------------------------------------------------

  function renderRelationalPanel(pose) {
    const wrap = document.getElementById("relational-panel-grid");
    const sub = document.getElementById("relational-subtitle");
    if (!wrap || !pose) return;

    const chDisp = pose.channel.replace("Cav", "CaV");
    if (sub) {
      sub.innerHTML = formatCaVHtml(
        escapeHtml(
          "Cross-channel & shared-site connections for " +
            pose.toxin_id +
            " (" +
            pose.toxin_name.split("(")[0].trim() +
            ") on " +
            chDisp +
            " · " +
            (pose.site_label || "Extracellular")
        )
      );
    }

    // 1. Same toxin across other CaV channels
    const sameToxin = (state.posesByToxin.get(pose.toxin_id) || []).filter((p) => p.pose_id !== pose.pose_id);

    // 2. Other toxins at the same channel + binding site
    const sameChannelSite = (state.atlas.poses || [])
      .filter(
        (p) =>
          p.toxin_id !== pose.toxin_id &&
          p.channel === pose.channel &&
          p.site_label === pose.site_label
      )
      .sort((a, b) => (a.med10_I_sc ?? 999) - (b.med10_I_sc ?? 999))
      .slice(0, 12);

    // 3. Same fold superfamily / scaffold toxins (best pose per toxin)
    const sameFoldMap = new Map();
    for (const p of state.atlas.poses || []) {
      if (p.toxin_id === pose.toxin_id) continue;
      if (p.fold_superfamily === pose.fold_superfamily || p.scaffold_group === pose.scaffold_group) {
        const prev = sameFoldMap.get(p.toxin_id);
        if (!prev || (p.med10_I_sc ?? 999) < (prev.med10_I_sc ?? 999)) {
          sameFoldMap.set(p.toxin_id, p);
        }
      }
    }
    const sameFold = Array.from(sameFoldMap.values())
      .sort((a, b) => (a.med10_I_sc ?? 999) - (b.med10_I_sc ?? 999))
      .slice(0, 12);

    function relChipHtml(p, showChannel) {
      const col = showChannel ? ISOFORM_DISPLAY_HEX[p.channel] || "#475569" : p.hex_code || "#721f81";
      const cTag = p.cluster_rank && p.cluster_rank > 1 ? " (c" + p.cluster_rank + ")" : "";
      const label = showChannel
        ? p.channel.replace("Cav", "CaV") + cTag + " · " + (p.site_label || "")
        : p.toxin_id + " " + shortToxinName(p.toxin_name) + " (" + p.channel.replace("Cav", "CaV") + cTag + ")";
      const isc = p.med10_I_sc != null ? " " + formatNum(p.med10_I_sc, 1) : "";
      return (
        '<button type="button" class="rel-chip" data-rel-pose="' +
        escapeHtml(p.pose_id) +
        '">' +
        '<span class="hud-dot" style="background:' +
        escapeHtml(col) +
        '"></span>' +
        "<span>" +
        formatCaVHtml(escapeHtml(label)) +
        "</span>" +
        (isc ? '<span class="rel-isc">' + escapeHtml(isc) + "</span>" : "") +
        "</button>"
      );
    }

    wrap.innerHTML =
      '<div class="rel-card">' +
      '<div class="rel-card-title">Same Toxin Across Channels (' +
      sameToxin.length +
      ")</div>" +
      '<div class="rel-card-sub">Compare pose conservation vs. steric ejection or VSD switching</div>' +
      '<div class="rel-chip-list">' +
      (sameToxin.length
        ? sameToxin.map((p) => relChipHtml(p, true)).join("")
        : '<span class="rel-empty">Single converged channel pose in current freeze</span>') +
      "</div></div>" +
      '<div class="rel-card">' +
      '<div class="rel-card-title">Other Toxins at ' +
      formatCaVHtml(escapeHtml(chDisp + " · " + (pose.site_label || "Site"))) +
      " (" +
      sameChannelSite.length +
      ")</div>" +
      '<div class="rel-card-sub">Converged competitors &amp; pharmacophore partners at this site</div>' +
      '<div class="rel-chip-list">' +
      (sameChannelSite.length
        ? sameChannelSite.map((p) => relChipHtml(p, false)).join("")
        : '<span class="rel-empty">No other converged toxins at this channel &amp; site</span>') +
      "</div></div>" +
      '<div class="rel-card">' +
      '<div class="rel-card-title">Related Fold: ' +
      escapeHtml(pose.fold_superfamily || pose.scaffold_group || "Same Scaffold") +
      " (" +
      sameFold.length +
      ")</div>" +
      '<div class="rel-card-sub">Other toxins sharing the same structural fold superfamily</div>' +
      '<div class="rel-chip-list">' +
      (sameFold.length
        ? sameFold.map((p) => relChipHtml(p, false)).join("")
        : '<span class="rel-empty">No other converged toxins in this fold</span>') +
      "</div></div>";

    wrap.querySelectorAll(".rel-chip[data-rel-pose]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        clearSpotlightBanner();
        await selectPose(btn.getAttribute("data-rel-pose"));
        document.querySelector(".viewer-card")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
    });
  }

  function renderTaxonomyView(activeAnimalFilter) {
    const treeEl = document.getElementById("taxonomy-channel-tree");
    const drawerEl = document.getElementById("taxonomy-channel-drawer");
    const toxContainer = document.getElementById("taxonomy-toxins-grid");
    if (!treeEl || !drawerEl || !toxContainer || !state.atlas) return;

    const chFamilies = [
      { fam: "Cav1", title: "CaV1 (L-type)", color: "#3B66B2", channels: ["Cav1.1", "Cav1.2", "Cav1.3", "Cav1.4"] },
      { fam: "Cav2", title: "CaV2 (P/Q, N, R)", color: "#0D6E7A", channels: ["Cav2.1", "Cav2.2", "Cav2.3"] },
      { fam: "Cav3", title: "CaV3 (T-type)", color: "#1A7A58", channels: ["Cav3.1", "Cav3.2", "Cav3.3"] },
    ];

    function showChannelDrawer(ch) {
      const poses = (state.atlas.poses || []).filter((p) => p.channel === ch);
      const s2Count = poses.filter((p) => p.is_stage2).length;
      const chCol = ISOFORM_DISPLAY_HEX[ch] || "#334155";

      treeEl.querySelectorAll(".tree-leaf-node").forEach((n) => {
        n.classList.toggle("active", n.getAttribute("data-tree-ch") === ch);
      });

      const bySite = new Map();
      for (const p of poses) {
        const s = p.site_label || "Other";
        if (!bySite.has(s)) bySite.set(s, []);
        bySite.get(s).push(p);
      }

      const siteSections = Array.from(bySite.entries())
        .sort((a, b) => b[1].length - a[1].length)
        .map(([site, list]) => {
          const chips = list
            .sort((a, b) => (a.med10_I_sc ?? 999) - (b.med10_I_sc ?? 999))
            .map((p) => {
              const isc = p.med10_I_sc != null ? " (" + formatNum(p.med10_I_sc, 1) + ")" : "";
              const cTag = p.cluster_rank && p.cluster_rank > 1 ? " [c" + p.cluster_rank + "]" : "";
              return (
                '<button type="button" class="rel-chip" data-tax-pose="' +
                escapeHtml(p.pose_id) +
                '">' +
                '<span class="hud-dot" style="background:' +
                escapeHtml(p.hex_code) +
                '"></span>' +
                escapeHtml(p.toxin_id + " " + shortToxinName(p.toxin_name) + cTag + isc) +
                "</button>"
              );
            })
            .join("");
          return (
            '<div class="drawer-site-block">' +
            '<div class="drawer-site-title">' +
            escapeHtml(site) +
            " (" +
            list.length +
            ")</div>" +
            '<div class="rel-chip-list">' +
            chips +
            "</div></div>"
          );
        })
        .join("");

      drawerEl.innerHTML =
        '<div class="drawer-head">' +
        '<span class="badge-channel" style="background:' +
        escapeHtml(chCol) +
        '; font-size:12.5px; padding:3px 10px;">' +
        formatCaVHtml(escapeHtml(ch.replace("Cav", "CaV"))) +
        "</span>" +
        '<span class="drawer-counts">' +
        s2Count +
        " Stage-2 refined · " +
        poses.length +
        " Stage-1 converged poses</span>" +
        "</div>" +
        (siteSections || '<div class="empty-notice">No converged poses yet for this isoform.</div>');

      drawerEl.querySelectorAll("[data-tax-pose]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const pid = btn.getAttribute("data-tax-pose");
          if (!pid) return;
          clearSpotlightBanner();
          switchView("explorer");
          await selectPose(pid);
        });
      });
    }

    // Build interactive horizontal phylogenetic tree
    treeEl.innerHTML =
      '<div class="phylo-tree">' +
      '<div class="phylo-root-col"><div class="phylo-root-node">Human Ca<sub>V</sub>1–3</div></div>' +
      '<div class="phylo-branches-col">' +
      chFamilies
        .map((grp) => {
          const leaves = grp.channels
            .map((ch) => {
              const poses = (state.atlas.poses || []).filter((p) => p.channel === ch);
              const s2 = poses.filter((p) => p.is_stage2).length;
              const col = ISOFORM_DISPLAY_HEX[ch] || "#334155";
              return (
                '<button type="button" class="tree-leaf-node" data-tree-ch="' +
                escapeHtml(ch) +
                '" style="--node-col:' +
                escapeHtml(col) +
                ';">' +
                '<span class="tree-leaf-dot" style="background:' +
                escapeHtml(col) +
                '"></span>' +
                '<span class="tree-leaf-name">' +
                formatCaVHtml(escapeHtml(ch.replace("Cav", "CaV"))) +
                "</span>" +
                '<span class="tree-leaf-meta">' +
                s2 +
                " S2 · " +
                poses.length +
                " S1</span>" +
                "</button>"
              );
            })
            .join("");

          return (
            '<div class="phylo-clade-row">' +
            '<div class="phylo-clade-node" style="border-left:3px solid ' +
            escapeHtml(grp.color) +
            ';">' +
            formatCaVHtml(escapeHtml(grp.title)) +
            "</div>" +
            '<div class="phylo-leaves-col">' +
            leaves +
            "</div></div>"
          );
        })
        .join("") +
      "</div></div>";

    treeEl.querySelectorAll(".tree-leaf-node").forEach((node) => {
      const ch = node.getAttribute("data-tree-ch");
      node.addEventListener("mouseenter", () => showChannelDrawer(ch));
      node.addEventListener("click", () => showChannelDrawer(ch));
    });

    // Default open Cav2.2 (highest pose count) in drawer
    showChannelDrawer("Cav2.2");

    // 2. Toxin Taxonomy filtered by Animal Group
    const animFilter = activeAnimalFilter || "ALL";
    const animCounts = { ALL: 0, Spider: 0, "Cone snail": 0, Snake: 0, Scorpion: 0, Other: 0 };
    for (const c of state.atlas.catalog || []) {
      animCounts.ALL++;
      const ag = c.animal_group || "Other";
      animCounts[ag] = (animCounts[ag] || 0) + 1;
    }
    const pillsWrap = document.getElementById("tax-animal-pills");
    if (pillsWrap) {
      const animLabels = [
        ["ALL", "All Animals"],
        ["Spider", "Spiders"],
        ["Cone snail", "Cone snails"],
        ["Snake", "Snakes"],
        ["Scorpion", "Scorpions"],
        ["Other", "Other"],
      ];
      pillsWrap.innerHTML = animLabels
        .map(
          ([val, lbl]) =>
            '<button type="button" class="tax-pill ' +
            (animFilter === val ? "active" : "") +
            '" data-tax-animal="' +
            val +
            '">' +
            escapeHtml(lbl) +
            " (" +
            (animCounts[val] || 0) +
            ")</button>"
        )
        .join("");
      pillsWrap.querySelectorAll("[data-tax-animal]").forEach((pill) => {
        pill.addEventListener("click", () => renderTaxonomyView(pill.getAttribute("data-tax-animal")));
      });
    }

    const scaffoldGroups = new Map();
    for (const c of state.atlas.catalog || []) {
      if (animFilter !== "ALL" && c.animal_group !== animFilter) continue;
      const sg = c.scaffold_group || "Other";
      if (!scaffoldGroups.has(sg)) scaffoldGroups.set(sg, []);
      scaffoldGroups.get(sg).push(c);
    }

    toxContainer.innerHTML = Array.from(scaffoldGroups.entries())
      .sort((a, b) => b[1].length - a[1].length)
      .map(([sg, items]) => {
        const convergedCount = items.filter((i) => i.n_stage1_poses > 0).length;
        const sortedItems = items
          .slice()
          .sort((a, b) => (b.n_stage2_poses - a.n_stage2_poses) || (b.n_stage1_poses - a.n_stage1_poses));
        const renderChip = (c) => {
          const col = c.n_stage1_poses > 0 ? c.hex_code : "#969696";
          const disabledAttr = c.best_pose_id ? "" : ' disabled title="Unconverged in Stage 1"';
          return (
            '<button type="button" class="rel-chip' +
            (c.best_pose_id ? "" : " is-muted") +
            '" data-tax-pose="' +
            escapeHtml(c.best_pose_id || "") +
            '"' +
            disabledAttr +
            ">" +
            '<span class="hud-dot" style="background:' +
            escapeHtml(col) +
            '"></span>' +
            escapeHtml(c.toxin_id + " " + shortToxinName(c.toxin_name)) +
            "</button>"
          );
        };
        const visibleChips = sortedItems.slice(0, 28).map(renderChip).join("");
        const hiddenChips = sortedItems.slice(28).map(renderChip).join("");

        return (
          '<div class="tax-tox-card">' +
          '<div class="tax-iso-head">' +
          "<strong>" +
          escapeHtml(sg) +
          "</strong>" +
          '<span class="tax-count">' +
          items.length +
          " toxins (" +
          convergedCount +
          " converged)</span>" +
          "</div>" +
          '<div class="rel-chip-list">' +
          visibleChips +
          (hiddenChips
            ? '<span class="tax-extra-chips" style="display:none;">' +
              hiddenChips +
              '</span><button type="button" class="btn-tool tax-expand-btn">Show all (' +
              items.length +
              ")</button>"
            : "") +
          "</div></div>"
        );
      })
      .join("");

    toxContainer.querySelectorAll(".tax-expand-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const extra = btn.previousElementSibling;
        if (extra) extra.style.display = "contents";
        btn.remove();
      });
    });

    toxContainer.querySelectorAll("[data-tax-pose]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const pid = btn.getAttribute("data-tax-pose");
        if (!pid) return;
        clearSpotlightBanner();
        switchView("explorer");
        await selectPose(pid);
      });
    });
  }

  function bindEvents() {
    // Snapshot PNG and shareable deep link
    const btnSnap = document.getElementById("btn-snapshot");
    if (btnSnap) {
      btnSnap.addEventListener("click", () => {
        if (!state.viewer) return;
        state.viewer.render();
        const a = document.createElement("a");
        a.href = state.viewer.pngURI();
        a.download = (state.activePoseId || "cav_atlas") + ".png";
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
      });
    }
    const btnLink = document.getElementById("btn-copy-link");
    if (btnLink) {
      btnLink.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(location.href);
          btnLink.textContent = "Link copied";
        } catch (err) {
          btnLink.textContent = "Copy failed";
        }
        setTimeout(() => { btnLink.textContent = "Copy link"; }, 1600);
      });
    }

    // Top View Switcher (Overview <-> 3D Explorer)
    document.querySelectorAll(".nav-tab[data-view]").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.getAttribute("data-view")));
    });
    const btnLaunch = document.getElementById("btn-launch-explorer");
    if (btnLaunch) {
      btnLaunch.addEventListener("click", () => switchView("explorer"));
    }
    document.querySelectorAll("[data-ov-tier]").forEach((card) => {
      card.addEventListener("click", () => {
        switchView("explorer");
        setTierFilter(card.getAttribute("data-ov-tier"));
      });
    });

    // Tier tabs & pipeline cards
    document.querySelectorAll(".tier-tab").forEach((btn) => {
      btn.addEventListener("click", () => setTierFilter(btn.getAttribute("data-tier")));
    });
    document.querySelectorAll(".counter-card[data-tier-jump]").forEach((card) => {
      card.addEventListener("click", () => {
        switchView("explorer");
        setTierFilter(card.getAttribute("data-tier-jump"));
      });
    });

    // Search & dropdown filters
    document.getElementById("search-input").addEventListener("input", (e) => {
      state.searchQuery = e.target.value || "";
      applyFiltersAndRenderTable();
    });
    document.getElementById("filter-channel").addEventListener("change", (e) => {
      state.channelFilter = e.target.value;
      applyFiltersAndRenderTable();
    });
    document.getElementById("filter-site").addEventListener("change", (e) => {
      state.siteFilter = e.target.value;
      applyFiltersAndRenderTable();
    });
    document.getElementById("filter-scaffold").addEventListener("change", (e) => {
      state.scaffoldFilter = e.target.value;
      applyFiltersAndRenderTable();
    });
    const animSel = document.getElementById("filter-animal");
    if (animSel) {
      animSel.addEventListener("change", (e) => {
        state.animalFilter = e.target.value;
        applyFiltersAndRenderTable();
      });
    }

    // 3D Toolbar toggles
    document.querySelectorAll("[data-ch-style]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.channelColorMode = btn.getAttribute("data-ch-style");
        syncToolbarButtons();
        const v = state.viewer.getView();
        apply3DStyling();
        state.viewer.setView(v);
        state.viewer.render();
      });
    });

    document.getElementById("btn-toggle-surface").addEventListener("click", () => {
      state.showSurface = !state.showSurface;
      syncToolbarButtons();
      const v = state.viewer.getView();
      apply3DStyling();
      state.viewer.setView(v);
      state.viewer.render();
    });

    document.getElementById("btn-toggle-a2d").addEventListener("click", () => {
      state.showA2D = !state.showA2D;
      syncToolbarButtons();
      const v = state.viewer.getView();
      apply3DStyling();
      state.viewer.setView(v);
      state.viewer.render();
    });

    document.getElementById("btn-toggle-contacts").addEventListener("click", () => {
      state.showContacts = !state.showContacts;
      syncToolbarButtons();
      const v = state.viewer.getView();
      apply3DStyling();
      state.viewer.setView(v);
      state.viewer.render();
    });

    document.getElementById("btn-toggle-membrane").addEventListener("click", () => {
      state.showMembrane = !state.showMembrane;
      syncToolbarButtons();
      const v = state.viewer.getView();
      apply3DStyling();
      state.viewer.setView(v);
      state.viewer.render();
    });

    // Camera view presets
    document.getElementById("btn-view-side").addEventListener("click", () => orientCamera("side"));
    document.getElementById("btn-view-top").addEventListener("click", () => orientCamera("top"));
    document.getElementById("btn-view-toxin").addEventListener("click", () => orientCamera("toxin"));

    // Clear contact pair zoom
    document.getElementById("btn-clear-contact-zoom").addEventListener("click", () => {
      state.focusedContactIdx = null;
      document.getElementById("btn-clear-contact-zoom").style.display = "none";
      document.querySelectorAll(".contacts-table tbody tr").forEach((tr) => tr.classList.remove("active-contact"));
      apply3DStyling();
      orientCamera("side");
    });

    // Overlay all button in inspector
    document.getElementById("btn-overlay-all-isoforms").addEventListener("click", async () => {
      const pose = state.allPosesById.get(state.activePoseId);
      if (!pose) return;
      const companions = getCompanionPosesForToxin(pose).filter((c) => c.pose_id !== pose.pose_id && !c.is_splice);
      const allActive = companions.length > 0 && companions.every((c) => state.overlayIds.has(c.pose_id));
      await toggleOverlaysInPlace(allActive ? new Set() : new Set(companions.map((c) => c.pose_id)));
    });

    // Spotlight close button
    document.getElementById("story-close").addEventListener("click", () => {
      document.getElementById("story-banner").classList.remove("visible");
    });

    // Downloads & reset
    document.getElementById("btn-download-pdb").addEventListener("click", downloadAlignedPdb);
    document.getElementById("btn-download-csv").addEventListener("click", downloadFilteredCsv);
    document.getElementById("btn-download-csv-top").addEventListener("click", downloadFilteredCsv);

    document.getElementById("btn-reset-all").addEventListener("click", () => {
      state.searchQuery = "";
      state.channelFilter = "ALL";
      state.siteFilter = "ALL";
      state.scaffoldFilter = "ALL";
      state.animalFilter = "ALL";
      document.getElementById("search-input").value = "";
      document.getElementById("filter-channel").value = "ALL";
      document.getElementById("filter-site").value = "ALL";
      document.getElementById("filter-scaffold").value = "ALL";
      const animEl = document.getElementById("filter-animal");
      if (animEl) animEl.value = "ALL";
      setTierFilter("stage2");
      activateSpotlight("membrane_t059");
    });

    window.addEventListener("resize", () => {
      if (state.viewer) state.viewer.resize();
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    init().catch((err) => {
      console.error("Atlas initialization error:", err);
      document.getElementById("vp-title").textContent = "Failed to initialize atlas";
      document.getElementById("vp-subtitle").textContent = String(err.message || err);
    });
  });
})();
