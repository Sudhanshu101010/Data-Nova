/* Lumina — frontend controller */
(() => {
  "use strict";

  const PALETTE = ["#8b7bff", "#3ddab4", "#ffb86b", "#ff7b9c", "#5bc8ff", "#c9a6ff", "#ffe07a", "#7be0a8"];
  const TYPE_ICON = { number: "#", date: "◷", category: "◇", text: "T", boolean: "◐" };

  const state = {
    profile: null,
    status: null,
    charts: new Map(),
    busy: false,
    previewLoaded: false,
  };

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  /* ── utilities ─────────────────────────────────────────────────── */

  function esc(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function md(text) {
    return esc(text)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|\s)_(.+?)_(?=\s|$|[.,])/g, "$1<em>$2</em>")
      .replace(/\n+/g, "<br>");
  }

  function fmtNum(value, format = "number") {
    if (value === null || value === undefined) return "—";
    const n = Number(value);
    if (!Number.isFinite(n)) return "—";
    if (format === "percent") return `${n.toFixed(1)}%`;
    const prefix = format === "currency" ? "$" : "";
    const sign = n < 0 ? "-" : "";
    const a = Math.abs(n);
    const trim = (v, d) => v.toFixed(d).replace(/\.0+$/, "");
    if (a >= 1e9) return `${sign}${prefix}${(a / 1e9).toFixed(2)}B`;
    if (a >= 1e6) return `${sign}${prefix}${(a / 1e6).toFixed(2)}M`;
    if (a >= 1e4) return `${sign}${prefix}${Math.round(a / 1e3).toLocaleString()}K`;
    if (a >= 1e3) return `${sign}${prefix}${(a / 1e3).toFixed(1)}K`;
    if (a >= 100) return `${sign}${prefix}${Math.round(a).toLocaleString()}`;
    if (a >= 10) return `${sign}${prefix}${trim(a, 1)}`;
    if (a > 0) return `${sign}${prefix}${trim(a, 2)}`;
    return `${prefix}0`;
  }

  const truncate = (value, max) => {
    const text = String(value ?? "");
    return text.length > max ? `${text.slice(0, max - 1)}…` : text;
  };

  function toast(message) {
    const node = $("#toast");
    node.textContent = message;
    node.hidden = false;
    clearTimeout(toast._timer);
    toast._timer = setTimeout(() => { node.hidden = true; }, 5200);
  }

  /* ── Chart.js defaults ────────────────────────────────────────── */

  if (window.Chart) {
    Chart.defaults.font.family = "'Inter', -apple-system, 'Segoe UI', sans-serif";
    Chart.defaults.font.size = 11;
    Chart.defaults.color = "#8a8a9e";
    Chart.defaults.borderColor = "rgba(255,255,255,0.05)";
    Chart.defaults.animation.duration = 620;
    Chart.defaults.animation.easing = "easeOutQuart";
  }

  const AXIS = {
    grid: { display: false, drawBorder: false },
    border: { display: false },
    ticks: { color: "#7c7c92", padding: 6, font: { size: 10.5 } },
  };

  function destroyChart(key) {
    const existing = state.charts.get(key);
    if (existing) { existing.destroy(); state.charts.delete(key); }
  }

  function valueAxis(kind) {
    return {
      ...AXIS,
      grid: { color: "rgba(255,255,255,0.055)", drawTicks: false },
      border: { display: false },
      ticks: { ...AXIS.ticks, callback: (value) => fmtNum(value, kind) },
    };
  }

  function renderChart(canvas, spec, key) {
    if (!canvas || !spec || !window.Chart) return;
    destroyChart(key);
    const kind = spec.format || "number";
    const labels = spec.labels || [];
    let config;

    if (spec.type === "scatter") {
      config = {
        type: "scatter",
        data: {
          datasets: (spec.series || []).map((series, index) => ({
            label: series.name,
            data: series.data,
            backgroundColor: "rgba(139,123,255,0.55)",
            borderColor: PALETTE[index % PALETTE.length],
            pointRadius: 2.8,
            pointHoverRadius: 5,
          })),
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                label: (ctx) => [
                  `${spec.x_label || "x"}: ${fmtNum(ctx.parsed.x, spec.x_format || "number")}`,
                  `${spec.y_label || "y"}: ${fmtNum(ctx.parsed.y, spec.y_format || "number")}`,
                ],
              },
            },
          },
          scales: {
            x: { ...AXIS, grid: { color: "rgba(255,255,255,0.05)" }, ticks: { ...AXIS.ticks, callback: (v) => fmtNum(v, spec.x_format) } },
            y: valueAxis(spec.y_format || "number"),
          },
        },
      };
    } else if (spec.type === "doughnut") {
      const values = spec.series?.[0]?.data || [];
      const total = values.reduce((sum, value) => sum + Number(value || 0), 0);
      config = {
        type: "doughnut",
        data: {
          labels,
          datasets: [{
            data: values,
            backgroundColor: PALETTE.slice(0, Math.max(values.length, 1)),
            borderColor: "rgba(8,8,12,0.9)",
            borderWidth: 2,
            hoverOffset: 8,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: "62%",
          plugins: {
            legend: {
              position: "right",
              labels: { boxWidth: 8, boxHeight: 8, usePointStyle: true, pointStyle: "circle", padding: 10, font: { size: 10.5 } },
            },
            tooltip: {
              callbacks: {
                label: (ctx) => {
                  const value = Number(ctx.raw || 0);
                  const share = total ? (value / total) * 100 : 0;
                  return `${ctx.label}: ${fmtNum(value, kind)} (${share.toFixed(1)}%)`;
                },
              },
            },
          },
        },
      };
    } else {
      const horizontal = Boolean(spec.horizontal);
      const isLine = spec.type === "line";
      const datasets = (spec.series || []).map((series, index) => {
        const color = PALETTE[index % PALETTE.length];
        const base = {
          label: series.name,
          data: series.data,
          borderColor: color,
          backgroundColor: isLine ? color : "rgba(139,123,255,0.72)",
          tension: 0.34,
          borderWidth: isLine ? 2.2 : 0,
          pointRadius: 0,
          pointHoverRadius: 5,
          pointBackgroundColor: color,
          borderRadius: isLine ? 0 : 5,
          borderSkipped: false,
          maxBarThickness: 38,
        };
        if (isLine) {
          const ctx = canvas.getContext("2d");
          const gradient = ctx.createLinearGradient(0, 0, 0, canvas.height || 240);
          gradient.addColorStop(0, hexToRgba(color, 0.38));
          gradient.addColorStop(1, hexToRgba(color, 0.02));
          base.backgroundColor = gradient;
          base.fill = true;
        }
        if (spec.type === "bar" && spec.compact) base.backgroundColor = "rgba(61,218,180,0.62)";
        return base;
      });

      const categoryAxis = {
        ...AXIS,
        grid: { display: false },
        ticks: {
          ...AXIS.ticks,
          maxRotation: 0,
          autoSkip: true,
          autoSkipPadding: 8,
          callback: function (value) {
            const label = this.getLabelForValue(value);
            return truncate(label, horizontal ? 20 : 16);
          },
        },
      };

      config = {
        type: isLine ? "line" : "bar",
        data: { labels, datasets },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          indexAxis: horizontal ? "y" : "x",
          interaction: { mode: isLine ? "index" : "nearest", intersect: false },
          plugins: {
            legend: { display: false },
            tooltip: {
              backgroundColor: "rgba(18,18,26,0.96)",
              borderColor: "rgba(255,255,255,0.09)",
              borderWidth: 1,
              padding: 10,
              titleFont: { size: 11, weight: "600" },
              bodyFont: { size: 11 },
              displayColors: false,
              callbacks: {
                label: (ctx) => {
                  const raw = ctx.parsed[horizontal ? "x" : "y"];
                  return ` ${fmtNum(raw, kind)}`;
                },
              },
            },
          },
          scales: horizontal ? { x: valueAxis(kind), y: categoryAxis } : { x: categoryAxis, y: valueAxis(kind) },
        },
      };
    }

    try {
      state.charts.set(key, new Chart(canvas, config));
    } catch (error) {
      console.error("Chart render failed", error, spec);
    }
  }

  function hexToRgba(hex, alpha) {
    const clean = hex.replace("#", "");
    const value = parseInt(clean, 16);
    const r = (value >> 16) & 255;
    const g = (value >> 8) & 255;
    const b = value & 255;
    return `rgba(${r},${g},${b},${alpha})`;
  }

  function renderSpark(canvas, values, format) {
    if (!canvas || !values || values.length < 2 || !window.Chart) return;
    const key = `spark-${canvas.id}`;
    destroyChart(key);
    const ctx = canvas.getContext("2d");
    const gradient = ctx.createLinearGradient(0, 0, 0, 34);
    gradient.addColorStop(0, hexToRgba("#8b7bff", 0.42));
    gradient.addColorStop(1, hexToRgba("#8b7bff", 0.01));
    state.charts.set(key, new Chart(canvas, {
      type: "line",
      data: {
        labels: values.map((_, i) => i),
        datasets: [{
          data: values,
          borderColor: "#a294ff",
          borderWidth: 1.6,
          backgroundColor: gradient,
          fill: true,
          tension: 0.4,
          pointRadius: 0,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: { legend: { display: false }, tooltip: { enabled: false } },
        scales: { x: { display: false }, y: { display: false } },
      },
    }));
  }

  /* ── status / boot ────────────────────────────────────────────── */

  async function loadStatus() {
    try {
      const response = await fetch("/api/status");
      const status = await response.json();
      state.status = status;
      const chip = $("#aiChip");
      const dot = $("#aiDot");
      const label = $("#aiLabel");
      chip.classList.remove("live", "solo");
      if (status.ai?.available) {
        chip.classList.add("live");
        label.textContent = `${status.ai.model} · local`;
        $("#enginePill").textContent = "open-source model";
        $("#dockSub").textContent = `Answers planned and explained by ${status.ai.model}`;
        $("#dockFoot").textContent = "The model runs on this machine — no data leaves your computer.";
      } else {
        chip.classList.add("solo");
        label.textContent = "analytics mode";
        $("#enginePill").textContent = "analytics engine";
        $("#dockSub").textContent = "Computed answers, no model connected";
        $("#dockFoot").textContent = "Start Ollama and pull a model for written explanations.";
      }
      dot.title = status.ai?.available ? "Local model connected" : "No local model running";
    } catch {
      $("#aiLabel").textContent = "offline";
    }
  }

  async function loadSamples() {
    const holder = $("#sampleList");
    try {
      const response = await fetch("/api/samples");
      const samples = await response.json();
      holder.innerHTML = samples.filter((sample) => sample.available).map((sample) => `
        <button class="sample-card" data-sample="${esc(sample.id)}">
          <div class="sample-go">
            <h3>${esc(sample.title)}</h3>
            <span class="arrow">→</span>
          </div>
          <p>${esc(sample.description)}</p>
        </button>`).join("");
      $$(".sample-card", holder).forEach((card) => {
        card.addEventListener("click", () => loadSample(card.dataset.sample));
      });
    } catch {
      holder.innerHTML = `<p class="sample-card">Sample datasets are unavailable. Upload your own CSV instead.</p>`;
    }
  }

  /* ── upload / loading ─────────────────────────────────────────── */

  function showOverlay(title) {
    $("#overlayTitle").textContent = title;
    const steps = $$("#overlaySteps li");
    steps.forEach((step) => step.classList.remove("done"));
    $("#overlay").hidden = false;
    let index = 0;
    clearInterval(showOverlay._timer);
    showOverlay._timer = setInterval(() => {
      if (index < steps.length) steps[index].classList.add("done");
      index += 1;
      if (index > steps.length) clearInterval(showOverlay._timer);
    }, 480);
  }

  function hideOverlay() {
    clearInterval(showOverlay._timer);
    $("#overlay").hidden = true;
  }

  function setDockCollapsed(collapsed) {
    const docked = $("#dockToggle");
    $("#workspace").classList.toggle("dock-collapsed", collapsed);
    docked.setAttribute("aria-expanded", String(!collapsed));
    const label = collapsed ? "Expand the assistant" : "Collapse the assistant";
    docked.setAttribute("aria-label", label);
    docked.title = label;
  }

  async function uploadFile(file) {
    if (!file) return;
    showOverlay("Reading your data…");
    try {
      const body = new FormData();
      body.append("file", file);
      const response = await fetch("/api/datasets", { method: "POST", body });
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(error.detail || "Could not read that file.");
      }
      showProfile(await response.json());
    } catch (error) {
      toast(error.message || "Upload failed.");
    } finally {
      hideOverlay();
    }
  }

  async function loadSample(id) {
    showOverlay("Loading sample dataset…");
    try {
      const response = await fetch(`/api/samples/${encodeURIComponent(id)}`, { method: "POST" });
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(error.detail || "Sample could not be loaded.");
      }
      showProfile(await response.json());
    } catch (error) {
      toast(error.message || "Sample failed to load.");
    } finally {
      hideOverlay();
    }
  }

  /* ── workspace rendering ──────────────────────────────────────── */

  function showProfile(profile) {
    state.profile = profile;
    state.previewLoaded = false;
    state.charts.forEach((chart) => chart.destroy());
    state.charts.clear();

    $("#landing").hidden = true;
    $("#workspace").hidden = false;
    $("#newDataBtn").hidden = false;

    $("#dsName").textContent = profile.name;
    $("#dsMeta").innerHTML = `${profile.shape.rows.toLocaleString()} rows · ${profile.shape.columns} columns`;
    $("#colCount").textContent = profile.shape.columns;
    $("#rangeChip").hidden = !profile.date_range;
    if (profile.date_range) $("#rangeChip").textContent = `${profile.date_range.start} → ${profile.date_range.end}`;

    renderSchema(profile);
    renderKpis(profile);
    renderInsights(profile);
    renderCharts(profile);
    renderSuggestions(profile);
    resetChat();

    const notes = $("#sidebarNotes");
    if (profile.notes && profile.notes.length) {
      notes.hidden = false;
      notes.innerHTML = profile.notes.map((note) => `<div>${esc(note)}</div>`).join("");
    } else {
      notes.hidden = true;
    }

    switchTab("overview");
    window.scrollTo({ top: 0 });
    $("#workspace").scrollTop = 0;
  }

  function renderSchema(profile) {
    $("#schemaList").innerHTML = profile.columns.map((column) => {
      const meta = column.kind === "number"
        ? `0–${fmtNum(column.max, column.format)}`
        : `${column.unique} uniq`;
      return `<li title="${esc(column.name)}">
        <span class="type-dot ${column.kind}">${TYPE_ICON[column.kind] || "·"}</span>
        <span class="schema-name">${esc(column.name)}</span>
        <span class="schema-meta">${esc(meta)}</span>
      </li>`;
    }).join("");
  }

  function renderKpis(profile) {
    const holder = $("#kpiGrid");
    holder.innerHTML = (profile.kpis || []).map((kpi, index) => {
      let delta = "";
      if (kpi.delta !== null && kpi.delta !== undefined) {
        const up = Number(kpi.delta) >= 0;
        delta = `<span class="delta ${up ? "up" : "down"}">${up ? "▲" : "▼"} ${Math.abs(Number(kpi.delta)).toFixed(1)}%</span>`;
      }
      const spark = kpi.spark && kpi.spark.length > 2
        ? `<div class="kpi-spark"><canvas id="spark-${index}"></canvas></div>`
        : "";
      return `<article class="kpi" style="animation-delay:${index * 60}ms">
        <div class="kpi-label">${esc(kpi.label)}</div>
        <div class="kpi-value" title="${esc(kpi.display)}">${esc(kpi.display)}</div>
        <div class="kpi-foot">${delta}<span>${esc(kpi.delta_label || kpi.sub || "")}</span></div>
        ${spark}
      </article>`;
    }).join("");

    (profile.kpis || []).forEach((kpi, index) => {
      if (kpi.spark && kpi.spark.length > 2) {
        const canvas = $(`#spark-${index}`);
        if (canvas) {
          canvas.id = `kpi-spark-${index}`;
          renderSpark(canvas, kpi.spark, kpi.format);
        }
      }
    });
  }

  function renderInsights(profile) {
    const holder = $("#insightList");
    if (!profile.insights?.length) {
      holder.innerHTML = `<div class="insight"><h4>No strong signals found</h4><p>This dataset has no clear numeric measure to rank. Try a file with at least one amount or quantity column.</p></div>`;
      return;
    }
    holder.innerHTML = profile.insights.map((insight, index) => `
      <article class="insight" style="animation-delay:${index * 55}ms">
        <span class="insight-tag">${esc(insight.tag)}</span>
        <h4>${esc(insight.title)}</h4>
        <p>${esc(insight.body)}</p>
        ${insight.chart ? `<button class="insight-link" data-jump="${esc(insight.chart)}">See the chart →</button>` : ""}
      </article>`).join("");

    $$("[data-jump]", holder).forEach((button) => {
      button.addEventListener("click", () => {
        const card = $(`[data-chart-card="${button.dataset.jump}"]`);
        if (!card) return;
        card.scrollIntoView({ behavior: "smooth", block: "center" });
        card.classList.add("flash");
        setTimeout(() => card.classList.remove("flash"), 1200);
      });
    });
  }

  function renderCharts(profile) {
    const holder = $("#chartGrid");
    if (!profile.charts?.length) {
      holder.innerHTML = `<div class="chart-card"><h4>Not enough numeric columns</h4><p class="chart-head"><span>Upload a dataset with at least one number and one grouping column to unlock charts.</span></p></div>`;
      return;
    }
    holder.innerHTML = profile.charts.map((chart, index) => `
      <article class="chart-card${chart.type === "line" ? " wide" : ""}" data-chart-card="${esc(chart.id)}" style="animation-delay:${index * 60}ms">
        <div class="chart-head">
          <div>
            <h4>${esc(chart.title)}</h4>
            <p>${esc(chart.subtitle || "")}</p>
          </div>
          <span class="chart-badge">${chart.type === "doughnut" ? "share" : chart.type}</span>
        </div>
        <div class="chart-body${chart.type === "line" ? " tall" : ""}">
          <canvas id="chart-${esc(chart.id)}"></canvas>
        </div>
      </article>`).join("");

    requestAnimationFrame(() => {
      profile.charts.forEach((chart) => {
        renderChart($(`#chart-${chart.id}`), chart, `main-${chart.id}`);
      });
    });
  }

  function renderSuggestions(profile) {
    const holder = $("#suggestions");
    holder.innerHTML = (profile.preset_questions || []).slice(0, 4).map((question) => `
      <button class="suggestion" data-question="${esc(question)}">${esc(question)}</button>`).join("");
    $$(".suggestion", holder).forEach((button) => {
      button.addEventListener("click", () => {
        $("#questionInput").value = button.dataset.question;
        sendQuestion();
      });
    });
  }

  function resetChat() {
    const chat = $("#chat");
    $$(".msg", chat).forEach((node) => node.remove());
    $("#chatIntro").hidden = false;
  }

  /* ── tabs ─────────────────────────────────────────────────────── */

  function switchTab(tab) {
    $$(".tab").forEach((button) => button.classList.toggle("active", button.dataset.tab === tab));
    $("#panel-overview").hidden = tab !== "overview";
    $("#panel-data").hidden = tab !== "data";
    if (tab === "data") loadPreview();
  }

  async function loadPreview() {
    if (state.previewLoaded || !state.profile) return;
    state.previewLoaded = true;
    try {
      const response = await fetch(`/api/datasets/${state.profile.id}/preview?limit=40`);
      const data = await response.json();
      const table = $("#dataTable");
      const numeric = new Set((state.profile.columns || []).filter((c) => c.kind === "number").map((c) => c.name));
      $("thead", table).innerHTML = `<tr>${data.columns.map((column) => `<th>${esc(column)}</th>`).join("")}</tr>`;
      $("tbody", table).innerHTML = data.rows.map((row) => `<tr>${data.columns.map((column) => {
        const value = row[column];
        const display = value === null || value === undefined ? "—" : value;
        return `<td class="${numeric.has(column) ? "num" : ""}">${esc(display)}</td>`;
      }).join("")}</tr>`).join("");
      $("#tableFoot").textContent = `Showing ${data.rows.length} of ${data.total.toLocaleString()} rows · first sheet only`;
    } catch {
      $("#tableFoot").textContent = "Could not load rows for this dataset.";
    }
  }

  /* ── asking questions ─────────────────────────────────────────── */

  function addMessage(role, html) {
    const node = document.createElement("div");
    node.className = `msg msg-${role}`;
    node.innerHTML = role === "user" ? `<div class="msg-user">${esc(html)}</div>` : html;
    $("#chat").appendChild(node);
    $("#chat").scrollTop = $("#chat").scrollHeight;
    $("#chatIntro").hidden = true;
    return node;
  }

  async function sendQuestion() {
    const input = $("#questionInput");
    const question = input.value.trim();
    if (!question || state.busy || !state.profile) return;

    state.busy = true;
    input.value = "";
    input.style.height = "auto";
    $("#sendBtn").disabled = true;
    addMessage("user", question);

    const pending = addMessage("bot", `<div class="msg-bot">
      <div class="typing"><span></span><span></span><span></span>
        <span class="typing-label">${state.status?.ai?.available ? "planning the query…" : "computing…"}</span>
      </div></div>`);

    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dataset_id: state.profile.id, question }),
      });
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(error.detail || "That question could not be answered.");
      }
      const answer = await response.json();
      pending.remove();
      renderAnswer(answer);
    } catch (error) {
      pending.remove();
      addMessage("bot", `<div class="msg-bot"><div class="msg-answer">${esc(error.message || "Something went wrong.")}</div></div>`);
    } finally {
      state.busy = false;
      $("#sendBtn").disabled = false;
      input.focus();
    }
  }

  function renderAnswer(answer) {
    const chartId = `answer-${Date.now()}`;
    const hasChart = Boolean(answer.chart);
    const table = (answer.table || []).slice(0, 6).map((row) => `
      <div class="msg-table-row">
        <span class="label">${esc(row.label)}</span>
        <span class="value">${esc(row.display)}</span>
        <span class="share">${row.share === null || row.share === undefined ? "" : `${row.share}%`}</span>
      </div>`).join("");

    const facts = (answer.facts || []).map((fact) => `<li>${esc(fact)}</li>`).join("");
    const plan = answer.plan ? JSON.stringify({
      shape: answer.plan.shape,
      filters: answer.plan.filters,
      group_by: answer.plan.group_by,
      metric: answer.plan.metric,
      agg: answer.plan.agg,
      limit: answer.plan.limit,
      planned_by: answer.plan.planned_by,
    }, null, 2) : "";

    const engine = answer.engine === "llm"
      ? `<span class="engine-badge">${esc(answer.model || "local model")}</span>`
      : `<span class="engine-badge rules">computed</span>`;

    const node = addMessage("bot", `<div class="msg-bot">
      <div class="msg-answer">${md(answer.answer || "")}</div>
      ${hasChart ? `<div class="msg-chart"><canvas id="${chartId}"></canvas></div>` : ""}
      ${table ? `<div class="msg-table">${table}</div>` : ""}
      ${facts ? `<details class="math"><summary>Show the math</summary><ul>${facts}</ul>${plan ? `<pre class="math-plan">${esc(plan)}</pre>` : ""}</details>` : ""}
      <div class="msg-foot">
        <div class="left">${engine}<span>${answer.elapsed_ms ? `${(answer.elapsed_ms / 1000).toFixed(1)}s` : ""}</span></div>
        <span>${answer.ai_available ? "local model" : "analytics engine"}</span>
      </div>
    </div>`);

    if (hasChart) {
      const canvas = $(`#${chartId}`, node);
      requestAnimationFrame(() => renderChart(canvas, answer.chart, `answer-${chartId}`));
    }
    $("#chat").scrollTop = $("#chat").scrollHeight;
  }

  /* ── events ───────────────────────────────────────────────────── */

  function bindEvents() {
    $("#browseBtn").addEventListener("click", () => $("#fileInput").click());
    $("#fileInput").addEventListener("change", (event) => {
      const file = event.target.files?.[0];
      if (file) uploadFile(file);
      event.target.value = "";
    });

    const dropzone = $("#dropzone");
    ["dragenter", "dragover"].forEach((name) => {
      dropzone.addEventListener(name, (event) => {
        event.preventDefault();
        dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((name) => {
      dropzone.addEventListener(name, (event) => {
        event.preventDefault();
        dropzone.classList.remove("dragover");
      });
    });
    dropzone.addEventListener("drop", (event) => {
      const file = event.dataTransfer?.files?.[0];
      if (file) uploadFile(file);
    });
    window.addEventListener("dragover", (event) => event.preventDefault());
    window.addEventListener("drop", (event) => event.preventDefault());

    $("#newDataBtn").addEventListener("click", () => {
      state.profile = null;
      $("#workspace").hidden = true;
      $("#landing").hidden = false;
      $("#newDataBtn").hidden = true;
      window.scrollTo({ top: 0 });
    });
    $("#brandHome").addEventListener("click", (event) => {
      if (!state.profile) return;
      event.preventDefault();
      $("#newDataBtn").click();
    });

    $$(".tab").forEach((button) => {
      button.addEventListener("click", () => switchTab(button.dataset.tab));
    });

    $("#dockToggle").addEventListener("click", () => {
      setDockCollapsed(!$("#workspace").classList.contains("dock-collapsed"));
    });

    $("#reAskBtn").addEventListener("click", () => {
      setDockCollapsed(false);
      $("#dock").scrollIntoView({ behavior: "smooth", block: "nearest" });
      $("#questionInput").focus();
    });

    $("#composer").addEventListener("submit", (event) => {
      event.preventDefault();
      sendQuestion();
    });

    const input = $("#questionInput");
    input.addEventListener("input", () => {
      input.style.height = "auto";
      input.style.height = `${Math.min(input.scrollHeight, 120)}px`;
    });
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        sendQuestion();
      }
    });
  }

  bindEvents();
  loadStatus();
  loadSamples();
  setInterval(loadStatus, 30000);
})();
