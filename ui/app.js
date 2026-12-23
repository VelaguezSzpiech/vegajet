/* SPDX-License-Identifier: AGPL-3.0-only */
/* VegaJet web UI: no build step, no dependencies. Every network call goes to a route that the
   vegajet HTTP server implements; the static test checks that each literal below exists in
   core/server.cpp. */
"use strict";
(function () {
  const ROUTES = Object.freeze({
    health: "/health",
    models: "/v1/models",
    chat: "/v1/chat/completions",
    messages: "/v1/messages",
    metrics: "/metrics",
    rig: "/vj/v1/rig",
    plan: "/vj/v1/plan",
    advisor: "/vj/v1/advisor",
    advisorJobs: "/vj/v1/advisor/jobs",
    logs: "/vj/v1/logs",
  });

  const DEFAULT_BASE = "http://127.0.0.1:8080";
  const API_ROOT = "v1";  // the OpenAI surface lives under this suffix; the routes below are the full paths
  const PAGES = ["rig", "advisor", "plan", "chat", "api", "logs"];
  const STORE_BASE = "vegajet.ui.base";
  const STORE_KEY = "vegajet.ui.key";

  const $ = (id) => document.getElementById(id);

  // Seven power-of-two context steps, 2^11 (2K) .. 2^17 (128K): slider value 0..6 maps to exponent 11 + value.
  const SLIDER_STEPS = 6;

  const state = {
    messages: [],
    controller: null,
    timer: null,
    lastModel: "",
    logs: { seq: 0, lines: [] },
    // Plan (B5 step 7): the slider is quantized to powers of two, each request carries the next sequence number,
    // and a reply older than the last one shown is dropped.
    planSeq: 0,
    planShown: 0,
    planTimer: null,
    ctxExponent: 13,  // 2^13 = 8192 tokens
    // Advisor downloads (B5 step 6): one row per job and the timer that polls it.
    jobs: [],
    jobTimers: new Map(),
  };

  // ---------------------------------------------------------------- helpers

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [key, value] of Object.entries(attrs)) {
        if (value === null || value === undefined) continue;
        if (key === "class") node.className = value;
        else if (key === "text") node.textContent = value;
        else node.setAttribute(key, value);
      }
    }
    for (const child of children || []) {
      if (child === null || child === undefined) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  function currentBase() {
    const typed = $("base-url").value.trim().replace(/\/+$/, "");
    if (typed) return typed;
    if (location.protocol === "http:" || location.protocol === "https:") return location.origin;
    return DEFAULT_BASE;
  }

  function authHeaders(extra) {
    const headers = Object.assign({}, extra || {});
    const key = $("api-key").value.trim();
    if (key) headers.Authorization = "Bearer " + key;
    return headers;
  }

  async function request(path, options) {
    const opts = Object.assign({}, options || {});
    opts.headers = authHeaders(opts.headers);
    let res;
    try {
      res = await fetch(currentBase() + path, opts);
    } catch (err) {
      throw new Error("Cannot reach the node at " + currentBase() + ". Is `vegajet serve` running?");
    }
    if (!res.ok) {
      let detail = "";
      try {
        const text = await res.text();
        const parsed = JSON.parse(text);
        detail = parsed && parsed.error && parsed.error.message ? parsed.error.message : text.slice(0, 240);
      } catch (err) {
        detail = "";
      }
      const error = new Error("HTTP " + res.status + (detail ? ": " + detail : ""));
      error.status = res.status;
      throw error;
    }
    return res;
  }

  async function requestJson(path, options) {
    return (await request(path, options)).json();
  }

  function setText(id, text) {
    const node = $(id);
    if (node) node.textContent = text;
  }

  function setStatus(text, kind) {
    const node = $("conn-status");
    node.textContent = text;
    node.classList.toggle("is-ok", kind === "ok");
    node.classList.toggle("is-err", kind === "err");
  }

  function fmt(value, digits) {
    if (value === null || value === undefined || Number.isNaN(value)) return "—";
    if (typeof value !== "number") return String(value);
    if (Number.isInteger(value)) return value.toLocaleString();
    return value.toLocaleString(undefined, { maximumFractionDigits: digits === undefined ? 2 : digits });
  }

  function tableRows(body, rows) {
    const table = body.closest("table");
    // The narrow layout (style.css @media max-width 480px) stacks each row and shows the column name from
    // data-label; the header cells are the single source of the names.
    const heads = table && table.tHead ? Array.from(table.tHead.rows[0].cells).map((th) => th.textContent.trim()) : [];
    body.replaceChildren();
    for (const row of rows) {
      const tr = el("tr");
      row.forEach((cell, index) => {
        const td = el("td", { text: cell === null || cell === undefined ? "—" : String(cell) });
        td.setAttribute("data-label", heads[index] || "");
        tr.append(td);
      });
      body.append(tr);
    }
  }

  // A long-running advisor job (a download) polls its own row until the node's terminal state.
  function cancelJobs() {
    state.jobTimers.forEach((timer) => clearTimeout(timer));
    state.jobTimers.clear();
  }

  function card(label, value, note, wide) {
    return el("div", { class: "card" + (wide ? " card-wide" : "") }, [
      el("div", { class: "card-label", text: label }),
      el("div", { class: "card-value", text: value }),
      note ? el("div", { class: "card-note", text: note }) : null,
    ]);
  }

  // ---------------------------------------------------------------- metrics

  function parseLabels(text) {
    const labels = {};
    const re = /([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"/g;
    let m;
    while ((m = re.exec(text)) !== null) labels[m[1]] = m[2].replace(/\\"/g, '"');
    return labels;
  }

  // Prometheus text exposition -> scalar map (unlabelled samples) plus every series.
  function parseMetrics(text) {
    const scalars = new Map();
    const series = [];
    for (const raw of text.split("\n")) {
      const line = raw.trim();
      if (!line || line.startsWith("#")) continue;
      const m = /^([A-Za-z_:][A-Za-z0-9_:]*)(\{([^}]*)\})?\s+(\S+)/.exec(line);
      if (!m) continue;
      const value = Number(m[4]);
      if (!Number.isFinite(value)) continue;
      const entry = { name: m[1], labels: parseLabels(m[3] || ""), value: value };
      series.push(entry);
      if (!m[2]) scalars.set(entry.name, value);
    }
    return { scalars: scalars, series: series };
  }

  function scalar(metrics, name) {
    return metrics.scalars.has(name) ? metrics.scalars.get(name) : null;
  }

  function avgFromHistogram(metrics, base) {
    const sum = scalar(metrics, base + "_sum");
    const count = scalar(metrics, base + "_count");
    if (sum === null || !count) return null;
    return sum / count;
  }

  // ---------------------------------------------------------------- header

  function saveSettings() {
    try {
      localStorage.setItem(STORE_BASE, $("base-url").value.trim());
      sessionStorage.setItem(STORE_KEY, $("api-key").value);
    } catch (err) {
      /* storage can be blocked; the fields still work for this page */
    }
  }

  function loadSettings() {
    try {
      $("base-url").value = localStorage.getItem(STORE_BASE) || "";
      $("api-key").value = sessionStorage.getItem(STORE_KEY) || "";
    } catch (err) {
      /* ignore */
    }
    if (!$("base-url").value && (location.protocol === "http:" || location.protocol === "https:")) {
      $("base-url").value = location.origin;
    }
  }

  async function probe() {
    setStatus("Connecting to " + currentBase() + " …");
    try {
      const health = await requestJson(ROUTES.health);
      state.lastModel = health.model || "";
      setStatus("Connected · " + (health.model || "model") + " · " + currentBase(), "ok");
      if (!$("chat-model").value && health.model) $("chat-model").value = health.model;
      return health;
    } catch (err) {
      setStatus("Node check failed: " + err.message, "err");
      return null;
    }
  }

  // ---------------------------------------------------------------- Rig

  async function loadRig(announce) {
    const healthBox = $("rig-health");
    const errBox = $("rig-error");
    errBox.textContent = "";
    if (announce) healthBox.replaceChildren(card("Status", "Loading…", ""));

    const health = await probe();
    if (!health) {
      healthBox.replaceChildren(card("Status", "Offline", "the health route did not answer"));
      errBox.textContent = "Check the node URL, that `vegajet serve` is running, and that the page can reach it.";
      return;
    }

    let models = null;
    let metrics = null;
    let inventory = null;
    try {
      models = await requestJson(ROUTES.models);
    } catch (err) {
      errBox.textContent = err.message;
    }
    try {
      inventory = await requestJson(ROUTES.rig);
    } catch (err) {
      errBox.textContent = (errBox.textContent ? errBox.textContent + " " : "") + "Card inventory unavailable: " + err.message;
    }
    try {
      metrics = parseMetrics(await (await request(ROUTES.metrics)).text());
    } catch (err) {
      errBox.textContent = (errBox.textContent ? errBox.textContent + " " : "") + "Metrics unavailable: " + err.message;
    }

    const modelEntry = models && models.data && models.data[0] ? models.data[0] : null;
    const hasTelemetry = metrics && metrics.series.some((s) => s.name === "vegajet_gpu_temperature_celsius");
    const inventoryCards = inventory && Array.isArray(inventory.cards) ? inventory.cards : [];
    setText("rig-hw-note", (inventoryCards.length
      ? "Inventory from GET /vj/v1/rig (doctor --report): SKU estimate, not a measured card. "
      : "The node reported no card inventory (GET /vj/v1/rig returned none). ")
      + (hasTelemetry
        ? "Temperatures, power and ECC come from the metrics route."
        : "No GPU telemetry in this scrape: start the server with hardware metrics for temperatures, power and ECC."));

    const cards = [];
    if (metrics) {
      const requests = scalar(metrics, "vegajet_requests_total");
      const generated = scalar(metrics, "vegajet_generated_tokens_total");
      const active = scalar(metrics, "vegajet_active_requests");
      const queue = scalar(metrics, "vegajet_queue_depth");
      const ttft = avgFromHistogram(metrics, "vegajet_ttft_seconds");
      const tpot = avgFromHistogram(metrics, "vegajet_tpot_seconds");
      cards.push(card("Requests", fmt(requests), "finished since start"));
      cards.push(card("Generated tokens", fmt(generated), "all requests"));
      cards.push(card("Active / queued", fmt(active) + " / " + fmt(queue), "generations right now"));
      cards.push(card("TTFT", ttft === null ? "—" : fmt(ttft * 1000, 1) + " ms", "mean time to first token"));
      cards.push(card("TPOT", tpot === null ? "—" : fmt(tpot * 1000, 1) + " ms", "mean time per output token"));
      const accept = scalar(metrics, "vegajet_spec_acceptance_ratio");
      if (accept !== null) cards.push(card("Spec acceptance", fmt(accept * 100, 1) + "%", "accepted / drafted"));
    } else {
      cards.push(card("In flight", fmt(health.in_flight), "queue limit " + fmt(health.max_queue)));
    }
    healthBox.replaceChildren(...cards);

    tableRows($("rig-model").tBodies[0], [
      ["Status", health.status],
      ["Model id", (modelEntry && modelEntry.id) || health.model || "—"],
      ["Context length", modelEntry && modelEntry.context_length ? fmt(modelEntry.context_length) : "not reported"],
      ["Owner", (modelEntry && modelEntry.owned_by) || "—"],
      ["In flight / max queue", fmt(health.in_flight) + " / " + fmt(health.max_queue)],
    ]);

    const gpus = new Map();
    let sawRas = false;
    if (metrics) {
      for (const s of metrics.series) {
        if (!s.name.startsWith("vegajet_gpu_")) continue;
        const cardId = s.labels.card === undefined ? "?" : s.labels.card;
        if (!gpus.has(cardId)) gpus.set(cardId, { rasSet: false });
        const gpu = gpus.get(cardId);
        if (s.name === "vegajet_gpu_temperature_celsius") gpu[s.labels.sensor] = s.value;
        else if (s.name === "vegajet_gpu_power_watts") gpu.power = s.value;
        else if (s.name === "vegajet_gpu_ras_errors_total") {
          gpu.rasSet = true;
          sawRas = true;
          gpu[s.labels.type] = (gpu[s.labels.type] || 0) + s.value;
        }
      }
    }
    const gpuRows = [];
    if (inventoryCards.length) {
      inventoryCards.forEach((entry, index) => {
        const telemetry = gpus.get(String(index)) || {};
        gpuRows.push([
          "card " + index,
          entry.family || "unknown",
          typeof entry.vram_bytes === "number" ? fmt(entry.vram_bytes / 1073741824, 1) : "—",
          fmt(entry.cu),
          fmt(telemetry.edge, 1),
          fmt(telemetry.power, 1),
          telemetry.rasSet ? fmt(telemetry.ue || 0) + " / " + fmt(telemetry.ce || 0) : "—",
        ]);
      });
    } else {
      for (const [cardId, gpu] of gpus) {
        gpuRows.push([
          "card " + cardId,
          "—",
          "—",
          "—",
          fmt(gpu.edge, 1),
          fmt(gpu.power, 1),
          gpu.rasSet ? fmt(gpu.ue || 0) + " / " + fmt(gpu.ce || 0) : "—",
        ]);
      }
    }
    tableRows($("rig-gpus").tBodies[0], gpuRows.length ? gpuRows : [["no cards reported", "—", "—", "—", "—", "—", "—"]]);
    if (!sawRas && (gpuRows.length || inventoryCards.length)) $("rig-hw-note").textContent += " ECC counters are reported only with RAS telemetry.";
    if (inventory && Array.isArray(inventory.warnings) && inventory.warnings.length) {
      $("rig-hw-note").textContent += " " + inventory.warnings.join(" · ");
    }

    const engineRows = [];
    if (metrics) {
      const listed = [
        ["vegajet_requests_total", "Requests finished"],
        ["vegajet_requests_failed_total", "Requests failed"],
        ["vegajet_requests_cancelled_total", "Requests cancelled"],
        ["vegajet_prompt_tokens_total", "Prompt tokens"],
        ["vegajet_generated_tokens_total", "Generated tokens"],
        ["vegajet_active_requests", "Active requests"],
        ["vegajet_queue_depth", "Queue depth"],
        ["vegajet_prefix_cache_hit_ratio", "Prefix-cache hit ratio"],
        ["vegajet_moe_lru_hit_ratio", "MoE LRU hit ratio"],
        ["vegajet_spec_acceptance_ratio", "Spec acceptance ratio"],
        ["vegajet_http_requests_total", "HTTP requests"],
        ["vegajet_http_errors_total", "HTTP generation errors"],
      ];
      for (const [name, label] of listed) {
        const value = scalar(metrics, name);
        if (value !== null) engineRows.push([label, name.includes("ratio") ? fmt(value * 100, 1) + "%" : fmt(value)]);
      }
    }
    tableRows($("rig-engine").tBodies[0], engineRows.length ? engineRows : [["no engine counters", "start the server with metrics enabled"]]);
  }

  // ---------------------------------------------------------------- Advisor / Plan

  async function modelFacts() {
    const health = await requestJson(ROUTES.health);
    const models = await requestJson(ROUTES.models);
    const entry = models && models.data && models.data[0] ? models.data[0] : null;
    return { health: health, entry: entry };
  }

  async function loadAdvisor() {
    try {
      const facts = await modelFacts();
      tableRows($("advisor-model").tBodies[0], [
        ["Model id", facts.entry ? facts.entry.id : facts.health.model],
        ["Context length", facts.entry && facts.entry.context_length ? fmt(facts.entry.context_length) : "not reported"],
        ["Owner", facts.entry ? facts.entry.owned_by : "—"],
        ["Status", facts.health.status],
      ]);
    } catch (err) {
      tableRows($("advisor-model").tBodies[0], [["Unavailable", err.message]]);
    }
    await rankCatalog();
  }

  // GET /vj/v1/advisor: the node ranks its built-in reference catalog with the CPU planner. Fits first, then the
  // entries the solver refuses with the reason, so the table never shows invented numbers. `goal` (optional)
  // narrows the node's ranking to model ids or family names that contain it.
  async function rankCatalog() {
    const cardsInput = $("advisor-cards");
    const ctxInput = $("advisor-ctx");
    const goalInput = $("advisor-goal");
    const cards = (cardsInput && cardsInput.value.trim()) || "mi50-32:3";
    const ctx = (ctxInput && ctxInput.value.trim()) || "8192";
    const goal = (goalInput && goalInput.value.trim()) || "";
    setText("advisor-error", "");
    const params = { cards: cards, ctx: ctx };
    if (goal) params.goal = goal;
    const query = "?" + new URLSearchParams(params).toString();
    try {
      const ranked = await requestJson(ROUTES.advisor + query);
      const entries = ranked.entries || [];
      const body = $("advisor-rank").tBodies[0];
      body.replaceChildren();
      const heads = Array.from($("advisor-rank").tHead.rows[0].cells).map((th) => th.textContent.trim());
      const cells = (values) =>
        values.map((value, index) => {
          const td = el("td", { text: value });
          td.setAttribute("data-label", heads[index] || "");
          return td;
        });
      for (const entry of entries) {
        const tr = el("tr", null, cells([
          entry.fits ? String(entry.rank) : "—",
          entry.family || entry.id,
          entry.fits ? entry.quant || "—" : "no plan",
          entry.fits ? fmt(entry.vram_gb, 2) : "—",
          entry.fits ? fmt(entry.offload_gb, 2) : "—",
          entry.fits ? fmt(entry.tok_s, 1) : "—",
          entry.fits ? fmt((entry.quality || 0) * 100, 1) + "%" : "—",
          entry.why || "",
        ]));
        const action = el("td", { "data-label": heads[8] || "Action" });
        if (entry.fits) {
          const button = el("button", { type: "button", class: "btn btn-small" }, ["Download " + entry.id]);
          button.setAttribute("aria-label", "Download " + (entry.family || entry.id) + " (job action pull)");
          button.addEventListener("click", () => startDownload(entry, cards));
          action.append(button);
        } else {
          action.textContent = "no plan on this rig";
        }
        tr.append(action);
        body.append(tr);
      }
      if (!entries.length) body.append(el("tr", null, cells(["—", "no catalog entries", "—", "—", "—", "—", "—", "the node returned an empty catalog", "—"])));
      const fits = entries.filter((entry) => entry.fits).length;
      setText("advisor-note",
        ranked.recommended ? "Recommended: " + ranked.recommended : "No catalog entry fits this rig");
      setText("advisor-detail",
        fits + " of " + entries.length + " entries fit " + (ranked.hardware ? ranked.hardware.cards : cards) +
        " at " + fmt(ranked.context) + " ctx" + (goal ? ", goal \"" + goal + "\"" : "") +
        " · " + (ranked.source || "reference catalog") + " · estimates only, nothing measured");
    } catch (err) {
      tableRows($("advisor-rank").tBodies[0], [["—", "Unavailable", "—", "—", "—", "—", "—", err.message, "—"]]);
      setText("advisor-note", "The node did not rank a catalog.");
      setText("advisor-detail", err.message);
      setText("advisor-error", err.message);
    }
  }

  // ---------------------------------------------------------------- Advisor downloads (B5 step 6)

  function jobActive(job) {
    return job.state === "queued" || job.state === "downloading" || job.state === "running";
  }

  function jobDone(job) {
    return job.state === "served" || job.state === "completed";
  }

  function progressText(job) {
    if (typeof job.progress === "number") return Math.round(job.progress * 100) + "%";
    if (job.state === "served") return "100% — served";
    if (job.state === "completed") return "100%";
    if (job.state === "queued") return "0%";
    return "—";
  }

  function renderJobs() {
    const body = $("advisor-jobs").tBodies[0];
    body.replaceChildren();
    const heads = Array.from($("advisor-jobs").tHead.rows[0].cells).map((th) => th.textContent.trim());
    if (!state.jobs.length) {
      const tr = el("tr", null, [el("td", { colspan: "4", text: "No downloads started yet." })]);
      body.append(tr);
      return;
    }
    for (const job of state.jobs) {
      const label = job.detail || job.model;
      const stateCell = el("td", { text: job.state || job.stateKey });
      const className = jobDone(job) ? "job-done" : job.state === "failed" ? "job-failed" : "job-active";
      stateCell.className = className;
      const tr = el("tr", null, [
        el("td", { text: job.model }),
        stateCell,
        el("td", { text: progressText(job) }),
        el("td", { text: label }),
      ]);
      Array.from(tr.cells).forEach((td, index) => td.setAttribute("data-label", heads[index] || ""));
      body.append(tr);
    }
  }

  // POST /vj/v1/advisor/jobs {action: pull, model_id}, then GET /vj/v1/advisor/jobs/<id> until the node's
  // terminal state ("served" is the download's success). Progress is read only: the job row never blocks the page.
  async function startDownload(entry, cards) {
    setText("advisor-error", "");
    const record = { model: entry.id, stateKey: "queued", state: "queuing", detail: "Starting…" };
    state.jobs.unshift(record);
    renderJobs();
    try {
      const created = await requestJson(ROUTES.advisorJobs, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "pull", model_id: entry.id, cards: cards }),
      });
      record.id = created.id || "";
      record.stateKey = created.status || "queued";
      record.state = record.stateKey;
      setText("advisor-jobs-note", "Job " + (record.id || "(no id)") + " for " + entry.id + ": " + record.state);
      renderJobs();
      if (record.id) pollJob(record);
    } catch (err) {
      record.state = "failed";
      record.detail = err.message;
      setText("advisor-error", "Download " + entry.id + ": " + err.message);
      renderJobs();
    }
  }

  async function pollJob(record) {
    try {
      const job = await requestJson(ROUTES.advisorJobs + "/" + encodeURIComponent(record.id));
      record.stateKey = job.status || record.stateKey;
      record.state = job.state || record.stateKey;
      record.progress = typeof job.progress === "number" ? job.progress : undefined;
      record.detail = jobDetail(job);
      renderJobs();
      if (jobActive(job)) {
        state.jobTimers.set(record.id, setTimeout(() => pollJob(record), 1000));
      } else {
        state.jobTimers.delete(record.id);
        setText("advisor-jobs-note", record.model + ": " + record.state);
      }
    } catch (err) {
      state.jobTimers.delete(record.id);
      record.state = "failed";
      record.detail = err.message;
      renderJobs();
      setText("advisor-error", "Job " + record.id + ": " + err.message);
    }
  }

  function jobDetail(job) {
    const result = job.result;
    if (!result || typeof result !== "object") return job.status || "";
    if (typeof result.error === "string") {
      return result.cli ? result.error + " (run `" + result.cli + "`)" : result.error;
    }
    const notes = [];
    if (result.simulated) notes.push("mock node: no file was written");
    if (result.dest) notes.push("destination " + result.dest);
    if (typeof result.bytes === "number" && result.bytes > 0) notes.push(fmt(result.bytes) + " bytes");
    if (result.verified) notes.push("SHA-256 verified");
    return notes.join(" · ") || job.status || "";
  }

  function planFacts(plan) {
    const p = plan.plan || {};
    const pred = p.prediction || {};
    const facts = plan.model_facts || {};
    const placement = plan.placement || {};
    const percent = (v) => (typeof v === "number" ? fmt(v * 100, 1) + "%" : "—");
    return [
      ["Model", plan.model || state.lastModel || "—"],
      ["Cards", plan.cards || "—"],
      ["Layers / experts", facts.layers === undefined ? "—" : fmt(facts.layers) + " / " + fmt(facts.experts || 0)],
      ["Parameters (B)", facts.total_billion === undefined ? "—" : fmt(facts.total_billion, 3)],
      ["Quant", pred.quant || "—"],
      ["Weights (GB)", pred.size === undefined ? "—" : fmt(pred.size, 2)],
      ["VRAM used (GB)", pred.vram_used === undefined ? "—" : fmt(pred.vram_used, 2)],
      ["Predicted tok/s", pred.tok_s === undefined ? "—" : fmt(pred.tok_s, 1)],
      ["Quality / speed", percent(pred.quality) + " / " + percent(pred.speed)],
      ["Placement fits", placement.fits === undefined ? "—" : placement.fits ? "yes" : "no — " + (placement.error || "does not fit")],
      ["Host offload (GiB)", placement.ram_bytes === undefined ? "—" : fmt(placement.ram_bytes / 1073741824, 2)],
      ["Context / KV", placement.context === undefined ? "—" : fmt(placement.context) + " / " + (placement.kv_type || "—")],
      ["Planner verdict", p.message || (p.meets_estimated_targets ? "meets the estimated targets" : "no plan")],
    ].concat(plan.placement_error ? [["Placement refused", plan.placement_error]] : []);
  }

  function sliderValue() {
    return Math.pow(2, state.ctxExponent);
  }

  function syncSliderControls() {
    const slider = $("plan-slider");
    const value = sliderValue();
    slider.value = String(state.ctxExponent - 11);
    slider.setAttribute("aria-valuetext", fmt(value) + " tokens");
    setText("plan-slider-value", fmt(value));
  }

  function setSliderStep(step) {
    state.ctxExponent = 11 + Math.min(SLIDER_STEPS, Math.max(0, step));
    syncSliderControls();
  }

  function planCardBars(plan) {
    const host = $("plan-bars");
    host.replaceChildren();
    const cards = (plan.placement && plan.placement.cards) || [];
    const parts = ["weights", "kv", "activations", "workspace", "reserve"];
    for (const c of cards) {
      const total = Math.max(1, Number(c.total) || 0);
      const track = el("div", { class: "plan-bar-track" });
      for (const part of parts) {
        const share = Math.max(0, Number(c[part]) || 0);
        if (!share) continue;
        const seg = el("span", { class: "plan-bar-seg seg-" + part });
        seg.style.width = ((share / total) * 100).toFixed(2) + "%";
        seg.title = part + ": " + fmt(share) + " bytes";
        track.append(seg);
      }
      host.append(el("div", { class: "plan-bar" }, [
        el("span", { class: "plan-bar-label", text: "rank " + c.rank }),
        track,
      ]));
    }
  }

  // issue: false for the debounced slider (the reply of an older request wins only if newer ones have not been
  // issued; the sequence number decides).
  async function loadPlan(issue) {
    const mine = issue === false ? state.planSeq : ++state.planSeq;
    setText("plan-error", "");
    const input = $("plan-cards");
    const cards = (input && input.value.trim()) || "mi50-32:3";
    const ctx = String(sliderValue());
    // POST /vj/v1/plan carries the slider values; a node without that route (405/501) still answers the GET form.
    const post = {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cards: cards, context: Number(ctx) }),
    };
    try {
      let plan;
      try {
        plan = await requestJson(ROUTES.plan, post);
      } catch (err) {
        if (err.status !== 405 && err.status !== 501) throw err;
        plan = await requestJson(ROUTES.plan + "?" + new URLSearchParams({ cards: cards, ctx: ctx }).toString());
      }
      if (mine < state.planShown) return;  // a newer request already rendered
      state.planShown = mine;
      tableRows($("plan-facts").tBodies[0], planFacts(plan));
      const rows = ((plan.placement && plan.placement.cards) || []).map((c) => [
        "rank " + c.rank, fmt(c.weights), fmt(c.kv), fmt(c.activations), fmt(c.workspace), fmt(c.reserve), fmt(c.total),
      ]);
      tableRows($("plan-cards-table").tBodies[0], rows.length ? rows : [["no placement", "—", "—", "—", "—", "—", "—"]]);
      planCardBars(plan);
      setText("plan-note", (plan.warnings || []).join(" · "));
    } catch (err) {
      if (mine < state.planShown) return;
      state.planShown = mine;
      tableRows($("plan-facts").tBodies[0], [["Unavailable", err.message]]);
      tableRows($("plan-cards-table").tBodies[0], [["no placement", "—", "—", "—", "—", "—", "—"]]);
      $("plan-bars").replaceChildren();
      setText("plan-note", "");
      setText("plan-error", err.message);
    }
  }

  // ---------------------------------------------------------------- Chat

  function addMessage(role, text) {
    const empty = $("chat-empty");
    if (empty) empty.remove();
    const body = el("div", { class: "msg-body", text: text || "" });
    const node = el("div", { class: "msg msg-" + role }, [
      el("div", { class: "msg-role", text: role === "user" ? "You" : "VegaJet" }),
      body,
    ]);
    $("chat-log").append(node);
    scrollChat();
    return { node: node, body: body };
  }

  function scrollChat() {
    const log = $("chat-log");
    log.scrollTop = log.scrollHeight;
  }

  function addToolDetails(node, calls) {
    let details = node.querySelector("details.tool-calls");
    if (!details) {
      details = el("details", { class: "tool-calls" }, [
        el("summary", { text: "Tool calls" }),
        el("pre"),
      ]);
      node.append(details);
    }
    details.querySelector("pre").textContent = JSON.stringify(calls, null, 2);
  }

  function handleSseData(payload, view, tools, stats) {
    if (payload === "[DONE]") return true;
    let event;
    try {
      event = JSON.parse(payload);
    } catch (err) {
      return false;
    }
    if (event.usage && typeof event.usage.completion_tokens === "number") {
      stats.completion = event.usage.completion_tokens;
      stats.prompt = event.usage.prompt_tokens;
      return false;
    }
    const choice = event.choices && event.choices[0];
    if (!choice) return false;
    const delta = choice.delta || {};
    if (delta.reasoning_content) {
      stats.reasoning += delta.reasoning_content;
      view.body.textContent = (stats.content ? stats.content + "\n\n" : "") + stats.reasoning;
    }
    if (delta.content) {
      stats.content += delta.content;
      if (stats.promptAt === 0) stats.promptAt = performance.now();
      view.body.textContent = stats.content + (stats.reasoning ? "\n\n" + stats.reasoning : "");
      scrollChat();
    }
    if (Array.isArray(delta.tool_calls)) {
      for (const part of delta.tool_calls) {
        const index = part.index === undefined ? 0 : part.index;
        if (!tools[index]) tools[index] = { id: "", type: "function", function: { name: "", arguments: "" } };
        const target = tools[index];
        if (part.id) target.id = part.id;
        if (part.type) target.type = part.type;
        if (part.function) {
          if (part.function.name) target.function.name += part.function.name;
          if (part.function.arguments) target.function.arguments += part.function.arguments;
        }
      }
      addToolDetails(view.node, tools.filter(Boolean));
      scrollChat();
    }
    if (choice.finish_reason) stats.finish = choice.finish_reason;
    return false;
  }

  async function sendChat(ev) {
    ev.preventDefault();
    const prompt = $("chat-prompt").value.trim();
    if (!prompt || state.controller) return;
    $("chat-error").textContent = "";
    $("chat-prompt").value = "";

    state.messages.push({ role: "user", content: prompt });
    addMessage("user", prompt);
    const view = addMessage("assistant", "");
    view.body.textContent = "…";

    const stats = { content: "", reasoning: "", promptAt: 0, firstAt: 0, completion: null, prompt: null, finish: "" };
    const tools = [];
    const controller = new AbortController();
    state.controller = controller;
    $("chat-send").disabled = true;
    $("chat-stop").disabled = false;
    $("chat-stats").textContent = "Waiting for the first token …";
    const started = performance.now();

    const payload = {
      messages: state.messages.slice(),
      stream: $("chat-stream").checked,
      max_tokens: Number($("chat-max-tokens").value) || 256,
    };
    const model = $("chat-model").value.trim();
    if (model) payload.model = model;
    if (payload.stream) payload.stream_options = { include_usage: true };

    try {
      const res = await request(ROUTES.chat, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      const ctype = res.headers.get("Content-Type") || "";
      if (!ctype.includes("text/event-stream")) {
        const data = await res.json();
        const text = data.choices && data.choices[0] && data.choices[0].message
          ? data.choices[0].message.content || "" : "";
        stats.content = text;
        view.body.textContent = text;
        if (data.usage) {
          stats.completion = data.usage.completion_tokens;
          stats.prompt = data.usage.prompt_tokens;
        }
        if (data.choices && data.choices[0]) stats.finish = data.choices[0].finish_reason || "";
      } else {
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let done = false;
        while (!done) {
          const chunk = await reader.read();
          if (chunk.done) break;
          buffer += decoder.decode(chunk.value, { stream: true }).replace(/\r\n/g, "\n");
          let split;
          while ((split = buffer.indexOf("\n\n")) >= 0) {
            const block = buffer.slice(0, split);
            buffer = buffer.slice(split + 2);
            const lines = block.split("\n").filter((line) => line.startsWith("data:"));
            if (!lines.length) continue;
            const data = lines.map((line) => line.slice(5).trimStart()).join("\n");
            if (stats.firstAt === 0 && data && data !== "[DONE]") {
              stats.firstAt = performance.now();
              $("chat-stats").textContent = "First token in " + Math.round(stats.firstAt - started) + " ms";
            }
            done = handleSseData(data, view, tools, stats);
            if (done) break;
          }
        }
      }

      if (!stats.content && !stats.reasoning && !tools.length) view.body.textContent = "(empty reply)";
      state.messages.push({ role: "assistant", content: stats.content });

      const parts = [];
      if (stats.firstAt) parts.push("TTFT " + Math.round(stats.firstAt - started) + " ms");
      const elapsed = (performance.now() - started) / 1000;
      if (stats.completion !== null) {
        parts.push(stats.completion + " completion tokens");
        if (elapsed > 0) parts.push(fmt(stats.completion / elapsed, 1) + " tok/s");
        if (stats.prompt !== null) parts.push(stats.prompt + " prompt tokens");
      } else if (stats.content) {
        parts.push(fmt(stats.content.length / elapsed, 0) + " chars/s");
      }
      if (stats.finish) parts.push("finish: " + stats.finish);
      $("chat-stats").textContent = parts.join(" · ") || "done";
    } catch (err) {
      if (err.name === "AbortError") {
        $("chat-stats").textContent = "Stopped";
        if (!stats.content) view.body.textContent = "(stopped)";
        if (stats.content) state.messages.push({ role: "assistant", content: stats.content });
      } else {
        $("chat-error").textContent = err.message;
        $("chat-stats").textContent = "Failed";
        if (!stats.content) view.body.textContent = "(no reply)";
      }
    } finally {
      state.controller = null;
      $("chat-send").disabled = false;
      $("chat-stop").disabled = true;
    }
  }

  // ---------------------------------------------------------------- API

  function snippets() {
    const base = currentBase();
    const model = $("chat-model").value.trim() || state.lastModel || "MODEL";
    return {
      "snippet-chat":
        "curl " + base + ROUTES.chat + " \\\n" +
        "  -H 'Content-Type: application/json' \\\n" +
        "  -H 'Authorization: Bearer YOUR_KEY' \\\n" +
        "  -d '{\"model\":\"" + model + "\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"max_tokens\":128}'",
      "snippet-stream":
        "curl -N " + base + ROUTES.chat + " \\\n" +
        "  -H 'Content-Type: application/json' \\\n" +
        "  -d '{\"model\":\"" + model + "\",\"messages\":[{\"role\":\"user\",\"content\":\"Count to five\"}],\"stream\":true}'",
      "snippet-meta":
        "curl " + base + ROUTES.health + "\n" +
        "curl " + base + ROUTES.models + "\n" +
        "curl " + base + ROUTES.metrics,
      "snippet-messages":
        "curl " + base + ROUTES.messages + " \\\n" +
        "  -H 'Content-Type: application/json' \\\n" +
        "  -d '{\"model\":\"" + model + "\",\"max_tokens\":128,\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}'",
      "snippet-python":
        "from openai import OpenAI\n\n" +
        "client = OpenAI(base_url=\"" + base + "/" + API_ROOT + "\", api_key=\"YOUR_KEY\")\n" +
        "for chunk in client.chat.completions.create(\n" +
        "    model=\"" + model + "\",\n" +
        "    messages=[{\"role\": \"user\", \"content\": \"Hello\"}],\n" +
        "    stream=True,\n" +
        "):\n" +
        "    print(chunk.choices[0].delta.content or \"\", end=\"\", flush=True)",
    };
  }

  async function loadApi() {
    const box = $("api-facts");
    setText("api-error", "");
    try {
      const facts = await modelFacts();
      const entry = facts.entry || {};
      box.replaceChildren(
        card("Base URL", currentBase(), "", true),
        card("Model", entry.id || facts.health.model || "—"),
        card("Context", entry.context_length ? fmt(entry.context_length) : "—")
      );
      if (!$("chat-model").value && entry.id) $("chat-model").value = entry.id;
    } catch (err) {
      box.replaceChildren(card("Node", "unreachable", err.message));
      setText("api-error", err.message);
    }
    const text = snippets();
    for (const [id, value] of Object.entries(text)) setText(id, value);
  }

  async function copySnippet(button) {
    const node = $(button.dataset.copy);
    if (!node) return;
    const value = node.textContent;
    try {
      await navigator.clipboard.writeText(value);
    } catch (err) {
      const range = document.createRange();
      range.selectNodeContents(node);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      document.execCommand("copy");
      selection.removeAllRanges();
    }
    const label = button.textContent;
    button.textContent = "Copied";
    setTimeout(() => { button.textContent = label; }, 1200);
  }

  // ---------------------------------------------------------------- Logs

  async function loadLogs(reset) {
    setText("logs-error", "");
    if (reset) {
      state.logs.seq = 0;
      state.logs.lines = [];
    }
    const query = "?" + new URLSearchParams({ since: String(state.logs.seq), limit: "200" }).toString();
    try {
      const data = await requestJson(ROUTES.logs + query);
      const entries = data.entries || [];
      for (const entry of entries) {
        state.logs.lines.push((entry.ts || "") + "  " + String(entry.level || "").toUpperCase().padEnd(5) + "  " + (entry.message || ""));
      }
      if (state.logs.lines.length > 500) state.logs.lines = state.logs.lines.slice(-500);
      if (entries.length) state.logs.seq = data.next || state.logs.seq;
      $("logs-output").textContent = state.logs.lines.join("\n") || "(no log lines retained by the node)";
      const now = new Date();
      setText("logs-updated", "Updated " + now.toLocaleTimeString() + " · " + state.logs.lines.length + " lines · next seq " +
        state.logs.seq + (typeof data.retained === "number" ? " · ring holds " + data.retained : ""));
    } catch (err) {
      setText("logs-error", err.message);
    }
  }

  // ---------------------------------------------------------------- routing

  function clearTimer() {
    if (state.timer !== null) {
      clearInterval(state.timer);
      state.timer = null;
    }
  }

  function currentRoute() {
    const name = location.hash.replace(/^#/, "");
    return PAGES.includes(name) ? name : "rig";
  }

  function showRoute() {
    const route = currentRoute();
    for (const page of PAGES) {
      $("page-" + page).hidden = page !== route;
    }
    for (const link of document.querySelectorAll(".tabs a")) {
      if (link.dataset.route === route) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    clearTimer();
    cancelJobs();
    if (route === "rig") {
      loadRig(true);
      state.timer = setInterval(() => loadRig(false), 5000);
    } else if (route === "advisor") loadAdvisor();
    else if (route === "plan") loadPlan();
    else if (route === "chat") {
      if (!$("chat-model").value) probe();
    } else if (route === "api") loadApi();
    else if (route === "logs") {
      loadLogs(true);
      state.timer = setInterval(() => { if ($("logs-auto").checked) loadLogs(false); }, 5000);
    }
    $("main").focus({ preventScroll: true });
  }

  // ---------------------------------------------------------------- init

  function initTelemetry() {
    const drawer = $("telemetry");
    let timer, pending;
    async function poll() {
      if (pending || !drawer.open || document.hidden) return;
      const controller = new AbortController();
      pending = controller;
      try {
        const s = await requestJson("/v1/status", { signal: controller.signal, cache: "no-store" });
        if (controller.signal.aborted) return;
        setText("telemetry-state", `${s.pack_name} · TP ${s.tp_ranks} · ${s.in_flight} in flight · ` +
          `${fmt(s.total_requests)} requests · ${fmt(s.loop_guard_stops)} loop stops · up ${fmt(s.uptime_s)} s`);
        $("telemetry-rates").replaceChildren(
          card("Decode · tok/s", fmt(s.decode_tok_s), "Last generation"),
          card("Prefill · tok/s", fmt(s.prefill_tok_s)),
          card("MTP acceptance", fmt(s.mtp_accept_avg), "Tokens per verify"),
          card("Prefix hits", fmt(s.prefix_cache_hit_pct) + "%"),
          card("Engram LRU", fmt(s.engram_lru_hit_pct) + "%"),
          card("Context", fmt(s.active_ctx_tokens), "of " + (s.ctx_max ? fmt(s.ctx_max) : "—"))
        );
        tableRows($("telemetry-cards"), s.cards.map((g) => [g.bdf, fmt(g.temp_mem_c, 1),
          fmt(g.power_w, 1), fmt(g.sclk_mhz), fmt(g.mclk_mhz)]));
      } catch (err) {
        if (!controller.signal.aborted) {
          setText("telemetry-state", "Telemetry unavailable · " + err.message);
          $("telemetry-rates").replaceChildren();
          $("telemetry-cards").replaceChildren();
        }
      } finally {
        if (pending === controller) pending = null;
      }
    }
    function sync() {
      clearInterval(timer);
      if (pending) pending.abort();
      pending = null;
      if (drawer.open && !document.hidden) {
        poll();
        timer = setInterval(poll, 2000);
      }
    }
    drawer.addEventListener("toggle", sync);
    document.addEventListener("visibilitychange", sync);
    $("connect-form").addEventListener("submit", sync);
    sync();
  }

  function init() {
    loadSettings();
    initTelemetry();

    $("connect-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      saveSettings();
      showRoute();
    });

    $("rig-refresh").addEventListener("click", () => loadRig(true));
    $("api-refresh").addEventListener("click", loadApi);
    $("logs-refresh").addEventListener("click", () => loadLogs(true));
    $("plan-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      loadPlan();
    });
    // The slider re-plans on input, debounced (a key held down issues one request, not one per step).
    syncSliderControls();
    $("plan-slider").addEventListener("input", (ev) => {
      setSliderStep(Number(ev.target.value));
      if (state.planTimer !== null) clearTimeout(state.planTimer);
      state.planTimer = setTimeout(() => {
        state.planTimer = null;
        loadPlan();
      }, 150);
    });
    $("advisor-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      rankCatalog();
    });

    $("chat-form").addEventListener("submit", sendChat);
    $("chat-clear").addEventListener("click", () => {
      state.messages = [];
      $("chat-log").replaceChildren(el("p", { class: "chat-empty", id: "chat-empty", text: "No messages yet. Ask something below." }));
      $("chat-stats").textContent = "";
      $("chat-error").textContent = "";
    });
    $("chat-stop").addEventListener("click", () => {
      if (state.controller) state.controller.abort();
    });
    $("chat-prompt").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) {
        ev.preventDefault();
        $("chat-form").requestSubmit();
      }
    });

    for (const button of document.querySelectorAll("[data-copy]")) {
      button.addEventListener("click", () => copySnippet(button));
    }

    window.addEventListener("hashchange", showRoute);
    showRoute();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
