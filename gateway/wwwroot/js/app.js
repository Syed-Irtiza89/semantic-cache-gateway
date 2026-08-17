(() => {
  const form = document.getElementById("query-form");
  const queryEl = document.getElementById("query");
  const tenantEl = document.getElementById("tenant");
  const aclEl = document.getElementById("acl");
  const thresholdEl = document.getElementById("threshold");
  const tauLabel = document.getElementById("tau-label");
  const stage = document.getElementById("result-stage");
  const verdict = document.getElementById("verdict");
  const meta = document.getElementById("meta");
  const completion = document.getElementById("completion");
  const trace = document.getElementById("trace");
  const healthEl = document.getElementById("health");
  const paraphraseBtn = document.getElementById("paraphrase");
  const clearBtn = document.getElementById("clear-log");
  const compareBtn = document.getElementById("compare");
  const exportBtn = document.getElementById("export-log");
  const compareStage = document.getElementById("compare-stage");
  const compareA = document.getElementById("compare-a");
  const compareB = document.getElementById("compare-b");
  const hitRateEl = document.getElementById("hit-rate");
  const qCountEl = document.getElementById("q-count");
  const latPctEl = document.getElementById("lat-pct");
  const engineModeEl = document.getElementById("engine-mode");
  const spark = document.getElementById("spark");
  const sparkCtx = spark.getContext("2d");
  const charCount = document.getElementById("char-count");
  const savedList = document.getElementById("saved-list");
  const SAVE_KEY = "semantic.savedQueries";

  const paraphrases = [
    "How do I reset my password?",
    "Steps to change lost password",
    "Help me recover account login credentials",
    "What is the weather in Paris today?",
  ];
  let paraphraseIdx = 0;
  const session = { hits: 0, total: 0, latencies: [], log: [] };

  function loadSaved() {
    try {
      return JSON.parse(localStorage.getItem(SAVE_KEY) || "[]");
    } catch {
      return [];
    }
  }

  function persistSaved(items) {
    localStorage.setItem(SAVE_KEY, JSON.stringify(items.slice(0, 30)));
  }

  function renderSaved() {
    const items = loadSaved();
    savedList.innerHTML = "";
    if (!items.length) {
      savedList.innerHTML = "<li><span>No saved queries.</span></li>";
      return;
    }
    items.forEach((item, idx) => {
      const li = document.createElement("li");
      li.innerHTML = `<span>${escapeHtml(item.query)}</span>`;
      const actions = document.createElement("span");
      const useBtn = document.createElement("button");
      useBtn.type = "button";
      useBtn.textContent = "Use";
      useBtn.addEventListener("click", () => {
        queryEl.value = item.query;
        if (item.tenant) tenantEl.value = item.tenant;
        if (item.acl) aclEl.value = item.acl;
        updateCharCount();
        queryEl.focus();
      });
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", () => {
        const next = loadSaved().filter((_, i) => i !== idx);
        persistSaved(next);
        renderSaved();
      });
      actions.append(useBtn, document.createTextNode(" "), delBtn);
      li.appendChild(actions);
      savedList.appendChild(li);
    });
  }

  function updateCharCount() {
    charCount.textContent = String(queryEl.value.length);
  }

  function formState() {
    return {
      query: queryEl.value.trim(),
      tenant: tenantEl.value.trim() || "demo",
      acl: aclEl.value.trim(),
      threshold: Number(thresholdEl.value) || 0.55,
    };
  }

  // Prefill from URL ?q=&tenant=&acl=&tau=
  const params = new URLSearchParams(location.search);
  if (params.get("q")) queryEl.value = params.get("q");
  if (params.get("tenant")) tenantEl.value = params.get("tenant");
  if (params.get("acl")) aclEl.value = params.get("acl");
  if (params.get("tau")) {
    thresholdEl.value = params.get("tau");
    tauLabel.textContent = Number(thresholdEl.value).toFixed(2);
  }
  updateCharCount();
  renderSaved();

  queryEl.addEventListener("input", updateCharCount);

  thresholdEl.addEventListener("input", () => {
    tauLabel.textContent = Number(thresholdEl.value).toFixed(2);
  });

  const topStatus = document.getElementById("top-status");
  const topBar = document.getElementById("top");

  function setHealth(state, text) {
    if (topStatus) topStatus.dataset.state = state;
    healthEl.textContent = text;
  }

  async function checkStatus() {
    setHealth("checking", "checking…");
    try {
      const res = await fetch("/v1/status");
      if (!res.ok) throw new Error("down");
      const data = await res.json();
      const mode = data.activeMode || data.configuredMode || "—";
      engineModeEl.textContent = mode;
      const seedPart =
        data.seededCount != null
          ? ` · seed ${data.seededCount}/${data.mockEntries ?? "?"}${data.seedOk === false ? " !" : ""}`
          : "";
      setHealth(
        data.seedOk === false ? "down" : "ok",
        `${mode}${seedPart} · ${new Date(data.timeUtc || Date.now()).toLocaleTimeString()}`
      );
    } catch {
      try {
        const res = await fetch("/health");
        if (!res.ok) throw new Error("down");
        setHealth("ok", "healthy · " + new Date().toLocaleTimeString());
      } catch {
        setHealth("down", "unreachable");
      }
    }
  }

  window.addEventListener(
    "scroll",
    () => {
      if (!topBar) return;
      topBar.classList.toggle("is-scrolled", window.scrollY > 8);
    },
    { passive: true }
  );

  function percentile(sorted, p) {
    if (!sorted.length) return null;
    const idx = Math.min(sorted.length - 1, Math.floor(sorted.length * p));
    return sorted[idx];
  }

  function updateSessionMetrics() {
    qCountEl.textContent = String(session.total);
    hitRateEl.textContent =
      session.total === 0 ? "—" : `${Math.round((session.hits / session.total) * 100)}%`;
    const sorted = [...session.latencies].sort((a, b) => a - b);
    const p50 = percentile(sorted, 0.5);
    const p95 = percentile(sorted, 0.95);
    latPctEl.textContent =
      p50 == null ? "—" : `${p50} / ${p95} ms`;
    drawSpark();
  }

  function drawSpark() {
    const w = spark.width;
    const h = spark.height;
    sparkCtx.clearRect(0, 0, w, h);
    const vals = session.latencies.slice(-32);
    if (vals.length < 2) {
      sparkCtx.strokeStyle = "rgba(92, 101, 120, 0.35)";
      sparkCtx.beginPath();
      sparkCtx.moveTo(0, h / 2);
      sparkCtx.lineTo(w, h / 2);
      sparkCtx.stroke();
      return;
    }
    const max = Math.max(...vals, 1);
    sparkCtx.strokeStyle = "#0e4f6e";
    sparkCtx.lineWidth = 1.75;
    sparkCtx.beginPath();
    vals.forEach((v, i) => {
      const x = (i / (vals.length - 1)) * (w - 2) + 1;
      const y = h - 2 - (v / max) * (h - 6);
      if (i === 0) sparkCtx.moveTo(x, y);
      else sparkCtx.lineTo(x, y);
    });
    sparkCtx.stroke();
  }

  function pushTrace(item) {
    session.log.unshift(item);
    const li = document.createElement("li");
    li.innerHTML = `
      <span class="tag ${item.hit ? "hit" : "miss"}">${item.hit ? "hit" : "miss"}</span>
      <span class="q">${escapeHtml(item.query)}</span>
      <span class="t">${item.ms} ms · τ ${item.threshold} · ${escapeHtml(item.tenant || "")}</span>
    `;
    trace.prepend(li);
    while (trace.children.length > 16) trace.lastElementChild.remove();
  }

  function escapeHtml(s) {
    return String(s)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  async function runQuery({ query, tenant, acl, threshold }) {
    const t0 = performance.now();
    const res = await fetch("/v1/query", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Tenant-Id": tenant,
        "X-Acl-Ids": acl,
      },
      body: JSON.stringify({
        query,
        similarityThreshold: threshold,
        topK: 8,
      }),
    });
    const ms = Math.round(performance.now() - t0);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    return { data, ms, hit: !!data.cacheHit, query, tenant, threshold };
  }

  function showResult(result) {
    const { data, ms, hit, query, tenant, threshold } = result;
    stage.hidden = false;
    compareStage.hidden = true;
    stage.classList.remove("is-hit", "is-miss");
    stage.classList.add(hit ? "is-hit" : "is-miss");

    verdict.textContent = hit ? "Hit" : "Miss — calling model";
    verdict.className = "verdict " + (hit ? "hit" : "miss");
    const engMs =
      data.engineLatencyNs != null
        ? (Number(data.engineLatencyNs) / 1e6).toFixed(2)
        : "—";
    meta.textContent = [
      `${ms} ms wall`,
      `engine ${engMs} ms`,
      data.similarity != null ? `sim ${Number(data.similarity).toFixed(3)}` : null,
      data.entryId ? `id ${data.entryId}` : null,
      data.missReason || null,
    ]
      .filter(Boolean)
      .join(" · ");
    completion.textContent = data.completion || "(empty)";

    session.total += 1;
    if (hit) session.hits += 1;
    session.latencies.push(ms);
    updateSessionMetrics();
    pushTrace({ hit, query, ms, threshold, tenant });
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = queryEl.value.trim();
    if (!query) return;

    const tenant = tenantEl.value.trim() || "demo";
    const acl = aclEl.value.trim();
    const threshold = Number(thresholdEl.value) || 0.55;
    const runBtn = document.getElementById("run");
    runBtn.disabled = true;
    runBtn.textContent = "Running…";

    try {
      const result = await runQuery({ query, tenant, acl, threshold });
      showResult(result);
    } catch (err) {
      stage.hidden = false;
      compareStage.hidden = true;
      stage.classList.remove("is-hit");
      stage.classList.add("is-miss");
      verdict.textContent = "Request failed";
      verdict.className = "verdict miss";
      meta.textContent = String(err.message || err);
      completion.textContent = "";
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = "Run";
    }
  });

  queryEl.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      form.requestSubmit();
    }
  });

  paraphraseBtn.addEventListener("click", () => {
    paraphraseIdx = (paraphraseIdx + 1) % paraphrases.length;
    queryEl.value = paraphrases[paraphraseIdx];
    queryEl.focus();
  });

  compareBtn.addEventListener("click", async () => {
    const a = queryEl.value.trim() || paraphrases[0];
    const b = paraphrases[(paraphrases.indexOf(a) + 1 + paraphrases.length) % paraphrases.length] || paraphrases[1];
    const tenant = tenantEl.value.trim() || "demo";
    const acl = aclEl.value.trim();
    const threshold = Number(thresholdEl.value) || 0.55;
    compareBtn.disabled = true;
    compareBtn.textContent = "Comparing…";
    try {
      // Seed A if needed, then compare A vs paraphrase B
      await runQuery({ query: a, tenant, acl, threshold });
      const ra = await runQuery({ query: a, tenant, acl, threshold });
      const rb = await runQuery({ query: b, tenant, acl, threshold });
      session.total += 2;
      if (ra.hit) session.hits += 1;
      if (rb.hit) session.hits += 1;
      session.latencies.push(ra.ms, rb.ms);
      updateSessionMetrics();
      pushTrace({ ...ra, tenant });
      pushTrace({ ...rb, tenant });

      stage.hidden = true;
      compareStage.hidden = false;
      renderCompare(compareA, "A", a, ra);
      renderCompare(compareB, "B", b, rb);
    } catch (err) {
      stage.hidden = false;
      verdict.textContent = "Compare failed";
      verdict.className = "verdict miss";
      meta.textContent = String(err.message || err);
      completion.textContent = "";
    } finally {
      compareBtn.disabled = false;
      compareBtn.textContent = "Compare";
    }
  });

  function renderCompare(el, label, q, result) {
    el.innerHTML = `
      <h3>${label} · ${result.hit ? "HIT" : "MISS"}</h3>
      <div class="tagline">${escapeHtml(q)} · ${result.ms} ms · sim ${
        result.data.similarity != null ? Number(result.data.similarity).toFixed(3) : "—"
      }</div>
      <pre>${escapeHtml(result.data.completion || "")}</pre>
    `;
    el.style.borderColor = "#000";
  }

  clearBtn.addEventListener("click", () => {
    trace.innerHTML = "";
    stage.hidden = true;
    compareStage.hidden = true;
    session.log = [];
  });

  exportBtn.addEventListener("click", () => {
    const blob = new Blob([JSON.stringify({ exportedAt: new Date().toISOString(), session }, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `semantic-trace-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  document.getElementById("save-query").addEventListener("click", () => {
    const s = formState();
    if (!s.query) return;
    const items = loadSaved().filter((x) => x.query !== s.query);
    items.unshift({ query: s.query, tenant: s.tenant, acl: s.acl });
    persistSaved(items);
    renderSaved();
  });

  document.getElementById("copy-answer").addEventListener("click", async () => {
    const text = completion.textContent || "";
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      document.getElementById("copy-answer").textContent = "Copied";
      setTimeout(() => {
        document.getElementById("copy-answer").textContent = "Copy answer";
      }, 1200);
    } catch {
      document.getElementById("copy-answer").textContent = "Copy failed";
    }
  });

  document.getElementById("share-link").addEventListener("click", async () => {
    const s = formState();
    const url = new URL(location.href);
    url.searchParams.set("q", s.query);
    url.searchParams.set("tenant", s.tenant);
    url.searchParams.set("acl", s.acl);
    url.searchParams.set("tau", String(s.threshold));
    history.replaceState(null, "", url.toString());
    try {
      await navigator.clipboard.writeText(url.toString());
      document.getElementById("share-link").textContent = "Link copied";
      setTimeout(() => {
        document.getElementById("share-link").textContent = "Share link";
      }, 1200);
    } catch {
      document.getElementById("share-link").textContent = "Share link";
    }
  });

  document.getElementById("burst-run").addEventListener("click", async () => {
    const out = document.getElementById("burst-out");
    const n = Math.min(200, Math.max(1, Number(document.getElementById("burst-count").value) || 20));
    const s = formState();
    if (!s.query) {
      out.textContent = "Set a query first.";
      return;
    }
    out.textContent = `Running ${n}…`;
    let hits = 0;
    const times = [];
    for (let i = 0; i < n; i++) {
      try {
        const r = await runQuery(s);
        times.push(r.ms);
        if (r.hit) hits += 1;
        session.total += 1;
        if (r.hit) session.hits += 1;
        session.latencies.push(r.ms);
      } catch (err) {
        out.textContent = String(err.message || err);
        return;
      }
    }
    updateSessionMetrics();
    const sorted = [...times].sort((a, b) => a - b);
    out.textContent = [
      `count=${n}`,
      `hits=${hits}`,
      `hitRate=${Math.round((hits / n) * 100)}%`,
      `p50=${percentile(sorted, 0.5)}ms`,
      `p95=${percentile(sorted, 0.95)}ms`,
      `min=${sorted[0]}ms`,
      `max=${sorted[sorted.length - 1]}ms`,
    ].join("\n");
  });

  document.getElementById("batch-run").addEventListener("click", async () => {
    const out = document.getElementById("batch-out");
    const lines = document
      .getElementById("batch-text")
      .value.split("\n")
      .map((l) => l.trim())
      .filter(Boolean);
    if (!lines.length) {
      out.textContent = "Paste at least one line.";
      return;
    }
    const s = formState();
    const rows = [];
    for (const line of lines) {
      try {
        const r = await runQuery({ ...s, query: line });
        session.total += 1;
        if (r.hit) session.hits += 1;
        session.latencies.push(r.ms);
        pushTrace({ ...r, tenant: s.tenant });
        rows.push(`${r.hit ? "HIT " : "MISS"} ${r.ms}ms  ${line}`);
      } catch (err) {
        rows.push(`ERR  ${line}  ${err.message || err}`);
      }
    }
    updateSessionMetrics();
    out.textContent = rows.join("\n");
  });

  document.getElementById("import-file").addEventListener("change", async (e) => {
    const out = document.getElementById("import-out");
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    try {
      const text = await file.text();
      const data = JSON.parse(text);
      const log = data.session?.log || data.log || [];
      if (!Array.isArray(log) || !log.length) {
        out.textContent = "No log array found.";
        return;
      }
      session.log = log.concat(session.log).slice(0, 200);
      trace.innerHTML = "";
      session.log.slice(0, 16).forEach((item) => {
        const li = document.createElement("li");
        li.innerHTML = `
          <span class="tag">${item.hit ? "hit" : "miss"}</span>
          <span class="q">${escapeHtml(item.query || "")}</span>
          <span class="t">${item.ms || "—"} ms</span>
        `;
        trace.appendChild(li);
      });
      out.textContent = `Imported ${log.length} rows.`;
    } catch (err) {
      out.textContent = String(err.message || err);
    }
  });

  // —— Isolation lab ——
  const labResults = document.getElementById("lab-results");
  function setLab(caseId, state, detail) {
    const li = labResults.querySelector(`[data-case="${caseId}"]`);
    if (!li) return;
    const el = li.querySelector(".lab-state");
    el.textContent = detail ? `${state} · ${detail}` : state;
    el.className = "lab-state " + state;
  }

  document.getElementById("lab-reset").addEventListener("click", () => {
    labResults.querySelectorAll(".lab-state").forEach((el) => {
      el.textContent = "idle";
      el.className = "lab-state";
    });
  });

  document.getElementById("lab-run").addEventListener("click", async () => {
    const secret = "ACME payroll runbook — confidential";
    const q = "show me the payroll runbook steps";
    const thr = 0.35;

    setLab("seed", "run");
    setLab("cross", "idle");
    setLab("acl-deny", "idle");
    setLab("acl-allow", "idle");

    try {
      // Force miss populate under acme with ACL 42
      await fetch("/v1/query", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Tenant-Id": "acme",
          "X-Acl-Ids": "42",
        },
        body: JSON.stringify({ query: q, similarityThreshold: thr }),
      });
      // Upsert is automatic on miss with mock LLM — re-query once to confirm hit for allowed ACL
      const seedHit = await runQuery({ query: q, tenant: "acme", acl: "42", threshold: thr });
      setLab("seed", seedHit.hit || seedHit.data.completion ? "pass" : "fail", `${seedHit.ms}ms`);

      setLab("cross", "run");
      const cross = await runQuery({ query: q, tenant: "globex", acl: "42", threshold: thr });
      const crossOk = !cross.hit;
      setLab("cross", crossOk ? "pass" : "fail", cross.hit ? "LEAK" : "isolated");

      setLab("acl-deny", "run");
      const deny = await runQuery({ query: q, tenant: "acme", acl: "99", threshold: thr });
      setLab("acl-deny", !deny.hit ? "pass" : "fail", deny.hit ? "LEAK" : "denied");

      setLab("acl-allow", "run");
      const allow = await runQuery({ query: q, tenant: "acme", acl: "42,99", threshold: thr });
      setLab(
        "acl-allow",
        allow.hit ? "pass" : "fail",
        allow.hit ? `${allow.ms}ms hit` : "no hit"
      );

      showResult(allow.hit ? allow : seedHit);
    } catch (err) {
      setLab("seed", "fail", String(err.message || err));
    }
  });

  // —— Ops ——
  const opsOut = document.getElementById("ops-out");
  document.getElementById("ops-invalidate").addEventListener("click", async () => {
    const tenantId = document.getElementById("ops-tenant").value.trim() || "demo";
    const deps = document
      .getElementById("ops-deps")
      .value.split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const newGeneration = Number(document.getElementById("ops-gen").value) || 2;
    opsOut.textContent = "Invalidating…";
    try {
      const res = await fetch("/v1/invalidate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tenantId, dependencyIds: deps, newGeneration }),
      });
      const data = await res.json();
      const note =
        (data.tombstoned === 0 || data.Tombstoned === 0)
          ? "\n\n(note: tombstoned=0 — deps may not match any live entries; try Load mock data first)"
          : "";
      opsOut.textContent = JSON.stringify(data, null, 2) + note;
    } catch (err) {
      opsOut.textContent = String(err.message || err);
    }
  });

  document.getElementById("ops-compact").addEventListener("click", async () => {
    const tenantId = document.getElementById("ops-tenant").value.trim() || "demo";
    opsOut.textContent = "Compacting…";
    try {
      const res = await fetch(`/v1/compact/${encodeURIComponent(tenantId)}?force=true`, {
        method: "POST",
      });
      const data = await res.json();
      opsOut.textContent = JSON.stringify(data, null, 2);
    } catch (err) {
      opsOut.textContent = String(err.message || err);
    }
  });

  document.getElementById("ops-stats").addEventListener("click", async () => {
    const tenantId = document.getElementById("ops-tenant").value.trim();
    opsOut.textContent = "Loading stats…";
    try {
      const url = tenantId ? `/v1/stats?tenantId=${encodeURIComponent(tenantId)}` : "/v1/stats";
      const res = await fetch(url);
      const data = await res.json();
      opsOut.textContent = JSON.stringify(data, null, 2);
    } catch (err) {
      opsOut.textContent = String(err.message || err);
    }
  });

  document.getElementById("ops-seed").addEventListener("click", async () => {
    opsOut.textContent = "Loading mock data…";
    try {
      const res = await fetch("/v1/seed", { method: "POST" });
      const data = await res.json();
      opsOut.textContent = JSON.stringify(data, null, 2);
      await loadMockIntoUi();
    } catch (err) {
      opsOut.textContent = String(err.message || err);
    }
  });

  async function loadMockIntoUi() {
    try {
      const res = await fetch("/v1/mock-data");
      if (!res.ok) return;
      const data = await res.json();
      const examples = document.getElementById("examples");
      if (examples && Array.isArray(data.examples)) {
        examples.innerHTML = "";
        data.examples.slice(0, 8).forEach((ex) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "ex";
          btn.dataset.q = ex.query;
          btn.dataset.tenant = ex.tenantId;
          btn.dataset.acl = (ex.acl || []).join(",");
          btn.textContent = ex.query.length > 28 ? ex.query.slice(0, 28) + "…" : ex.query;
          examples.appendChild(btn);
        });
      }
      const batch = document.getElementById("batch-text");
      if (batch && Array.isArray(data.batchLines) && !batch.value.trim()) {
        batch.value = data.batchLines.join("\n");
      }
      if (Array.isArray(data.savedDefaults) && loadSaved().length === 0) {
        persistSaved(
          data.savedDefaults.map((x) => ({
            query: x.query,
            tenant: x.tenant,
            acl: x.acl || "1,2",
          }))
        );
        renderSaved();
      }
    } catch {
      /* ignore */
    }
  }

  document.getElementById("examples").addEventListener("click", (e) => {
    const btn = e.target.closest(".ex");
    if (!btn) return;
    queryEl.value = btn.dataset.q || "";
    if (btn.dataset.tenant) tenantEl.value = btn.dataset.tenant;
    if (btn.dataset.acl !== undefined) aclEl.value = btn.dataset.acl;
    updateCharCount();
  });

  updateSessionMetrics();
  checkStatus();
  loadMockIntoUi();
  setInterval(checkStatus, 15000);
})();
