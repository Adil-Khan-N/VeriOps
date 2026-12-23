(() => {
  "use strict";

  const state = {
    mode: "v3",
    activeChunks: [],
    lastQuerySent: false,
  };

  const TAB_META = {
    ask: ["Ask & Cite", "Grounded RAG Q&A with clickable citations, routing diagnostics, and CoVe verification."],
    workspaces: ["Workspaces", "Switch or sync any local repo or Markdown docs folder with SHA-256 incremental indexing."],
    repo: ["Repo & Sandbox", "Path-hardened repo search, line viewer, Git history, and HITL-gated Docker sandbox."],
    traces: ["Traces", "Inspect real request spans, cache hits, abstentions, and local-vs-cloud routing."],
    evals: ["Benchmarks & CI", "Live v1–v4 comparison scoreboard validated with evals/ci_gate.py thresholds."],
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  async function api(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  // --- Navigation ---
  $$(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      $$(".nav-btn").forEach((b) => b.classList.toggle("active", b === btn));
      $$(".tab").forEach((s) => s.classList.toggle("active", s.id === `tab-${tab}`));
      const [title, sub] = TAB_META[tab];
      $("#page-title").textContent = title;
      $("#page-subtitle").textContent = sub;
      if (tab === "workspaces") loadWorkspaces();
      if (tab === "repo") loadCommits();
      if (tab === "traces") loadTraces();
      if (tab === "evals") loadEvals();
    });
  });

  // --- Health ---
  async function loadHealth() {
    try {
      const h = await api("/api/health");
      $("#keys-status").textContent = `Gemini keys: ${h.api_keys_configured}`;
      $("#ws-status").textContent = `WS: ${h.active_workspace.split(/[\\/]/).pop()}`;
      $("#active-model-pill").textContent = `${h.local_model} | ${h.fast_model}`;
      const dot = $("#ollama-dot");
      if (h.ollama.reachable) {
        dot.className = "dot ok";
        $("#ollama-status").textContent = `Ollama online (${h.ollama.models.length})`;
      } else {
        dot.className = "dot err";
        $("#ollama-status").textContent = "Ollama offline (cloud fallback)";
      }
    } catch (err) {
      $("#ollama-dot").className = "dot err";
      $("#ollama-status").textContent = "API unreachable";
    }
  }

  // --- Mode & slider controls ---
  $$(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      $$(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });
  $("#min-score").addEventListener("input", (e) => {
    $("#min-score-val").textContent = Number(e.target.value).toFixed(2);
  });

  $$(".prompt-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      $("#ask-input").value = chip.textContent;
      $("#ask-form").requestSubmit();
    });
  });

  // --- Evidence Drawer ---
  function renderEvidence(chunks, citedIndices = new Set()) {
    state.activeChunks = chunks || [];
    const list = $("#evidence-list");
    list.innerHTML = "";
    $("#evidence-count").textContent = `${state.activeChunks.length} chunk${state.activeChunks.length === 1 ? "" : "s"}`;
    if (!state.activeChunks.length) {
      list.appendChild(el("p", "muted", "No chunks retrieved."));
      return;
    }
    state.activeChunks.forEach((chunk) => {
      const card = el("div", "evidence-card");
      card.dataset.index = String(chunk.index);
      const head = el("div", "evidence-head");
      head.appendChild(
        el("strong", "", `[${chunk.index}] ${chunk.doc_id}`)
      );
      const right = el("div", "");
      if (citedIndices.has(chunk.index)) {
        right.appendChild(el("span", "badge blue", "cited"));
      }
      right.appendChild(el("span", "badge", `score ${Number(chunk.score).toFixed(3)}`));
      head.appendChild(right);
      card.appendChild(head);
      card.appendChild(el("div", "muted", chunk.chunk_id));
      card.appendChild(el("div", "evidence-body", chunk.text));
      list.appendChild(card);
    });
  }

  function highlightEvidence(index) {
    $$(".evidence-card").forEach((card) => {
      const match = Number(card.dataset.index) === index;
      card.classList.toggle("highlight", match);
      if (match) card.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  }

  // --- Ask & Cite ---
  function appendMessage(role, contentNode) {
    const box = $("#messages");
    if (!state.lastQuerySent) {
      box.innerHTML = "";
      state.lastQuerySent = true;
    }
    const wrap = el("div", `msg ${role}`);
    wrap.appendChild(contentNode);
    box.appendChild(wrap);
    box.scrollTop = box.scrollHeight;
    return wrap;
  }

  function buildAssistantNode(data) {
    const frag = document.createDocumentFragment();
    const text = el("div", "msg-text", data.answer);
    frag.appendChild(text);

    const meta = el("div", "msg-meta");
    if (data.abstained) {
      meta.appendChild(el("span", "badge amber", `ABSTAINED: ${data.abstain_reason || "insufficient evidence"}`));
    } else {
      data.citations.forEach((c) => {
        const btn = el("button", "cite-btn", `[${c.index}] ${c.doc_id}`);
        btn.type = "button";
        btn.addEventListener("click", () => highlightEvidence(c.index));
        meta.appendChild(btn);
      });
    }

    const r = data.routing || {};
    meta.appendChild(el("span", "badge blue", data.mode));
    if (r.intent) meta.appendChild(el("span", "badge", `intent=${r.intent}`));
    if (r.final_tier) {
      meta.appendChild(
        el("span", r.final_tier === "local" ? "badge green" : "badge", `tier=${r.final_tier}${r.escalated ? " (escalated)" : ""}`)
      );
    }
    if (r.model) meta.appendChild(el("span", "badge", r.model));
    if (r.cached) meta.appendChild(el("span", "badge green", "cache hit"));
    meta.appendChild(el("span", "badge", `${r.latency_ms ?? 0} ms`));
    meta.appendChild(el("span", "badge", `${r.tokens ?? 0} tok`));

    const redactionTotal = Object.values(data.redactions || {}).reduce((a, b) => a + b, 0);
    if (redactionTotal > 0) meta.appendChild(el("span", "badge amber", `PII redacted: ${redactionTotal}`));
    if (data.security_warnings && data.security_warnings.length) {
      meta.appendChild(el("span", "badge red", `warnings: ${data.security_warnings.join(", ")}`));
    }
    frag.appendChild(meta);

    if (data.cove) {
      const box = el("div", "cove-box");
      box.appendChild(
        el(
          "strong",
          data.cove.passed ? "green" : "red",
          `CoVe Verification: ${data.cove.passed ? "PASS" : "FAIL"} (${Math.round(data.cove.supported_ratio * 100)}% supported)`
        )
      );
      (data.cove.verdicts || []).forEach((v) => {
        const row = el("div", "cove-claim");
        row.appendChild(el("span", v.supported ? "badge green" : "badge red", v.supported ? "SUPPORTED" : "UNSUPPORTED"));
        row.appendChild(document.createTextNode(` ${v.claim} — ${v.reason}`));
        box.appendChild(row);
      });
      frag.appendChild(box);
    }
    return frag;
  }

  $("#ask-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("#ask-form").requestSubmit();
    }
  });

  $("#ask-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = $("#ask-input").value.trim();
    if (!query) return;

    $("#ask-input").value = "";
    appendMessage("user", el("div", "msg-text", query));
    const pending = appendMessage("assistant", el("div", "muted", `Running ${state.mode} pipeline...`));
    $("#ask-submit").disabled = true;

    try {
      const data = await api("/api/ask", {
        method: "POST",
        body: JSON.stringify({
          query,
          mode: state.mode,
          use_cove: $("#cove-toggle").checked,
          min_score: Number($("#min-score").value),
        }),
      });
      pending.innerHTML = "";
      pending.appendChild(buildAssistantNode(data));
      const cited = new Set((data.citations || []).map((c) => c.index));
      renderEvidence(data.retrieved_chunks, cited);
    } catch (err) {
      pending.innerHTML = "";
      pending.appendChild(el("div", "badge red", `Error: ${err.message}`));
    } finally {
      $("#ask-submit").disabled = false;
      $("#messages").scrollTop = $("#messages").scrollHeight;
    }
  });

  // --- Workspaces ---
  async function loadWorkspaces() {
    try {
      const data = await api("/api/workspaces");
      const list = $("#preset-list");
      list.innerHTML = "";
      data.presets.forEach((p) => {
        const btn = el("button", "preset-btn");
        btn.type = "button";
        btn.appendChild(el("strong", "", p.label));
        btn.appendChild(el("div", "preset-path", p.path));
        btn.addEventListener("click", () => syncWorkspace(p.path));
        list.appendChild(btn);
      });
    } catch (err) {
      $("#sync-feedback").textContent = err.message;
    }
  }

  async function syncWorkspace(path) {
    const fb = $("#sync-feedback");
    fb.textContent = `Syncing ${path}...`;
    $("#workspace-sync-btn").disabled = true;
    try {
      const res = await api("/api/workspaces/sync", {
        method: "POST",
        body: JSON.stringify({ path }),
      });
      $("#sync-docs").textContent = res.documents;
      $("#sync-chunks").textContent = res.chunks;
      $("#sync-added").textContent = res.stats.added_docs;
      $("#sync-modified").textContent = res.stats.modified_docs;
      $("#sync-deleted").textContent = res.stats.deleted_docs;
      $("#sync-unchanged").textContent = res.stats.unchanged_docs;
      fb.textContent = `Active workspace synced: ${res.path}`;
      loadHealth();
    } catch (err) {
      fb.textContent = `Sync failed: ${err.message}`;
    } finally {
      $("#workspace-sync-btn").disabled = false;
    }
  }

  $("#workspace-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const path = $("#workspace-path-input").value.trim();
    if (path) syncWorkspace(path);
  });

  // --- Repo & Sandbox ---
  $("#repo-search-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = $("#repo-search-input").value.trim();
    if (!q) return;
    const hitsBox = $("#repo-hits");
    hitsBox.innerHTML = "";
    try {
      const data = await api(`/api/repo/search?q=${encodeURIComponent(q)}&max_hits=20`);
      if (!data.hits.length) {
        hitsBox.appendChild(el("p", "muted", "No matches found."));
        return;
      }
      data.hits.forEach((h) => {
        const item = el("button", "hit-item");
        item.type = "button";
        item.appendChild(el("div", "hit-loc", `${h.path}:${h.line}`));
        item.appendChild(el("div", "hit-text", h.text));
        item.addEventListener("click", async () => {
          const start = Math.max(1, h.line - 15);
          const end = h.line + 45;
          try {
            const file = await api(`/api/repo/file?path=${encodeURIComponent(h.path)}&start_line=${start}&end_line=${end}`);
            $("#repo-file-viewer").textContent = `// ${file.path} (lines ${file.start_line}-${file.end_line})\n\n${file.content}`;
          } catch (err) {
            $("#repo-file-viewer").textContent = `Error: ${err.message}`;
          }
        });
        hitsBox.appendChild(item);
      });
    } catch (err) {
      hitsBox.appendChild(el("p", "muted", `Error: ${err.message}`));
    }
  });

  async function loadCommits() {
    const ul = $("#commit-list");
    ul.innerHTML = "";
    try {
      const data = await api("/api/repo/commits?limit=10");
      data.commits.forEach((c) => ul.appendChild(el("li", "", c)));
    } catch (err) {
      ul.appendChild(el("li", "", `Git log unavailable: ${err.message}`));
    }
  }
  $("#refresh-commits-btn").addEventListener("click", loadCommits);

  $("#sandbox-run-btn").addEventListener("click", async () => {
    const out = $("#sandbox-output");
    out.textContent = "Running in Docker sandbox...";
    try {
      const res = await api("/api/sandbox/run", {
        method: "POST",
        body: JSON.stringify({
          code: $("#sandbox-code").value,
          approved: $("#sandbox-approve").checked,
        }),
      });
      out.textContent = `exit_code=${res.exit_code} | timed_out=${res.timed_out}\n\nSTDOUT:\n${res.stdout}\n\nSTDERR:\n${res.stderr}`;
    } catch (err) {
      out.textContent = `Blocked/Error: ${err.message}`;
    }
  });

  // --- Traces ---
  async function loadTraces() {
    try {
      const data = await api("/api/traces");
      const s = data.summary;
      const kpis = $("#trace-kpis");
      kpis.innerHTML = "";
      [
        ["Total Traces", s.total_traces],
        ["Avg Latency", `${s.avg_latency_ms} ms`],
        ["Abstention", `${Math.round(s.abstention_rate * 100)}%`],
        ["Cache Hits", s.cache_hits],
        ["Local / Cloud", `${s.local_routed} / ${s.cloud_routed}`],
      ].forEach(([label, value]) => {
        const k = el("div", "kpi");
        k.appendChild(el("div", "kpi-label", label));
        k.appendChild(el("div", "kpi-value", value));
        kpis.appendChild(k);
      });

      const list = $("#trace-list");
      list.innerHTML = "";
      if (!data.traces.length) {
        list.appendChild(el("p", "muted", "No traces recorded yet. Ask a question first!"));
        return;
      }
      data.traces.forEach((t) => {
        const card = el("div", "trace-card");
        const head = el("div", "trace-head");
        const left = el("div", "");
        left.appendChild(el("strong", "", t.trace_id.slice(0, 8)));
        left.appendChild(document.createTextNode(" "));
        left.appendChild(el("span", "badge blue", t.prompt_version));
        left.appendChild(el("span", t.tier === "local" ? "badge green" : "badge", t.tier));
        if (t.model) left.appendChild(el("span", "badge", t.model));
        if (t.escalated) left.appendChild(el("span", "badge amber", "escalated"));
        if (t.cached) left.appendChild(el("span", "badge green", "cached"));
        if (t.abstained) left.appendChild(el("span", "badge amber", t.abstain_reason || "abstained"));
        head.appendChild(left);
        head.appendChild(el("span", "badge", `${t.duration_ms} ms | ${t.tokens} tok`));
        card.appendChild(head);

        const maxDur = Math.max(t.duration_ms, 1);
        const bars = el("div", "span-bars");
        t.spans.forEach((sp) => {
          const row = el("div", "span-row");
          row.appendChild(el("span", "", sp.name));
          const track = el("div", "span-track");
          const fill = el("div", "span-fill");
          fill.style.width = `${Math.max(2, Math.min(100, (sp.duration_ms / maxDur) * 100))}%`;
          track.appendChild(fill);
          row.appendChild(track);
          row.appendChild(el("span", "", `${Math.round(sp.duration_ms)} ms`));
          bars.appendChild(row);
        });
        card.appendChild(bars);
        list.appendChild(card);
      });
    } catch (err) {
      $("#trace-list").textContent = `Error: ${err.message}`;
    }
  }
  $("#refresh-traces-btn").addEventListener("click", loadTraces);

  // --- Benchmarks & CI ---
  async function loadEvals() {
    try {
      const data = await api("/api/evals");
      const wrap = $("#evals-table-wrap");
      wrap.innerHTML = "";
      const table = el("table");
      const thead = el("thead");
      const hrow = el("tr");
      ["Version", "Pipeline", "Recall@5", "MRR", "Keyword Hit", "Abstain Acc", "Citation Valid", "False Abstain", "Avg Latency", "Tokens", "CI Gate"].forEach((h) => hrow.appendChild(el("th", "", h)));
      thead.appendChild(hrow);
      table.appendChild(thead);

      const tbody = el("tbody");
      const pct = (v) => (v === null || v === undefined ? "N/A" : `${(v * 100).toFixed(1)}%`);
      data.versions.forEach((v) => {
        const tr = el("tr");
        tr.appendChild(el("td", "mono", v.version));
        tr.appendChild(el("td", "", v.description));
        tr.appendChild(el("td", "mono", pct(v.metrics.recall_at_5)));
        tr.appendChild(el("td", "mono", v.metrics.mrr?.toFixed(4) ?? "N/A"));
        tr.appendChild(el("td", "mono", pct(v.metrics.keyword_hit_rate)));
        tr.appendChild(el("td", "mono", pct(v.metrics.abstention_accuracy)));
        tr.appendChild(el("td", "mono", pct(v.metrics.citation_validity)));
        tr.appendChild(el("td", "mono", pct(v.metrics.false_abstention_rate)));
        tr.appendChild(el("td", "mono", `${Math.round(v.avg_latency_ms)} ms`));
        tr.appendChild(el("td", "mono", String(v.total_tokens)));
        const gateCell = el("td");
        gateCell.appendChild(el("span", v.gate_passed ? "badge green" : "badge red", v.gate_passed ? "PASS" : "FAIL"));
        tr.appendChild(gateCell);
        tbody.appendChild(tr);
      });
      table.appendChild(tbody);
      wrap.appendChild(table);

      const bars = $("#evals-bars");
      bars.innerHTML = "";
      [
        ["recall_at_5", "Recall@5"],
        ["keyword_hit_rate", "Keyword Hit Rate"],
        ["citation_validity", "Citation Validity"],
        ["abstention_accuracy", "Abstention Accuracy"],
      ].forEach(([key, label]) => {
        const group = el("div", "bar-group");
        group.appendChild(el("strong", "", label));
        data.versions.forEach((v) => {
          const val = v.metrics[key] ?? 0;
          const passed = v.gate_status[key];
          const row = el("div", "bar-row");
          row.appendChild(el("span", "", v.version));
          const track = el("div", "bar-track");
          const fill = el("div", `bar-fill ${passed ? "pass" : "fail"}`);
          fill.style.width = `${Math.max(2, val * 100)}%`;
          track.appendChild(fill);
          row.appendChild(track);
          row.appendChild(el("span", "", `${(val * 100).toFixed(0)}%`));
          group.appendChild(row);
        });
        bars.appendChild(group);
      });
    } catch (err) {
      $("#evals-table-wrap").textContent = `Error: ${err.message}`;
    }
  }
  $("#refresh-evals-btn").addEventListener("click", loadEvals);

  loadHealth();
})();
