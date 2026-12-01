(() => {
  const state = {
    overview: null,
    benchmarks: null,
    activeTab: "dashboard",
    logLines: [],
    logPaused: false,
    logSource: null,
    trayHidden: false,
    lastJobIds: new Set(),
  };

  const TAB_META = {
    dashboard: ["Dashboard", "Local Inkling 2 Mini inference server & Apple Silicon telemetry"],
    models: ["Models & HF Hub", "Download curated packs or any Hugging Face repo with resumable progress & FP16 Pi-LoRA merge"],
    playground: ["Playground & Tests", "Run live API/MTP decode checks, Pi coding smoke tests, and quick prompts"],
    logs: ["Live Logs", "Real-time inference server log stream"],
    benchmarks: ["Benchmarks", "Controlled M4 Pro 48 GB measurements & BF16 vs FP16 LoRA fidelity analysis"],
    settings: ["Settings & Engines", "Configure server flags, storage directories, Pi integration, and runtimes"],
  };

  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");

  function toast(msg, kind = "ok") {
    const host = $("toastHost");
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    host.appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  function fmtBytes(b) {
    if (!b || b <= 0) return "0 B";
    if (b >= 1024 ** 3) return `${(b / 1024 ** 3).toFixed(2)} GB`;
    if (b >= 1024 ** 2) return `${(b / 1024 ** 2).toFixed(1)} MB`;
    return `${(b / 1024).toFixed(0)} KB`;
  }

  function fmtEta(s) {
    if (s == null || s < 0) return "--";
    const n = Math.round(s);
    if (n >= 3600) return `${Math.floor(n / 3600)}h ${Math.floor((n % 3600) / 60)}m`;
    if (n >= 60) return `${Math.floor(n / 60)}m ${String(n % 60).padStart(2, "0")}s`;
    return `${n}s`;
  }

  function switchTab(tab) {
    state.activeTab = tab;
    document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
    const [title, sub] = TAB_META[tab] || [tab, ""];
    $("pageTitle").textContent = title;
    $("pageSub").textContent = sub;
    if (tab === "logs") ensureLogStream();
    if (tab === "benchmarks" && !state.benchmarks) loadBenchmarks();
  }

  function renderOverview(data) {
    state.overview = data;
    const { status, hardware, volumes, engines, profiles, catalog, local_packs, config, jobs } = data;

    $("appVersion").textContent = `Control Center v${data.version}`;
    $("hwBadge").textContent = `${hardware.chip} · ${hardware.ram_gb} GB RAM`;
    $("navPacksCount").textContent = String(local_packs.length);

    renderStatus(status, profiles, config);
    renderWarnings(status, volumes, hardware, config);
    renderVolumes(volumes, config);
    renderEngines(engines);
    renderProfiles(profiles, status);
    renderCatalog(catalog, profiles);
    renderLocalPacks(local_packs);
    renderSettings(config, engines, status.pi, profiles);
    renderJobs(jobs);
  }

  function renderStatus(status, profiles, config) {
    const st = status.state; // running | starting | stopped
    $("sidebarDot").className = `dot ${st}`;
    $("sidebarState").textContent = st === "running" ? `Running (${status.profile || "?"})` : st === "starting" ? "Starting…" : "Server stopped";
    $("sidebarPort").textContent = status.openai_url.replace("http://", "");

    const pill = $("heroStatusPill");
    pill.className = `status-pill ${st}`;
    pill.querySelector(".dot").className = `dot ${st}`;
    $("heroStatusText").textContent = st.toUpperCase();
    $("heroProfileLabel").textContent = status.profile ? `profile: ${status.profile}` : `default: ${status.default_profile}`;
    $("heroEndpoint").textContent = status.openai_url;
    $("heroModel").textContent = status.models.length ? status.models.join(", ") : "—";
    $("heroRss").textContent = status.running ? `${status.rss_gb.toFixed(2)} GB` : "0.00 GB";
    $("heroUptime").textContent = status.uptime || "—";
    $("heroPiCfg").textContent = status.pi?.default_model ? `${status.pi.default_provider}/${status.pi.default_model}` : "not synced";

    $("btnServerStop").disabled = st === "stopped";
    $("btnServerRestart").disabled = st === "stopped";
    $("btnServerStart").textContent = st === "running" ? "Switch / Start" : "Start Server";
    $("logFilePath").textContent = status.log_file;

    // Populate profile selector cleanly without losing current choice
    const sel = $("heroProfileSelect");
    const prev = sel.value;
    sel.innerHTML = profiles
      .map((p) => {
        const mark = p.ready ? "●" : "○";
        const rec = p.recommended ? " ★" : "";
        return `<option value="${esc(p.id)}">${mark} ${esc(p.id)}${rec} — ${esc(p.short_model)} (${esc(p.decode_hint)})</option>`;
      })
      .join("");
    sel.value = prev && profiles.some((p) => p.id === prev) ? prev : status.profile || config.server.default_profile;
  }

  function renderWarnings(status, volumes, hardware, config) {
    const host = $("warningHost");
    const items = [];
    if (status.competing && status.competing.length) {
      const desc = status.competing.map((c) => `${c.name} on :${c.port} (PID ${c.pid})`).join(", ");
      items.push(`Competing local server detected: ${desc}. On a ${hardware.ram_gb} GB Mac, run only one large model at a time.`);
    }
    const rootVol = volumes.find((v) => !v.external);
    const mtplxDir = config?.storage?.mtplx_dir || "";
    const usingExternal = volumes.some((v) => v.external && mtplxDir.startsWith(v.path));
    if (rootVol && rootVol.free_gb < 25 && !usingExternal) {
      items.push(`Internal SSD has only ${rootVol.free_gb} GB free. Select an external SSD on the Models tab before downloading 20 GB packs.`);
    }
    host.innerHTML = items.map((m) => `<div class="banner"><span>⚠ ${esc(m)}</span></div>`).join("");
  }

  function renderVolumes(volumes, config) {
    $("volumesList").innerHTML = volumes
      .map((v) => {
        const warn = v.free_gb < 25 ? "warn" : "";
        const ext = v.external ? `<span class="badge badge-teal">External</span>` : `<span class="badge badge-muted">Internal</span>`;
        return `
          <div class="vol-item">
            <div class="vol-head">
              <span>${esc(v.label)} ${ext}</span>
              <span class="mono">${v.free_gb} GB free / ${v.total_gb} GB</span>
            </div>
            <div class="bar-track"><div class="bar-fill ${warn}" style="width:${Math.min(v.used_pct, 100)}%"></div></div>
          </div>`;
      })
      .join("");

    // Populate download volume selector
    const dlSel = $("dlVolumeSelect");
    const prev = dlSel.value;
    const opts = [{ label: `Configured MTPLX dir (${config.storage.mtplx_dir})`, val: config.storage.mtplx_dir }];
    volumes.forEach((v) => {
      if (!v.writable) return;
      const target = v.external ? `${v.path}/MTPLX` : `${config.storage.mtplx_dir}`;
      if (!opts.some((o) => o.val === target)) {
        opts.push({ label: `${v.label} (${v.free_gb} GB free) → ${target}`, val: target });
      }
    });
    dlSel.innerHTML = opts.map((o) => `<option value="${esc(o.val)}">${esc(o.label)}</option>`).join("");
    if (prev && opts.some((o) => o.val === prev)) dlSel.value = prev;
    $("activeStorageLabel").textContent = dlSel.value;
  }

  function renderEngines(engines) {
    const cards = [
      ["MTPLX", engines.mtplx, "Native MTP engine (recommended)"],
      ["Pi Agent", engines.pi, "Terminal coding harness"],
      ["oMLX", engines.omlx, "Fast cold-prefill MLX server"],
      ["llama-server", engines.llama_server, "GGUF + DSpark backend"],
    ];
    $("enginesSummary").innerHTML = cards
      .map(([name, info, desc]) => {
        const b = info?.installed
          ? `<span class="badge badge-green">Ready</span>`
          : `<span class="badge badge-muted">Not installed</span>`;
        const ver = info?.version && info.version !== "installed" ? info.version : info?.path ? info.path.split("/").slice(-1)[0] : desc;
        return `
          <div class="engine-chip">
            <div class="engine-chip-top"><strong>${esc(name)}</strong>${b}</div>
            <div class="mono small muted" title="${esc(info?.path || "")}">${esc(ver)}</div>
          </div>`;
      })
      .join("");
  }

  function renderProfiles(profiles, status) {
    $("profilesGrid").innerHTML = profiles
      .map((p) => {
        const isRunning = status.running && status.profile === p.id;
        const badge = isRunning
          ? `<span class="badge badge-green">Active</span>`
          : p.ready
          ? `<span class="badge badge-teal">Ready</span>`
          : `<span class="badge badge-amber">Missing</span>`;
        const rec = p.recommended ? `<span class="badge badge-teal">Recommended</span>` : "";
        const actionBtn = isRunning
          ? `<button class="btn btn-danger btn-sm" data-action="stop">Stop</button>`
          : p.ready
          ? `<button class="btn btn-primary btn-sm" data-action="switch" data-profile="${esc(p.id)}">Start / Switch</button>`
          : p.recipe_id
          ? `<button class="btn btn-ghost btn-sm" data-action="download-recipe" data-recipe="${esc(p.recipe_id)}">Download from HF</button>`
          : `<span class="small muted">${esc(p.missing.join(", "))}</span>`;

        return `
          <div class="profile-card ${isRunning ? "active-prof" : ""}">
            <div>
              <div class="card-title-row">
                <strong class="mono">${esc(p.id)}</strong>
                <div class="btn-row">${rec}${badge}</div>
              </div>
              <div class="small muted" style="margin-top:4px">${esc(p.display_name)}</div>
              <div class="spec-pills">
                <span class="spec-pill">${esc(p.decode_hint)}</span>
                <span class="spec-pill">pp ${esc(p.prefill_hint)}</span>
                <span class="spec-pill">${esc(p.ram_hint)}</span>
              </div>
              <div class="small muted" style="margin-top:8px">${esc(p.notes)}</div>
            </div>
            <div class="btn-row">${actionBtn}</div>
          </div>`;
      })
      .join("");
  }

  function renderCatalog(catalog, profiles) {
    const readyByProfile = Object.fromEntries(profiles.map((p) => [p.id, p.ready]));
    $("catalogGrid").innerHTML = catalog
      .map((r) => {
        const installed = Boolean(readyByProfile[r.profile_id]);
        const badge = r.recommended
          ? `<span class="badge badge-teal">Recommended</span>`
          : installed
          ? `<span class="badge badge-green">Installed</span>`
          : `<span class="badge badge-muted">${esc(r.engine)}</span>`;
        const btnLabel = installed
          ? "Re-verify / Update"
          : r.merge_precision
          ? `Download & Build ${r.merge_precision.toUpperCase()}`
          : "Download from Hugging Face";
        return `
          <div class="recipe-card ${r.recommended ? "recommended" : ""}">
            <div>
              <div class="card-title-row">
                <strong>${esc(r.name)}</strong>
                ${badge}
              </div>
              <div class="small muted" style="margin-top:4px">${esc(r.tagline)}</div>
              <div class="spec-pills">
                <span class="spec-pill">${r.size_gb} GB disk</span>
                <span class="spec-pill">~${r.ram_gb} GB RAM</span>
                <span class="spec-pill">${esc(r.decode_tok_s)}</span>
                <span class="spec-pill">${esc(r.precision)}</span>
              </div>
              <div class="mono small muted" style="margin-top:8px">HF: ${esc(r.hf_repo)}${r.lora_repo ? ` + ${esc(r.lora_repo)}` : ""}</div>
              <div class="small muted" style="margin-top:6px">${esc(r.notes)}</div>
            </div>
            <div class="btn-row">
              <button class="btn ${r.recommended ? "btn-primary" : "btn-ghost"} btn-sm" data-action="download-recipe" data-recipe="${esc(r.id)}">${esc(btnLabel)}</button>
            </div>
          </div>`;
      })
      .join("");
  }

  function renderLocalPacks(packs) {
    if (!packs.length) {
      $("localPacksTable").innerHTML = `<div class="muted small">No local model packs detected yet. Download one from the Hugging Face catalog above.</div>`;
      return;
    }
    $("localPacksTable").innerHTML = `
      <table>
        <thead>
          <tr><th>Pack Name</th><th>Format</th><th>Pi LoRA</th><th>Size</th><th>Location</th><th>Actions</th></tr>
        </thead>
        <tbody>
          ${packs
            .map((p) => {
              const lora = p.lora_merged
                ? `<span class="badge badge-green">Merged${p.lora_corr ? ` (${p.lora_corr})` : ""}</span>`
                : `<span class="badge badge-muted">Base</span>`;
              const mergeBtn =
                p.mergeable
                  ? `<button class="btn btn-ghost btn-xs" data-action="merge-lora" data-path="${esc(p.path)}" data-precision="${esc(p.precision)}">Merge Pi LoRA</button>`
                  : "";
              return `
                <tr>
                  <td class="bold">${esc(p.name)}</td>
                  <td class="mono">${esc(p.kind.toUpperCase())} · ${esc(p.precision)}</td>
                  <td>${lora}</td>
                  <td class="mono">${p.size_gb} GB</td>
                  <td class="mono small muted">${esc(p.path)}</td>
                  <td>
                    <div class="btn-row">
                      ${mergeBtn}
                      <button class="btn btn-ghost btn-xs" data-action="reveal" data-path="${esc(p.path)}">Finder</button>
                    </div>
                  </td>
                </tr>`;
            })
            .join("")}
        </tbody>
      </table>`;
  }

  function renderSettings(config, engines, pi, profiles) {
    const items = [
      {
        id: "mtplx",
        title: "MTPLX Inference Engine",
        sub: engines.mtplx.installed ? `${engines.mtplx.version} · ${engines.mtplx.path}` : "Installs into isolated ~/.local/share/mtplx venv",
        btn: engines.mtplx.installed ? "Upgrade MTPLX" : "Install MTPLX",
      },
      {
        id: "pi",
        title: "Pi Coding Agent (@earendil-works/pi-coding-agent)",
        sub: engines.pi.installed
          ? `${engines.pi.version} · ${engines.pi.path}`
          : engines.npm?.installed
          ? "Installs into ~/.local/share/pi-inkling & auto-syncs ~/.pi/agent"
          : engines.brew?.installed
          ? "npm not found · will auto-install Node.js via Homebrew then install Pi"
          : "Requires Node.js/npm (install Node or Homebrew first)",
        btn: engines.pi.installed ? "Update Pi" : "Install Pi",
      },
      {
        id: "app",
        title: "macOS Desktop App (~/Applications/Inkling Mac.app)",
        sub: "Double-clickable macOS app bundle with custom icon to launch Control Center",
        btn: "Install / Refresh .app",
      },
    ];
    $("engineActionsList").innerHTML = items
      .map(
        (it) => `
        <div class="mini-status" style="justify-content:space-between;padding:10px 12px">
          <div>
            <div class="bold">${esc(it.title)}</div>
            <div class="mono small muted">${esc(it.sub)}</div>
          </div>
          <button class="btn btn-ghost btn-sm" data-action="install-engine" data-engine="${esc(it.id)}">${esc(it.btn)}</button>
        </div>`
      )
      .join("");

    $("piConfigDetail").innerHTML = `
      <div class="grid-2" style="gap:8px">
        <div class="meta-box"><div class="meta-label">Default Model</div><div class="meta-val mono">${esc(pi?.default_provider || "—")}/${esc(pi?.default_model || "—")}</div></div>
        <div class="meta-box"><div class="meta-label">Base URL</div><div class="meta-val mono">${esc(pi?.base_url || "not configured")}</div></div>
      </div>
      <div class="small muted mono">${esc(pi?.models_path || "")}</div>
    `;

    // Populate form inputs only when user is not actively editing them
    if (document.activeElement?.closest("#tab-settings")) return;
    $("cfgPort").value = config.server.port;
    $("cfgMtpDepth").value = config.server.mtp_depth;
    $("cfgEffort").value = config.server.reasoning_effort;
    $("cfgContext").value = config.server.context_window;
    $("cfgMaxTokens").value = config.server.max_tokens;
    $("cfgCacheSize").value = config.server.ssd_session_cache_max_size;
    $("cfgCacheDir").value = config.server.ssd_session_cache_dir;
    $("cfgMtplxDir").value = config.storage.mtplx_dir;
    $("cfgAgentRewrites").checked = Boolean(config.server.agent_rewrites);
    $("cfgSsdCache").checked = Boolean(config.server.ssd_session_cache);
    $("cfgPiAutoSync").checked = Boolean(config.pi?.auto_sync);
    $("piThinkingInput").value = config.pi?.default_thinking_level || pi?.thinking_level || "high";
    $("piTempInput").value = config.pi?.temperature ?? pi?.temperature ?? 1.0;
    $("piReserveInput").value = config.pi?.reserve_tokens ?? pi?.reserve_tokens ?? 32768;

    const defSel = $("cfgDefaultProfile");
    defSel.innerHTML = profiles.map((p) => `<option value="${esc(p.id)}">${esc(p.id)} — ${esc(p.short_model)}</option>`).join("");
    defSel.value = config.server.default_profile;
  }

  function renderJobs(jobs) {
    const tray = $("jobsTray");
    const activeOrRecent = jobs.filter((j) => j.status === "running" || Date.now() / 1000 - (j.finished_at || j.created_at) < 120);
    if (!activeOrRecent.length) {
      tray.classList.add("hidden");
      return;
    }
    if (!state.trayHidden) tray.classList.remove("hidden");

    // Check if any test job just finished so we can render its result in Playground
    activeOrRecent.forEach((j) => {
      if (j.kind === "test" && j.status === "completed" && j.result) {
        if (j.title.includes("API")) renderApiTestResult(j.result);
        if (j.title.includes("Pi")) renderPiTestResult(j.result);
      }
      if (j.status === "completed" && !state.lastJobIds.has(j.id)) {
        state.lastJobIds.add(j.id);
        toast(`Completed: ${j.title}`, "ok");
        if (j.kind !== "test") refreshOverview();
      }
      if (j.status === "failed" && !state.lastJobIds.has(j.id)) {
        state.lastJobIds.add(j.id);
        toast(`Failed: ${j.title} — ${j.error}`, "err");
      }
    });

    $("jobsList").innerHTML = activeOrRecent
      .slice(0, 5)
      .map((j) => {
        const p = j.progress || {};
        const pct = Math.min(100, Math.max(0, Number(p.percent || 0)));
        const badge =
          j.status === "running"
            ? `<span class="badge badge-amber">Running</span>`
            : j.status === "completed"
            ? `<span class="badge badge-green">Done</span>`
            : `<span class="badge badge-muted">${esc(j.status)}</span>`;
        const cancelBtn =
          j.status === "running" && j.kind === "download"
            ? `<button class="btn btn-danger btn-xs" data-action="cancel-job" data-job="${esc(j.id)}">Cancel</button>`
            : "";
        const dlMeta =
          p.total_bytes > 0
            ? `${fmtBytes(p.downloaded_bytes)} / ${fmtBytes(p.total_bytes)} · ${p.speed_mb_s || 0} MB/s · ETA ${fmtEta(p.eta_s)}`
            : p.current_file || j.status;
        const logTail = (j.logs || []).slice(-6).join("\n");
        return `
          <div class="job-item">
            <div class="job-head">
              <strong class="small">${esc(j.title)}</strong>
              <div class="btn-row">${badge}${cancelBtn}</div>
            </div>
            ${j.kind === "download" || j.kind === "merge" ? `<div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>` : ""}
            <div class="mono small muted" style="margin-top:5px">${esc(dlMeta)}</div>
            ${logTail ? `<pre class="job-log">${esc(logTail)}</pre>` : ""}
          </div>`;
      })
      .join("");
  }

  function renderApiTestResult(r) {
    $("apiTestOutput").innerHTML = `
      <div class="test-metrics">
        <div class="test-metric"><div class="v">${r.decode_tok_s} tok/s</div><div class="k">Decode speed</div></div>
        <div class="test-metric"><div class="v">${r.ttft_s} s</div><div class="k">TTFT</div></div>
        <div class="test-metric"><div class="v">${r.mtp_draft_accept_pct != null ? r.mtp_draft_accept_pct + "%" : "—"}</div><div class="k">MTP acceptance</div></div>
        <div class="test-metric"><div class="v">${r.completion_tokens}</div><div class="k">Output tokens</div></div>
      </div>
      <div class="mono small muted">model: ${esc(r.model)} · total: ${r.total_s} s · status: ${esc(r.status)}</div>
      ${r.content ? `<pre class="job-log" style="max-height:140px;margin-top:8px">${esc(r.content)}</pre>` : ""}
    `;
  }

  function renderPiTestResult(r) {
    const passBadge = r.passed ? `<span class="badge badge-green">PASSED</span>` : `<span class="badge badge-amber">FAILED</span>`;
    $("piTestOutput").innerHTML = `
      <div class="btn-row" style="margin-bottom:8px">${passBadge} <span class="mono small">${r.wall_s} s · model: ${esc(r.model)} · thinking: ${esc(r.thinking)}</span></div>
      <div class="test-metrics">
        <div class="test-metric"><div class="v">${r.wall_s} s</div><div class="k">Wall time</div></div>
        <div class="test-metric"><div class="v">${(r.tools || []).length}</div><div class="k">Tool calls</div></div>
        <div class="test-metric"><div class="v">${(r.tool_errors || []).length}</div><div class="k">Tool errors</div></div>
        <div class="test-metric"><div class="v">${r.output_tokens || 0}</div><div class="k">Output tokens</div></div>
      </div>
      <div class="mono small muted">tools: ${esc((r.tools || []).join(" -> ") || "none")}</div>
      ${r.verify_error ? `<pre class="job-log">${esc(r.verify_error)}</pre>` : ""}
    `;
  }

  async function loadBenchmarks() {
    try {
      const b = await api("/api/benchmarks");
      state.benchmarks = b;
      const rows = b.headline || [];
      const wallRows = rows.filter((r) => r.more_itertools_s != null);
      const maxWall = Math.max(...wallRows.map((r) => r.more_itertools_s), 1);
      const maxDecode = Math.max(...rows.map((r) => r.decode_tps), 1);

      $("benchCharts").innerHTML = `
        <div class="chart-card">
          <div class="bold">Real Pi Bugfix: more-itertools #1257 (lower is faster)</div>
          <div class="small muted">913 upstream tests + 3,456 oracle cases · median wall time across seeds 41–43</div>
          ${wallRows
            .map(
              (r) => `
              <div class="chart-row">
                <div class="chart-row-head"><span>${esc(r.label)}</span><span class="mono bold">${r.more_itertools_s} s</span></div>
                <div class="chart-bar"><div class="chart-bar-fill ${r.recommended ? "winner" : ""}" style="width:${(100 * r.more_itertools_s) / maxWall}%"></div></div>
              </div>`
            )
            .join("")}
        </div>
        <div class="chart-card">
          <div class="bold">Sustained Decode Throughput (higher is faster)</div>
          <div class="small muted">1,024-token generation · reasoning_effort=high · top_p=1.0</div>
          ${rows
            .map(
              (r) => `
              <div class="chart-row">
                <div class="chart-row-head"><span>${esc(r.label)}</span><span class="mono bold">${r.decode_tps} tok/s</span></div>
                <div class="chart-bar"><div class="chart-bar-fill ${r.recommended ? "winner" : ""}" style="width:${(100 * r.decode_tps) / maxDecode}%"></div></div>
              </div>`
            )
            .join("")}
        </div>
      `;

      $("benchTable").innerHTML = `
        <table>
          <thead><tr><th>Stack</th><th>Decode</th><th>7k Cold Prefill</th><th>7k Cached TTFT</th><th>RAM</th><th>LoRA Δ Corr</th><th>more-itertools #1257</th></tr></thead>
          <tbody>
            ${rows
              .map(
                (r) => `
                <tr>
                  <td class="${r.recommended ? "bold accent" : ""}">${esc(r.label)}</td>
                  <td class="mono">${r.decode_tps} tok/s</td>
                  <td class="mono">${r.prefill_tps} tok/s</td>
                  <td class="mono">${r.cached_ttft_s} s</td>
                  <td class="mono">${r.ram_gb} GB</td>
                  <td class="mono">${r.lora_corr != null ? r.lora_corr.toFixed(4) : "n/a"}</td>
                  <td class="mono">${r.more_itertools_s != null ? r.more_itertools_s + " s (3/3)" : "—"}</td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>`;
    } catch (e) {
      $("benchCharts").innerHTML = `<div class="muted">Could not load benchmarks: ${esc(e.message)}</div>`;
    }
  }

  function renderLogs() {
    const filter = ($("logFilter").value || "").toLowerCase();
    const lines = filter ? state.logLines.filter((l) => l.toLowerCase().includes(filter)) : state.logLines;
    const term = $("logTerminal");
    term.textContent = lines.join("\n") || "(No server logs yet — start a profile to stream logs)";
    if ($("logAutoScroll").checked) {
      term.scrollTop = term.scrollHeight;
    }
  }

  function ensureLogStream() {
    if (state.logSource) return;
    const es = new EventSource("/api/logs/stream");
    es.onmessage = (ev) => {
      if (state.logPaused) return;
      try {
        const msg = JSON.parse(ev.data);
        if (msg.reset) state.logLines = msg.lines || [];
        else state.logLines.push(...(msg.lines || []));
        if (state.logLines.length > 1200) state.logLines = state.logLines.slice(-1200);
        renderLogs();
      } catch (_) {}
    };
    es.onerror = () => {
      es.close();
      state.logSource = null;
    };
    state.logSource = es;
  }

  async function refreshOverview() {
    try {
      const data = await api("/api/overview");
      renderOverview(data);
    } catch (e) {
      toast(`Refresh failed: ${e.message}`, "err");
    }
  }

  async function pollStatus() {
    try {
      const data = await api("/api/status");
      if (state.overview) {
        state.overview.status = data.status;
        state.overview.jobs = data.jobs;
        renderStatus(data.status, state.overview.profiles, state.overview.config);
        renderJobs(data.jobs);
      }
    } catch (_) {}
  }

  // Event bindings
  document.querySelectorAll(".nav-item").forEach((btn) =>
    btn.addEventListener("click", () => switchTab(btn.dataset.tab))
  );
  document.querySelectorAll("[data-goto]").forEach((btn) =>
    btn.addEventListener("click", () => switchTab(btn.dataset.goto))
  );

  $("btnRefreshAll").addEventListener("click", refreshOverview);

  $("btnCopyEndpoint").addEventListener("click", async () => {
    const txt = $("heroEndpoint").textContent;
    await navigator.clipboard?.writeText(txt).catch(() => {});
    toast(`Copied ${txt}`);
  });

  $("btnServerStart").addEventListener("click", async () => {
    const profile = $("heroProfileSelect").value;
    state.trayHidden = false;
    try {
      await api("/api/server/switch", { method: "POST", body: JSON.stringify({ profile }) });
      toast(`Starting profile '${profile}'…`);
      pollStatus();
    } catch (e) {
      toast(e.message, "err");
    }
  });

  $("btnServerStop").addEventListener("click", async () => {
    try {
      await api("/api/server/stop", { method: "POST", body: "{}" });
      toast("Server stopped.");
      refreshOverview();
    } catch (e) {
      toast(e.message, "err");
    }
  });

  $("btnServerRestart").addEventListener("click", async () => {
    const profile = $("heroProfileSelect").value;
    state.trayHidden = false;
    try {
      await api("/api/server/restart", { method: "POST", body: JSON.stringify({ profile }) });
      toast(`Restarting '${profile}'…`);
      pollStatus();
    } catch (e) {
      toast(e.message, "err");
    }
  });

  const openChat = async () => {
    if (!state.overview?.status?.running) {
      toast("Start the inference server first to open MTPLX Web Chat.", "err");
      return;
    }
    window.open(state.overview.status.base_url + "/", "_blank");
  };
  $("btnOpenChatHero").addEventListener("click", openChat);
  $("btnOpenChatSide").addEventListener("click", openChat);
  $("btnOpenChatPlay").addEventListener("click", openChat);

  $("btnLaunchPiSide").addEventListener("click", async () => {
    try {
      await api("/api/system/open", { method: "POST", body: JSON.stringify({ target: "terminal-pi" }) });
      toast("Opened Pi in Terminal.");
    } catch (e) {
      toast(e.message, "err");
    }
  });

  const syncPi = async () => {
    try {
      const r = await api("/api/pi/sync", { method: "POST", body: JSON.stringify({ profile: $("heroProfileSelect").value }) });
      toast(`Synced Pi -> ${r.provider}/${r.model_id}`);
      refreshOverview();
    } catch (e) {
      toast(e.message, "err");
    }
  };
  $("btnSyncPiHero").addEventListener("click", syncPi);
  $("btnSavePiConfig").addEventListener("click", async () => {
    try {
      const r = await api("/api/pi/config", {
        method: "POST",
        body: JSON.stringify({
          default_thinking_level: $("piThinkingInput").value,
          temperature: Number($("piTempInput").value),
          reserve_tokens: Number($("piReserveInput").value),
          auto_sync: $("cfgPiAutoSync").checked,
          profile: $("heroProfileSelect").value,
        }),
      });
      toast(`Saved & synced Pi (${r.synced.provider}/${r.synced.model_id}, thinking=${r.synced.thinking_level}, T=${r.synced.temperature})`);
      refreshOverview();
    } catch (e) {
      toast(e.message, "err");
    }
  });

  $("dlVolumeSelect").addEventListener("change", () => {
    $("activeStorageLabel").textContent = $("dlVolumeSelect").value;
  });

  $("btnOpenStorageFinder").addEventListener("click", async () => {
    try {
      await api("/api/system/open", { method: "POST", body: JSON.stringify({ target: "finder", path: $("dlVolumeSelect").value }) });
    } catch (e) {
      toast(e.message, "err");
    }
  });

  $("btnInspectHf").addEventListener("click", async () => {
    const repo_id = $("customRepoInput").value.trim();
    const token = $("customTokenInput").value.trim() || undefined;
    if (!repo_id) return toast("Enter a Hugging Face repo ID (owner/name).", "err");
    const box = $("hfInspectResult");
    box.classList.remove("hidden");
    box.innerHTML = `<span class="muted">Inspecting ${esc(repo_id)} on Hugging Face…</span>`;
    try {
      const info = await api("/api/hf/inspect", { method: "POST", body: JSON.stringify({ repo_id, token }) });
      const topFiles = info.files.slice(0, 12);
      box.innerHTML = `
        <div class="btn-row" style="justify-content:space-between;margin-bottom:8px">
          <div><strong class="mono">${esc(info.repo_id)}</strong> <span class="badge badge-teal">${esc(info.kind)}</span></div>
          <div class="mono small">${info.file_count} files · ${info.total_gb} GB · ↓ ${info.downloads.toLocaleString()}</div>
        </div>
        <div class="mono small muted">${topFiles.map((f) => `${esc(f.path)} (${f.size_mb} MB)`).join("<br/>")}${
          info.files.length > 12 ? `<br/>… +${info.files.length - 12} more files` : ""
        }</div>`;
    } catch (e) {
      box.innerHTML = `<span style="color:var(--red)">${esc(e.message)}</span>`;
    }
  });

  $("btnDownloadCustom").addEventListener("click", async () => {
    const repo_id = $("customRepoInput").value.trim();
    if (!repo_id) return toast("Enter a Hugging Face repo ID first.", "err");
    const pattern = $("customPatternInput").value.trim() || undefined;
    const token = $("customTokenInput").value.trim() || undefined;
    const storage_dir = $("dlVolumeSelect").value;
    state.trayHidden = false;
    try {
      await api("/api/jobs/download-custom", {
        method: "POST",
        body: JSON.stringify({ repo_id, pattern, token, storage_dir, register_profile: true }),
      });
      toast(`Started download: ${repo_id}`);
      pollStatus();
    } catch (e) {
      toast(e.message, "err");
    }
  });

  $("btnRunApiTest").addEventListener("click", async () => {
    state.trayHidden = false;
    $("apiTestOutput").innerHTML = `<span class="muted">Running live streaming API &amp; MTP test…</span>`;
    try {
      await api("/api/jobs/test-api", { method: "POST", body: "{}" });
      pollStatus();
    } catch (e) {
      $("apiTestOutput").innerHTML = `<span style="color:var(--red)">${esc(e.message)}</span>`;
    }
  });

  $("btnRunPiTest").addEventListener("click", async () => {
    state.trayHidden = false;
    $("piTestOutput").innerHTML = `<span class="muted">Running Pi coding smoke test in temporary workspace (15–30 s)…</span>`;
    try {
      await api("/api/jobs/test-pi", { method: "POST", body: "{}" });
      pollStatus();
    } catch (e) {
      $("piTestOutput").innerHTML = `<span style="color:var(--red)">${esc(e.message)}</span>`;
    }
  });

  $("btnSendQuickPrompt").addEventListener("click", async () => {
    const prompt = $("quickPromptInput").value.trim();
    const max_tokens = Number($("quickMaxTokens").value || 512);
    if (!prompt) return toast("Type a prompt first.", "err");
    const out = $("quickChatResponse");
    out.classList.remove("hidden");
    out.innerHTML = `<span class="muted">Generating…</span>`;
    $("quickChatStats").textContent = "";
    try {
      const r = await api("/api/chat/quick", { method: "POST", body: JSON.stringify({ prompt, max_tokens }) });
      $("quickChatStats").textContent = `${r.decode_tok_s} tok/s · TTFT ${r.ttft_s}s · ${r.completion_tokens} tok${
        r.mtp_draft_accept_pct != null ? ` · MTP ${r.mtp_draft_accept_pct}%` : ""
      }`;
      out.innerHTML = `
        ${r.reasoning ? `<details style="margin-bottom:10px"><summary class="muted small" style="cursor:pointer">Reasoning (${r.reasoning.length} chars)</summary><pre class="job-log" style="max-height:180px">${esc(r.reasoning)}</pre></details>` : ""}
        <div style="white-space:pre-wrap">${esc(r.content || "(empty response)")}</div>
      `;
    } catch (e) {
      out.innerHTML = `<span style="color:var(--red)">${esc(e.message)}</span>`;
    }
  });

  $("btnSaveConfig").addEventListener("click", async () => {
    try {
      await api("/api/config", {
        method: "POST",
        body: JSON.stringify({
          server: {
            port: Number($("cfgPort").value),
            default_profile: $("cfgDefaultProfile").value,
            mtp_depth: Number($("cfgMtpDepth").value),
            reasoning_effort: $("cfgEffort").value,
            context_window: Number($("cfgContext").value),
            max_tokens: Number($("cfgMaxTokens").value),
            ssd_session_cache: $("cfgSsdCache").checked,
            ssd_session_cache_dir: $("cfgCacheDir").value.trim(),
            ssd_session_cache_max_size: $("cfgCacheSize").value.trim(),
            agent_rewrites: $("cfgAgentRewrites").checked,
          },
          storage: { mtplx_dir: $("cfgMtplxDir").value.trim() },
          pi: { auto_sync: $("cfgPiAutoSync").checked },
        }),
      });
      toast("Settings saved.");
      refreshOverview();
    } catch (e) {
      toast(e.message, "err");
    }
  });

  $("logFilter").addEventListener("input", renderLogs);
  $("btnPauseLogs").addEventListener("click", () => {
    state.logPaused = !state.logPaused;
    $("btnPauseLogs").textContent = state.logPaused ? "Resume" : "Pause";
  });
  $("btnClearLogs").addEventListener("click", () => {
    state.logLines = [];
    renderLogs();
  });
  $("btnToggleTray").addEventListener("click", () => {
    state.trayHidden = true;
    $("jobsTray").classList.add("hidden");
  });

  // Delegated actions for dynamically rendered buttons
  document.addEventListener("click", async (ev) => {
    const btn = ev.target.closest("[data-action]");
    if (!btn) return;
    const act = btn.dataset.action;
    try {
      if (act === "stop") {
        await api("/api/server/stop", { method: "POST", body: "{}" });
        toast("Server stopped.");
        refreshOverview();
      } else if (act === "switch") {
        state.trayHidden = false;
        await api("/api/server/switch", { method: "POST", body: JSON.stringify({ profile: btn.dataset.profile }) });
        toast(`Switching to '${btn.dataset.profile}'…`);
        pollStatus();
      } else if (act === "download-recipe") {
        state.trayHidden = false;
        const storage_dir = $("dlVolumeSelect")?.value || undefined;
        await api("/api/jobs/download-recipe", {
          method: "POST",
          body: JSON.stringify({ recipe_id: btn.dataset.recipe, storage_dir }),
        });
        toast(`Started Hugging Face download (${btn.dataset.recipe}).`);
        pollStatus();
      } else if (act === "merge-lora") {
        state.trayHidden = false;
        await api("/api/jobs/merge-lora", {
          method: "POST",
          body: JSON.stringify({ pack_path: btn.dataset.path, precision: btn.dataset.precision || "fp16" }),
        });
        toast("Started FP32->FP16 Pi-LoRA merge job.");
        pollStatus();
      } else if (act === "reveal") {
        await api("/api/system/open", { method: "POST", body: JSON.stringify({ target: "finder", path: btn.dataset.path }) });
      } else if (act === "install-engine") {
        state.trayHidden = false;
        await api("/api/jobs/install-engine", { method: "POST", body: JSON.stringify({ engine: btn.dataset.engine }) });
        toast(`Installing ${btn.dataset.engine}…`);
        pollStatus();
      } else if (act === "cancel-job") {
        await api(`/api/jobs/${btn.dataset.job}/cancel`, { method: "POST", body: "{}" });
        toast("Cancellation requested.");
      }
    } catch (e) {
      toast(e.message, "err");
    }
  });

  // Init
  refreshOverview();
  setInterval(pollStatus, 2500);
})();
