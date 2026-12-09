/* CutSense AI Studio — Connected NLE & Multimodal Backend Client */

const PX_PER_SEC = 55;

const state = {
  workspace: null,
  health: null,
  currentTime: 0,
  totalDuration: 24,
  isPlaying: false,
  selectedClipId: null,
  activeLut: "natural",
  safeZones: false,
  activeVideoPath: null,
  selectedMediaPaths: new Set(["vari"]),
  clips: [],
  cachedScenes: [],
  cachedClips: [],
  timelineModifiedAfterPlan: false,
  lastJobWasPlanOnly: false,
  editJobId: null,
  editLogOffset: 0,
  editPollTimer: null,
  styleJobId: null,
  styleLogOffset: 0,
  stylePollTimer: null,
  currentStylePayload: null,
};

function $(id) {
  return document.getElementById(id);
}

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtSec(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const m = Math.floor(s / 60);
  const r = Math.floor(s % 60);
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || JSON.stringify(err);
    } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

function showToast(msg) {
  const toast = $("studio-toast");
  $("toast-msg").textContent = msg;
  toast.classList.add("show");
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => toast.classList.remove("show"), 2600);
}

// ===========================================================================
// 2.0-SECOND FOREPLAY SPLASH INTRO
// ===========================================================================

function runIntroSplash() {
  const splash = $("intro-splash");
  if (!splash) return;
  splash.classList.remove("curtain-up");
  const fill = splash.querySelector(".splash-loader-fill");
  if (fill) {
    fill.style.animation = "none";
    void fill.offsetHeight;
    fill.style.animation = "loadFill 1.85s cubic-bezier(0.4, 0, 0.2, 1) forwards";
  }
  setTimeout(() => splash.classList.add("curtain-up"), 1900);
}

$("btn-replay-intro").addEventListener("click", runIntroSplash);
$("btn-replay-logo").addEventListener("click", runIntroSplash);

// ===========================================================================
// PAGE NAVIGATION
// ===========================================================================

function switchPage(pageId) {
  document.querySelectorAll(".page-view").forEach((p) => p.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
  const page = $(`page-${pageId}`);
  const btn = document.querySelector(`.tab-btn[data-page="${pageId}"]`);
  if (page) page.classList.add("active");
  if (btn) btn.classList.add("active");
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchPage(btn.dataset.page));
});
$("btn-return-studio").addEventListener("click", () => switchPage("studio"));
$("btn-goto-planner").addEventListener("click", () => switchPage("planner"));

// ===========================================================================
// HEALTH & WORKSPACE LOADING
// ===========================================================================

async function loadHealth() {
  try {
    const h = await apiJson("/api/health");
    state.health = h;
    const dot = $("header-status-dot");
    const label = $("header-project-name");

    if (h.ffmpeg && h.ollama) {
      dot.className = "status-dot";
      label.textContent = `FFmpeg OK · Ollama (${h.models.length} models)`;
    } else {
      dot.className = "status-dot err";
      label.textContent = `${h.ffmpeg ? "FFmpeg OK" : "No FFmpeg"} · ${h.ollama ? "Ollama OK" : "Ollama Offline"}`;
    }

    const models = h.models && h.models.length ? h.models : [h.config.vision_model, h.config.llm_model];
    populateModelSelect($("cfg-vision-model"), models, h.config.vision_model);
    populateModelSelect($("cfg-llm-model"), models, h.config.llm_model);
  } catch (err) {
    console.error("Health check error:", err);
  }
}

function populateModelSelect(selectEl, models, defaultVal) {
  const unique = Array.from(new Set([defaultVal, ...models].filter(Boolean)));
  selectEl.innerHTML = unique
    .map((m) => `<option value="${esc(m)}" ${m === defaultVal ? "selected" : ""}>${esc(m)}</option>`)
    .join("");
}

async function loadWorkspace() {
  try {
    const ws = await apiJson("/api/workspace/files");
    state.workspace = ws;

    // Default selected paths to first folder (e.g. vari) if none selected yet
    if (state.selectedMediaPaths.size === 0 && ws.folders.length) {
      state.selectedMediaPaths.add(ws.folders[0].path);
    }

    renderMediaBin(ws);

    // Monitor video selector (outputs + raw videos)
    const monSel = $("monitor-source-select");
    const prevMon = monSel.value;
    const allPlayable = [
      ...ws.outputs.map((o) => ({ ...o, group: "Rendered Output" })),
      ...ws.videos.filter((v) => !ws.outputs.some((o) => o.path === v.path)).map((v) => ({ ...v, group: "Raw Clip" })),
    ];
    monSel.innerHTML = `<option value="">Procedural Canvas Preview</option>` +
      allPlayable.map((v) => `<option value="${esc(v.path)}">[${esc(v.group)}] ${esc(v.path)} (${v.size_mb} MB)</option>`).join("");

    if (prevMon && allPlayable.some((v) => v.path === prevMon)) {
      monSel.value = prevMon;
    } else if (!prevMon && ws.outputs.length) {
      const defOut = ws.outputs.find((o) => o.path === "output.mp4") || ws.outputs[0];
      monSel.value = defOut.path;
      loadMonitorVideo(defOut.path, false);
      if (state.clips.length === 0) {
        loadTimelineForVideo(defOut.path, true);
      }
    }

    // Scripts dropdown
    const scriptSel = $("script-file-select");
    scriptSel.innerHTML = `<option value="">Load .txt...</option>` +
      ws.scripts.map((s) => `<option value="${esc(s.path)}">${esc(s.path)}</option>`).join("");
    if (!$("script-textarea").value.trim() && !$("edit-auto-beat").checked) {
      const defScript = ws.scripts.find((s) => s.name === "script.txt") || ws.scripts[0];
      if (defScript) {
        scriptSel.value = defScript.path;
        await loadScriptFile(defScript.path);
      }
    }

    // Style profiles & reference videos
    const profOpts = `<option value="">None (Standard Pacing)</option>` +
      ws.style_profiles.map((p) => `<option value="${esc(p.path)}">${esc(p.path)}</option>`).join("");
    $("edit-style-profile").innerHTML = profOpts;

    $("style-saved-select").innerHTML = `<option value="">Load saved .json...</option>` +
      ws.style_profiles.map((p) => `<option value="${esc(p.path)}">${esc(p.path)}</option>`).join("");

    const vidOpts = ws.videos.map((v) => `<option value="${esc(v.path)}">${esc(v.path)} (${v.size_mb} MB)</option>`).join("");
    $("edit-style-video").innerHTML = `<option value="">None</option>` + vidOpts;
    const prevStyleVid = $("style-video-select").value;
    $("style-video-select").innerHTML = `<option value="">Choose video to analyze...</option>` + vidOpts;
    if (prevStyleVid) {
      $("style-video-select").value = prevStyleVid;
    } else {
      const defRef = ws.videos.find((v) => v.path === "output.mp4") || ws.videos[0];
      if (defRef) $("style-video-select").value = defRef.path;
    }

    // Auto-load output_style.json if present and dashboard is still hidden
    if (!state.currentStylePayload && ws.style_profiles.length) {
      const defProf = ws.style_profiles.find((p) => p.name === "output_style.json") || ws.style_profiles[0];
      if (defProf) {
        $("style-saved-select").value = defProf.path;
        await loadSavedStyleProfile(defProf.path);
      }
    }

    // Music dropdown
    const prevMusic = $("edit-music-select").value;
    $("edit-music-select").innerHTML = `<option value="">No background music</option>` +
      ws.audio.map((a) => `<option value="${esc(a.path)}">${esc(a.path)} (${a.size_mb} MB)</option>`).join("");
    if (prevMusic) $("edit-music-select").value = prevMusic;
  } catch (err) {
    console.error("Workspace load error:", err);
  }
}

function renderMediaBin(ws) {
  const listEl = $("media-bin-list");
  const rows = [];

  ws.folders.forEach((f) => {
    const checked = state.selectedMediaPaths.has(f.path);
    rows.push(`
      <div class="bin-clip-card ${checked ? "checked-clip" : ""}">
        <input type="checkbox" class="media-path-cb" value="${esc(f.path)}" ${checked ? "checked" : ""} title="Include folder in AI Edit" />
        <div class="bin-thumb" style="background:linear-gradient(135deg,#D94E34,#E59A24);">DIR</div>
        <div class="bin-info">
          <h4>${esc(f.name)}/</h4>
          <div class="bin-meta">
            <span>${f.video_count} clips</span>
            <span>·</span>
            <span style="color:var(--vermilion);font-weight:600;">Source Bin</span>
          </div>
        </div>
      </div>
    `);
  });

  ws.videos.forEach((v, idx) => {
    const checked = state.selectedMediaPaths.has(v.path);
    const isOutput = ws.outputs.some((o) => o.path === v.path);
    const bg = isOutput
      ? "linear-gradient(135deg,#1F7A6E,#2B59C3)"
      : idx % 2 === 0
        ? "linear-gradient(135deg,#E59A24,#D94E34)"
        : "linear-gradient(135deg,#2B59C3,#5B3E96)";
    rows.push(`
      <div class="bin-clip-card ${checked ? "checked-clip" : ""}" data-preview="${esc(v.path)}">
        <input type="checkbox" class="media-path-cb" value="${esc(v.path)}" ${checked ? "checked" : ""} title="Include clip in AI Edit" />
        <div class="bin-thumb" style="background:${bg};">${isOutput ? "OUT" : "CLIP"}</div>
        <div class="bin-info">
          <h4 title="${esc(v.path)}">${esc(v.name)}</h4>
          <div class="bin-meta">
            <span>${v.size_mb} MB</span>
            <span>·</span>
            <span style="color:var(--cobalt);font-weight:600;">Preview</span>
          </div>
        </div>
        <button class="bin-add-btn" data-add-path="${esc(v.path)}" type="button" title="Append clip to timeline">+ Add</button>
      </div>
    `);
  });

  $("bin-clip-count").textContent = `${ws.folders.length + ws.videos.length} Items`;
  listEl.innerHTML = rows.length ? rows.join("") : `<div style="color:var(--ink-muted);font-size:0.8rem;text-align:center;padding:20px;">No media found. Import footage above.</div>`;

  listEl.querySelectorAll(".media-path-cb").forEach((cb) => {
    cb.addEventListener("click", (e) => e.stopPropagation());
    cb.addEventListener("change", (e) => {
      if (e.target.checked) state.selectedMediaPaths.add(e.target.value);
      else state.selectedMediaPaths.delete(e.target.value);
      renderMediaBin(state.workspace);
    });
  });

  listEl.querySelectorAll(".bin-add-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      appendClipPathToTimeline(btn.dataset.addPath);
    });
  });

  listEl.querySelectorAll(".bin-clip-card[data-preview]").forEach((card) => {
    card.addEventListener("click", () => {
      const path = card.dataset.preview;
      $("monitor-source-select").value = path;
      loadMonitorVideo(path, true);
      showToast(`Loaded "${path}" into Program Monitor`);
    });
  });
}

async function loadScriptFile(path) {
  if (!path) return;
  try {
    const data = await apiJson(`/api/file/read?path=${encodeURIComponent(path)}`);
    $("script-textarea").value = data.content;
  } catch (err) {
    showToast(`Could not read script: ${err.message}`);
  }
}

// ===========================================================================
// FILE UPLOADS
// ===========================================================================

async function uploadFile(file, kind) {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("kind", kind);
  const res = await fetch("/api/upload", { method: "POST", body: fd });
  if (!res.ok) throw new Error(`Upload failed (${res.status})`);
  return res.json();
}

$("local-video-input").addEventListener("change", async (e) => {
  const files = Array.from(e.target.files || []);
  if (!files.length) return;
  let lastPath = null;
  for (const f of files) {
    const up = await uploadFile(f, "video");
    state.selectedMediaPaths.add(up.path);
    lastPath = up.path;
    appendLog($("edit-console"), `📤 Uploaded video: ${up.path}`);
  }
  await loadWorkspace();
  if (lastPath) {
    $("monitor-source-select").value = lastPath;
    loadMonitorVideo(lastPath, false);
    showToast(`Uploaded ${files.length} clip(s) to workspace`);
  }
  e.target.value = "";
});

$("upload-script-input").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const up = await uploadFile(file, "script");
  if (up.content) {
    $("edit-auto-beat").checked = false;
    $("auto-beat-options").style.display = "none";
    $("script-textarea").disabled = false;
    $("script-textarea").value = up.content;
  }
  await loadWorkspace();
  showToast(`Loaded script "${up.name}"`);
  e.target.value = "";
});

$("upload-audio-input").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const up = await uploadFile(file, "audio");
  await loadWorkspace();
  $("edit-music-select").value = up.path;
  showToast(`Added audio track "${up.name}"`);
  e.target.value = "";
});

$("upload-style-video-input").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const up = await uploadFile(file, "video");
  await loadWorkspace();
  $("style-video-select").value = up.path;
  showToast(`Uploaded style reference "${up.name}"`);
  e.target.value = "";
});

// ===========================================================================
// PROGRAM MONITOR, LUTs, TRANSPORT & PROCEDURAL CANVAS
// ===========================================================================

function loadMonitorVideo(relPath, autoPlay = false, seekSec = 0) {
  const videoEl = $("uploaded-video-el");
  const canvasEl = $("preview-canvas");
  const dlLink = $("download-active-video");
  const capBox = $("dynamic-caption-box");

  if (!relPath) {
    state.activeVideoPath = null;
    videoEl.pause();
    videoEl.removeAttribute("src");
    videoEl.style.display = "none";
    canvasEl.style.display = "block";
    dlLink.style.display = "none";
    capBox.style.display = "block";
    return;
  }

  state.activeVideoPath = relPath;
  const url = `/api/media?path=${encodeURIComponent(relPath)}&t=${Date.now()}`;
  videoEl.src = url;
  videoEl.style.display = "block";
  canvasEl.style.display = "none";
  capBox.style.display = "none";

  dlLink.href = `/api/media?path=${encodeURIComponent(relPath)}`;
  dlLink.download = relPath.split("/").pop();
  dlLink.style.display = "inline-flex";

  videoEl.onloadedmetadata = () => {
    if (videoEl.duration && !Number.isNaN(videoEl.duration)) {
      if (state.clips.length === 0) {
        state.totalDuration = Math.max(10, Math.ceil(videoEl.duration));
        renderTimelineRuler();
      }
      if (seekSec > 0) {
        videoEl.currentTime = Math.min(seekSec, videoEl.duration);
      }
    }
    if (autoPlay) {
      videoEl.play().catch(() => {});
      state.isPlaying = true;
      updatePlayBtnIcon();
    }
  };
}

$("monitor-source-select").addEventListener("change", (e) => {
  const path = e.target.value;
  loadMonitorVideo(path, false);
  if (path) {
    loadTimelineForVideo(path, true);
  }
});

document.querySelectorAll(".aspect-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".aspect-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const frame = $("video-frame-box");
    frame.classList.remove("ratio-9-16", "ratio-1-1");
    if (btn.dataset.ratio === "9:16") frame.classList.add("ratio-9-16");
    if (btn.dataset.ratio === "1:1") frame.classList.add("ratio-1-1");
    showToast(`Monitor Aspect Ratio: ${btn.dataset.ratio}`);
  });
});

$("btn-safe-zones").addEventListener("click", () => {
  state.safeZones = !state.safeZones;
  $("safe-zone-box").classList.toggle("visible", state.safeZones);
});

$("lut-selector").addEventListener("change", (e) => {
  state.activeLut = e.target.value;
  const filters = {
    natural: "none",
    terracotta: "sepia(0.24) saturate(1.22) contrast(1.06)",
    celadon: "hue-rotate(-14deg) saturate(0.92) contrast(1.05)",
    cobalt: "hue-rotate(18deg) contrast(1.12) brightness(0.95)",
  };
  $("uploaded-video-el").style.filter = filters[state.activeLut] || "none";
  showToast(`Applied Color LUT: ${state.activeLut.toUpperCase()}`);
});

function updatePlayBtnIcon() {
  $("play-icon-svg").innerHTML = state.isPlaying
    ? '<rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/>'
    : '<polygon points="5 3 19 12 5 21 5 3"/>';
}

function togglePlayback() {
  const videoEl = $("uploaded-video-el");
  if (state.activeVideoPath) {
    if (videoEl.paused) {
      videoEl.play().catch(() => {});
      state.isPlaying = true;
    } else {
      videoEl.pause();
      state.isPlaying = false;
    }
  } else {
    state.isPlaying = !state.isPlaying;
  }
  updatePlayBtnIcon();
}

function seekToSeconds(sec) {
  state.currentTime = Math.max(0, Math.min(state.totalDuration, sec));
  const videoEl = $("uploaded-video-el");
  if (state.activeVideoPath && videoEl.duration) {
    videoEl.currentTime = Math.min(state.currentTime, videoEl.duration);
  }
  updatePlayheadUI();
}

$("play-pause-btn").addEventListener("click", togglePlayback);
$("btn-seek-start").addEventListener("click", () => seekToSeconds(0));
$("btn-step-back").addEventListener("click", () => seekToSeconds(state.currentTime - 1));
$("btn-step-fwd").addEventListener("click", () => seekToSeconds(state.currentTime + 1));

$("uploaded-video-el").addEventListener("timeupdate", () => {
  const videoEl = $("uploaded-video-el");
  if (state.activeVideoPath) {
    state.currentTime = videoEl.currentTime || 0;
    state.isPlaying = !videoEl.paused;
    updatePlayBtnIcon();
    updatePlayheadUI();
  }
});

function updatePlayheadUI() {
  const px = state.currentTime * PX_PER_SEC;
  $("timeline-playhead").style.left = `${px}px`;
  const mins = Math.floor(state.currentTime / 60);
  const secs = Math.floor(state.currentTime % 60);
  const frames = Math.floor((state.currentTime % 1) * 30);
  const pad = (n) => String(n).padStart(2, "0");
  $("timecode-readout").textContent = `00:${pad(mins)}:${pad(secs)}:${pad(frames)}`;
}

function startCanvasRenderLoop() {
  const canvas = $("preview-canvas");
  const ctx = canvas.getContext("2d");
  let lastTs = performance.now();

  function tick(now) {
    const dt = (now - lastTs) / 1000;
    lastTs = now;

    if (!state.activeVideoPath) {
      if (state.isPlaying) {
        state.currentTime += dt;
        if (state.currentTime > state.totalDuration) state.currentTime = 0;
        updatePlayheadUI();
      }
      drawProceduralScene(ctx, canvas.width, canvas.height, state.currentTime);
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

function drawProceduralScene(ctx, w, h, t) {
  const palettes = {
    natural: ["#231F1D", "#D94E34", "#E59A24"],
    terracotta: ["#2B1814", "#E05A3A", "#F2A93B"],
    celadon: ["#132624", "#1F7A6E", "#6FCF97"],
    cobalt: ["#121B33", "#2B59C3", "#5B3E96"],
  };
  const pal = palettes[state.activeLut] || palettes.natural;

  const grad = ctx.createLinearGradient(0, 0, w, h);
  grad.addColorStop(0, pal[0]);
  grad.addColorStop(1, "#141312");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  for (let i = 0; i < 4; i++) {
    ctx.beginPath();
    const radius = 120 + i * 55 + Math.sin(t * 1.6 + i) * 16;
    const cx = w * 0.5 + Math.cos(t * 0.8 + i * 1.4) * 140;
    const cy = h * 0.46 + Math.sin(t * 1.0 + i) * 55;
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.fillStyle = (i % 2 === 0 ? pal[1] : pal[2]) + "26";
    ctx.fill();
  }

  const activeClip = state.clips.find((c) => (c.track === "V1" || c.track === "V2") && t >= c.start && t <= c.start + c.duration);
  ctx.fillStyle = "rgba(24, 23, 21, 0.72)";
  ctx.fillRect(28, 24, 420, 34);
  ctx.fillStyle = pal[2];
  ctx.fillRect(28, 24, 5, 34);
  ctx.fillStyle = "#FAF8F5";
  ctx.font = "600 13px Inter, sans-serif";
  ctx.fillText(activeClip ? `[${activeClip.track}] ${activeClip.name}` : "CutSense AI Studio — Ready to Preview", 44, 46);
}

// ===========================================================================
// MULTI-TRACK TIMELINE, NON-DESTRUCTIVE EDITING & RENDERING
// ===========================================================================

function getVideoClipsOrdered() {
  return state.clips
    .filter((c) => c.track === "V1" || c.track === "V2")
    .sort((a, b) => a.start - b.start);
}

function repackVideoSequence(markModified = true) {
  if (markModified) state.timelineModifiedAfterPlan = true;
  const vClips = getVideoClipsOrdered();
  let cursor = 0;
  vClips.forEach((c) => {
    const spd = Math.max(0.25, Number(c.speed) || 1.0);
    const rawDur = Math.max(0.5, (Number(c.sourceEnd) || 0) - (Number(c.sourceStart) || 0));
    c.duration = rawDur / spd;
    c.start = cursor;
    cursor += c.duration;
  });

  // Update audio stem spans (A1 dialogue + A2 music if chosen) to match packed video timeline
  const rawAudioMode = $("edit-raw-audio-mode") ? $("edit-raw-audio-mode").value : "ask";
  const isMutedRaw = rawAudioMode === "mute";
  const musicPath = $("edit-music-select") ? $("edit-music-select").value : "";
  const nonAudio = state.clips.filter((c) => c.track !== "A1" && c.track !== "A2");
  if (vClips.length > 0 && cursor > 0) {
    nonAudio.push({
      id: `a1_${Date.now()}`,
      track: "A1",
      name: isMutedRaw ? "Raw Video Audio [MUTED]" : "Composite Dialogue / Source Audio",
      start: 0,
      duration: cursor,
      desc: isMutedRaw ? "Raw clip audio will be muted during render" : "Preserved original clip dialogue stem",
    });
    if (musicPath) {
      nonAudio.push({
        id: `a2_${Date.now()}`,
        track: "A2",
        name: musicPath.split("/").pop(),
        start: 0,
        duration: cursor,
        desc: `Background music mixed at volume ${$("edit-music-vol").value}`,
      });
    }
    state.clips = nonAudio;
  } else if (vClips.length === 0) {
    state.clips = [];
  }

  state.totalDuration = Math.max(24, Math.ceil(cursor));
  $("badge-studio").textContent = `${vClips.length} Cuts`;
  renderTimelineRuler();
  renderTimelineClips();

  // Keep AI Planner EDL table synchronized with manual timeline edits
  const instructions = vClips.map((c, idx) => ({
    order: idx + 1,
    source_file: c.isBlank ? "__BLANK__" : c.sourceFile,
    source_start: Number(c.sourceStart) || 0,
    source_end: Number(c.sourceEnd) || 5,
    script_section: c.name,
    reason: c.desc || "",
    is_placeholder: Boolean(c.isBlank),
    volume: Number(c.volume ?? 1.0),
    speed: Number(c.speed ?? 1.0),
    scale: Number(c.scale ?? 1.0),
  }));
  renderEdlTable({ instructions });
  if (markModified) scheduleTimelineScriptRefresh(instructions);
}

let _scriptRefreshTimer = null;
function scheduleTimelineScriptRefresh(instructions) {
  if (_scriptRefreshTimer) clearTimeout(_scriptRefreshTimer);
  if (!instructions || !instructions.length) return;
  _scriptRefreshTimer = setTimeout(async () => {
    try {
      const res = await apiJson("/api/timeline/script", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          instructions,
          script_text: $("script-textarea") ? $("script-textarea").value.trim() : "",
        }),
      });
      if (res.end_script) {
        $("end-script-textarea").value = res.end_script;
        const pill = $("end-script-status");
        if (pill) {
          pill.textContent = "Updated From Timeline Edits";
          pill.style.background = "var(--marigold-soft)";
          pill.style.color = "#8A5808";
        }
      }
    } catch (_) {}
  }, 450);
}

async function loadTimelineForVideo(relPath, silent = false) {
  if (!relPath) return;
  try {
    const data = await apiJson(`/api/timeline/plan?path=${encodeURIComponent(relPath)}`);
    populateTimelineFromPlan({ instructions: data.instructions || [] });
    state.timelineModifiedAfterPlan = false;
    if (data.end_script) {
      $("end-script-textarea").value = data.end_script;
      const pill = $("end-script-status");
      if (pill) {
        pill.textContent = data.source === "saved_edl" ? "Loaded Saved Edit Plan" : "Detected From Video";
        pill.style.background = "var(--jade-soft)";
        pill.style.color = "var(--jade)";
      }
    }
    if (!silent) {
      const label = data.source === "saved_edl" ? "saved non-destructive EDL" : "optical cut detection";
      showToast(`Loaded ${(data.instructions || []).length} cuts (${label}) from ${relPath}`);
    }
  } catch (err) {
    if (!silent) showToast(`Could not load timeline: ${err.message}`);
  }
}

async function inspectVideoIntoTimeline(relPath, silent = false) {
  if (!relPath) return;
  try {
    if (!silent) showToast(`Detecting optical cuts in ${relPath}...`);
    const data = await apiJson(`/api/timeline/inspect?path=${encodeURIComponent(relPath)}`);
    populateTimelineFromPlan({ instructions: data.instructions || [] });
    state.timelineModifiedAfterPlan = false;
    if (!silent) showToast(`Loaded ${(data.instructions || []).length} cuts from ${relPath}`);
  } catch (err) {
    if (!silent) showToast(`Could not inspect timeline: ${err.message}`);
  }
}

async function appendClipPathToTimeline(relPath) {
  if (!relPath) return;
  let dur = 5.0;
  try {
    const info = await apiJson(`/api/timeline/inspect?path=${encodeURIComponent(relPath)}`);
    if (info.duration && info.duration > 0.5) {
      dur = Math.min(8.0, Number(info.duration));
    }
  } catch (_) {}

  const id = `cut_${Date.now()}_${Math.floor(Math.random() * 1000)}`;
  state.clips.push({
    id,
    track: "V1",
    name: relPath.split("/").pop(),
    start: 0,
    duration: dur,
    isBlank: false,
    sourceFile: relPath,
    sourceStart: 0.0,
    sourceEnd: dur,
    volume: 1.0,
    speed: 1.0,
    scale: 1.0,
    desc: `Added from Media Bin (${relPath})`,
  });
  repackVideoSequence();
  selectTimelineClip(id);
  showToast(`Added "${relPath.split("/").pop()}" to timeline`);
}

function renderTimelineRuler() {
  const ruler = $("timeline-ruler");
  const maxS = Math.max(24, Math.ceil(state.totalDuration));
  const widthPx = Math.max(1200, (maxS + 2) * PX_PER_SEC);
  ruler.style.width = `${widthPx}px`;
  ["V2", "V1", "A1", "A2"].forEach((tr) => {
    const lane = $(`lane-${tr}`);
    if (lane) lane.style.width = `${widthPx}px`;
  });

  let html = "";
  const step = maxS > 90 ? 5 : maxS > 40 ? 2 : 1;
  for (let s = 0; s <= maxS; s += step) {
    html += `<div class="ruler-tick" style="left:${s * PX_PER_SEC}px;">${fmtSec(s)}</div>`;
  }
  ruler.innerHTML = html;
}

$("timeline-ruler").addEventListener("click", (e) => {
  const rect = e.currentTarget.getBoundingClientRect();
  seekToSeconds((e.clientX - rect.left) / PX_PER_SEC);
});

function renderTimelineClips() {
  ["V2", "V1", "A1", "A2"].forEach((track) => {
    const lane = $(`lane-${track}`);
    const trackClips = state.clips.filter((c) => c.track === track);
    lane.innerHTML = trackClips.map((c) => {
      const left = c.start * PX_PER_SEC;
      const width = Math.max(30, c.duration * PX_PER_SEC);
      const selClass = c.id === state.selectedClipId ? "selected" : "";
      const trackClass = c.isBlank ? "clip-blank" : `clip-${track.toLowerCase()}`;
      const handles = (track === "V1" || track === "V2")
        ? `<div class="trim-handle-l" data-trim="left" title="Drag to trim In point"></div><div class="trim-handle-r" data-trim="right" title="Drag to trim Out point"></div>`
        : "";
      return `
        <div class="timeline-clip ${trackClass} ${selClass}"
             style="left:${left}px;width:${width}px;"
             data-clip-id="${esc(c.id)}"
             title="${esc(c.name)} (${c.duration.toFixed(1)}s)">
          ${handles}
          <span style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;pointer-events:none;">${esc(c.name)}</span>
          <span style="font-family:var(--font-mono);font-size:0.65rem;opacity:0.75;pointer-events:none;">${c.duration.toFixed(1)}s</span>
        </div>
      `;
    }).join("");

    lane.querySelectorAll(".timeline-clip").forEach((el) => {
      const clipId = el.dataset.clipId;
      el.addEventListener("click", () => selectTimelineClip(clipId, true));

      el.querySelectorAll("[data-trim]").forEach((handle) => {
        handle.addEventListener("mousedown", (ev) => {
          ev.stopPropagation();
          startClipTrimDrag(ev, clipId, handle.dataset.trim);
        });
      });
    });
  });
}

function startClipTrimDrag(startEv, clipId, side) {
  const clip = state.clips.find((c) => c.id === clipId);
  if (!clip) return;
  selectTimelineClip(clipId);

  const startX = startEv.clientX;
  const origIn = Number(clip.sourceStart) || 0;
  const origOut = Number(clip.sourceEnd) || (origIn + clip.duration);

  const onMove = (ev) => {
    const deltaSec = (ev.clientX - startX) / PX_PER_SEC;
    if (side === "left") {
      const maxIn = origOut - 0.5;
      clip.sourceStart = Math.max(0, Math.min(maxIn, Number((origIn + deltaSec).toFixed(2))));
    } else {
      const minOut = origIn + 0.5;
      clip.sourceEnd = Math.max(minOut, Number((origOut + deltaSec).toFixed(2)));
    }
    repackVideoSequence();
    selectTimelineClip(clipId);
  };

  const onUp = () => {
    window.removeEventListener("mousemove", onMove);
    window.removeEventListener("mouseup", onUp);
    showToast(`Trimmed "${clip.name}" to [${clip.sourceStart.toFixed(1)}s – ${clip.sourceEnd.toFixed(1)}s]`);
  };

  window.addEventListener("mousemove", onMove);
  window.addEventListener("mouseup", onUp);
}

function selectTimelineClip(clipId, seekMonitor = false) {
  state.selectedClipId = clipId;
  renderTimelineClips();
  const clip = state.clips.find((c) => c.id === clipId);
  if (!clip) return;
  if (seekMonitor && (clip.track === "V1" || clip.track === "V2") && state.activeVideoPath && state.activeVideoPath !== clip.sourceFile) {
    seekToSeconds(clip.start);
  }
  $("insp-track-tag").textContent = clip.track;
  $("insp-clip-name").value = clip.name;
  $("insp-source-range").textContent = clip.sourceFile
    ? `${clip.sourceFile} [${Number(clip.sourceStart || 0).toFixed(1)}s – ${Number(clip.sourceEnd || 0).toFixed(1)}s]`
    : `Timeline ${clip.start.toFixed(1)}s – ${(clip.start + clip.duration).toFixed(1)}s`;
  $("insp-in-time").value = Number(clip.sourceStart || 0).toFixed(1);
  $("insp-out-time").value = Number(clip.sourceEnd || clip.duration || 5).toFixed(1);

  const scalePct = Math.round((Number(clip.scale) || 1.0) * 100);
  const volPct = Math.round((Number(clip.volume ?? 1.0)) * 100);
  const speedPct = Math.round((Number(clip.speed) || 1.0) * 100);
  $("insp-scale-slider").value = scalePct;
  $("insp-scale-val").textContent = `${scalePct}%`;
  $("insp-gain-slider").value = volPct;
  $("insp-gain-val").textContent = `${volPct}%`;
  $("insp-speed-slider").value = speedPct;
  $("insp-speed-val").textContent = `${(speedPct / 100).toFixed(2)}x`;

  $("insp-ai-desc").textContent = clip.desc || "Segment on CutSense timeline.";
}

$("insp-clip-name").addEventListener("input", (e) => {
  const clip = state.clips.find((c) => c.id === state.selectedClipId);
  if (clip) {
    clip.name = e.target.value;
    renderTimelineClips();
  }
});

$("insp-in-time").addEventListener("change", (e) => {
  const clip = state.clips.find((c) => c.id === state.selectedClipId);
  if (!clip || (clip.track !== "V1" && clip.track !== "V2")) return;
  const val = Math.max(0, Number(e.target.value) || 0);
  clip.sourceStart = Math.min(val, (Number(clip.sourceEnd) || 1) - 0.5);
  repackVideoSequence();
  selectTimelineClip(clip.id);
});

$("insp-out-time").addEventListener("change", (e) => {
  const clip = state.clips.find((c) => c.id === state.selectedClipId);
  if (!clip || (clip.track !== "V1" && clip.track !== "V2")) return;
  const val = Number(e.target.value) || 1;
  clip.sourceEnd = Math.max((Number(clip.sourceStart) || 0) + 0.5, val);
  repackVideoSequence();
  selectTimelineClip(clip.id);
});

$("insp-scale-slider").addEventListener("input", (e) => {
  const pct = Number(e.target.value);
  $("insp-scale-val").textContent = `${pct}%`;
  $("uploaded-video-el").style.transform = `scale(${pct / 100})`;
  const clip = state.clips.find((c) => c.id === state.selectedClipId);
  if (clip) clip.scale = pct / 100;
});

$("insp-gain-slider").addEventListener("input", (e) => {
  const pct = Number(e.target.value);
  $("insp-gain-val").textContent = `${pct}%`;
  $("uploaded-video-el").volume = Math.max(0, Math.min(1, pct / 100));
  const clip = state.clips.find((c) => c.id === state.selectedClipId);
  if (clip) clip.volume = pct / 100;
});

$("insp-speed-slider").addEventListener("input", (e) => {
  const rate = Number(e.target.value) / 100;
  $("insp-speed-val").textContent = `${rate.toFixed(2)}x`;
  $("uploaded-video-el").playbackRate = rate;
  const clip = state.clips.find((c) => c.id === state.selectedClipId);
  if (clip && (clip.track === "V1" || clip.track === "V2")) {
    clip.speed = rate;
    repackVideoSequence();
    selectTimelineClip(clip.id);
  }
});

$("btn-preview-selected-cut").addEventListener("click", () => {
  const clip = state.clips.find((c) => c.id === state.selectedClipId);
  if (!clip || !clip.sourceFile || clip.isBlank) {
    showToast("Select a real source cut on V1 to preview");
    return;
  }
  $("monitor-source-select").value = clip.sourceFile;
  loadMonitorVideo(clip.sourceFile, true, clip.sourceStart || 0);
  showToast(`Previewing ${clip.sourceFile} at ${Number(clip.sourceStart || 0).toFixed(1)}s`);
});

function moveSelectedClip(delta) {
  const vClips = getVideoClipsOrdered();
  const idx = vClips.findIndex((c) => c.id === state.selectedClipId);
  if (idx === -1) {
    showToast("Select a video cut on V1/V2 first");
    return;
  }
  const targetIdx = idx + delta;
  if (targetIdx < 0 || targetIdx >= vClips.length) return;

  // Swap start order and repack
  const tempStart = vClips[idx].start;
  vClips[idx].start = vClips[targetIdx].start + (delta > 0 ? 0.01 : -0.01);
  vClips[targetIdx].start = tempStart;
  repackVideoSequence();
  selectTimelineClip(vClips[idx].id);
  showToast(`Moved "${vClips[idx].name}" ${delta < 0 ? "earlier" : "later"}`);
}

$("btn-move-left").addEventListener("click", () => moveSelectedClip(-1));
$("btn-move-right").addEventListener("click", () => moveSelectedClip(1));

function splitClipAtPlayhead() {
  const t = state.currentTime;
  const target = state.clips.find((c) => (c.track === "V1" || c.track === "V2") && c.id === state.selectedClipId && t > c.start + 0.3 && t < c.start + c.duration - 0.3)
    || state.clips.find((c) => (c.track === "V1" || c.track === "V2") && t > c.start + 0.3 && t < c.start + c.duration - 0.3);
  if (!target) {
    showToast("Move playhead inside a V1/V2 clip to Razor Split");
    return;
  }

  const spd = Math.max(0.25, Number(target.speed) || 1.0);
  const firstTimelineDur = t - target.start;
  const splitSourceOffset = firstTimelineDur * spd;
  const origSourceStart = Number(target.sourceStart) || 0;
  const origSourceEnd = Number(target.sourceEnd) || (origSourceStart + target.duration * spd);
  const splitPointSrc = origSourceStart + splitSourceOffset;

  target.sourceEnd = Number(splitPointSrc.toFixed(2));
  const rightHalf = {
    ...target,
    id: `cut_${Date.now()}`,
    name: `${target.name} (Pt 2)`,
    start: t + 0.001,
    sourceStart: Number(splitPointSrc.toFixed(2)),
    sourceEnd: Number(origSourceEnd.toFixed(2)),
  };
  state.clips.push(rightHalf);
  repackVideoSequence();
  selectTimelineClip(rightHalf.id);
  showToast(`Split "${target.name}" at ${t.toFixed(2)}s`);
}

$("btn-razor-tool").addEventListener("click", splitClipAtPlayhead);

$("btn-ripple-delete").addEventListener("click", () => {
  const idx = state.clips.findIndex((c) => c.id === state.selectedClipId && (c.track === "V1" || c.track === "V2"));
  if (idx === -1) {
    showToast("Select a clip on V1 or V2 to delete");
    return;
  }
  const removed = state.clips.splice(idx, 1)[0];
  repackVideoSequence();
  const nextFirst = getVideoClipsOrdered()[0];
  if (nextFirst) selectTimelineClip(nextFirst.id);
  showToast(`Ripple deleted "${removed.name}"`);
});

$("btn-add-blank").addEventListener("click", () => {
  const id = `blank_${Date.now()}`;
  state.clips.push({
    id,
    track: "V2",
    name: "Blank Placeholder",
    start: state.totalDuration + 1,
    duration: 3.0,
    isBlank: true,
    sourceFile: "",
    sourceStart: 0.0,
    sourceEnd: 3.0,
    volume: 1.0,
    speed: 1.0,
    scale: 1.0,
    desc: "Manual 3.0s blank black-screen placeholder",
  });
  repackVideoSequence();
  selectTimelineClip(id);
  showToast("Added 3.0s blank placeholder to timeline");
});

$("btn-inspect-monitor").addEventListener("click", () => {
  const path = $("monitor-source-select").value || state.activeVideoPath;
  if (!path) {
    showToast("Select a video in the Program Monitor dropdown first");
    return;
  }
  inspectVideoIntoTimeline(path, false);
});

$("btn-auto-duck").addEventListener("click", () => {
  switchPage("planner");
  showToast("Configure background music volume & fades in AI Planner");
});

async function renderTimelineChanges() {
  const vClips = getVideoClipsOrdered();
  if (!vClips.length) {
    showToast("Timeline is empty — add clips or run AI Edit first");
    return;
  }

  const keepRawAudio = await resolveKeepRawAudioChoice();
  if (keepRawAudio === null) return;

  let outName = $("cfg-output").value.trim() || "output_timeline_edit.mp4";
  if (!outName.toLowerCase().endsWith(".mp4")) outName += ".mp4";
  if (state.activeVideoPath && outName === state.activeVideoPath) {
    const stem = outName.replace(/\.mp4$/i, "").replace(/_edited(_\d+)?$/i, "");
    outName = `${stem}_edited.mp4`;
    $("cfg-output").value = outName;
  }
  const instructions = vClips.map((c, idx) => ({
    order: idx + 1,
    source_file: c.isBlank ? "__BLANK__" : c.sourceFile,
    source_start: Number(c.sourceStart) || 0,
    source_end: Math.max((Number(c.sourceStart) || 0) + 0.5, Number(c.sourceEnd) || 5),
    script_section: c.name || `Cut ${idx + 1}`,
    reason: c.desc || "Timeline edit",
    is_placeholder: Boolean(c.isBlank),
    volume: Number(c.volume ?? 1.0),
    speed: Number(c.speed ?? 1.0),
    scale: Number(c.scale ?? 1.0),
  }));

  $("btn-render-timeline").disabled = true;
  $("btn-render-timeline").textContent = "Rendering...";
  $("header-status-dot").className = "status-dot running";
  showToast(`Rendering ${instructions.length} edited cuts to ${outName}...`);

  try {
    const res = await apiJson("/api/timeline/render", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        instructions,
        output_path: outName,
        script_text: $("script-textarea") ? $("script-textarea").value.trim() : "",
        music_path: $("edit-music-select").value || null,
        music_volume: Number($("edit-music-vol").value),
        music_fade_in: Number($("edit-fade-in").value) || 2.0,
        music_fade_out: Number($("edit-fade-out").value) || 3.0,
        music_loop: $("edit-music-loop").checked,
        keep_raw_audio: keepRawAudio,
      }),
    });

    const jobId = res.job_id;
    let offset = 0;
    const pollIv = setInterval(async () => {
      try {
        const job = await apiJson(`/api/jobs/${jobId}?since=${offset}`);
        offset = job.next_offset;
        if (job.logs && job.logs.length) {
          job.logs.forEach((ln) => appendLog($("edit-console"), ln));
        }
        if (job.status === "completed") {
          clearInterval(pollIv);
          $("btn-render-timeline").disabled = false;
          $("btn-render-timeline").textContent = "Render Timeline Edits";
          $("header-status-dot").className = "status-dot";
          state.timelineModifiedAfterPlan = false;
          if (job.end_script) {
            $("end-script-textarea").value = job.end_script;
            const pill = $("end-script-status");
            if (pill) {
              pill.textContent = "Committed & Rendered";
              pill.style.background = "var(--jade-soft)";
              pill.style.color = "var(--jade)";
            }
          }
          await loadWorkspace();
          if (job.output_path) {
            $("monitor-source-select").value = job.output_path;
            loadMonitorVideo(job.output_path, true);
          }
          showToast(`Timeline rendered to ${job.output_path || outName}!`);
        } else if (job.status === "failed") {
          clearInterval(pollIv);
          $("btn-render-timeline").disabled = false;
          $("btn-render-timeline").textContent = "Render Timeline Edits";
          $("header-status-dot").className = "status-dot err";
          showToast(`Render failed: ${job.error || "check console"}`);
        }
      } catch (e) {
        clearInterval(pollIv);
        $("btn-render-timeline").disabled = false;
        $("btn-render-timeline").textContent = "Render Timeline Edits";
      }
    }, 1000);
  } catch (err) {
    $("btn-render-timeline").disabled = false;
    $("btn-render-timeline").textContent = "Render Timeline Edits";
    $("header-status-dot").className = "status-dot err";
    showToast(`Render failed: ${err.message}`);
  }
}

$("btn-render-timeline").addEventListener("click", renderTimelineChanges);

function populateTimelineFromPlan(plan) {
  const instructions = plan.instructions || [];
  const nextClips = [];
  let cursor = 0;

  instructions.forEach((instr, idx) => {
    const srcStart = Number(instr.source_start) || 0;
    const srcEnd = Math.max(srcStart + 0.5, Number(instr.source_end) || (srcStart + 4));
    const speed = Math.max(0.25, Number(instr.speed) || 1.0);
    const dur = (srcEnd - srcStart) / speed;
    const isBlank = Boolean(instr.is_placeholder || (instr.source_file || "").includes("__BLANK__"));
    const srcRel = toWorkspaceRel(instr.source_file);
    nextClips.push({
      id: `plan_${idx}_${Date.now()}`,
      track: isBlank ? "V2" : "V1",
      name: instr.script_section || (isBlank ? "Blank Placeholder" : srcRel.split("/").pop()),
      start: cursor,
      duration: dur,
      isBlank,
      sourceFile: isBlank ? "" : srcRel,
      sourceStart: srcStart,
      sourceEnd: srcEnd,
      volume: Number(instr.volume ?? 1.0),
      speed,
      scale: Number(instr.scale ?? 1.0),
      desc: instr.reason || "",
    });
    cursor += dur;
  });

  if (cursor > 0) {
    const isMutedRaw = $("edit-raw-audio-mode") && $("edit-raw-audio-mode").value === "mute";
    nextClips.push({
      id: `a1_${Date.now()}`,
      track: "A1",
      name: isMutedRaw ? "Raw Video Audio [MUTED]" : "Composite Dialogue / Source Audio",
      start: 0,
      duration: cursor,
      desc: isMutedRaw ? "Raw clip audio will be muted during render" : "Preserved original clip dialogue stem",
    });
    const musicPath = $("edit-music-select").value;
    if (musicPath) {
      nextClips.push({
        id: `a2_${Date.now()}`,
        track: "A2",
        name: musicPath.split("/").pop(),
        start: 0,
        duration: cursor,
        desc: `Background music mixed at volume ${$("edit-music-vol").value}`,
      });
    }
  }

  state.clips = nextClips;
  state.timelineModifiedAfterPlan = false;
  state.totalDuration = Math.max(24, Math.ceil(cursor));
  $("badge-studio").textContent = `${instructions.length} Cuts`;
  renderTimelineRuler();
  renderTimelineClips();
  renderEdlTable({ instructions });
  if (nextClips[0]) selectTimelineClip(nextClips[0].id, false);
}

function toWorkspaceRel(pathStr) {
  if (!pathStr) return "";
  const norm = String(pathStr).replace(/\\/g, "/");
  const ediIdx = norm.lastIndexOf("/edi/");
  if (ediIdx !== -1) return norm.slice(ediIdx + 5);
  const idx = norm.indexOf("/vari/");
  if (idx !== -1) return norm.slice(idx + 1);
  if (norm.includes("edi_temp/")) return norm.slice(norm.indexOf("edi_temp/"));
  if (!/^[A-Za-z]:\//.test(norm) && !norm.startsWith("/")) return norm;
  return norm.split("/").pop();
}

// ===========================================================================
// PAGE 2: INGEST & MULTIMODAL RAG
// ===========================================================================

async function loadCachedFootage() {
  try {
    const data = await apiJson("/api/footage/scenes");
    state.cachedClips = data.clips || [];
    state.cachedScenes = state.cachedClips.flatMap((c) => c.scenes);
    $("badge-ingest").textContent = `${data.total_scenes} Shots`;
    $("rag-library-stats").textContent = `${data.total_scenes} scenes · ${data.total_clips} clips`;

    const filterEl = $("ingest-clip-filter");
    filterEl.innerHTML = `<option value="">All Clips (${state.cachedClips.length})</option>` +
      state.cachedClips.map((c) => `<option value="${esc(c.source)}">${esc(c.source)} (${c.scenes.length})</option>`).join("");

    renderRagShotCards(state.cachedScenes);
    renderIngestSceneLog(state.cachedScenes);
  } catch (err) {
    $("rag-library-stats").textContent = "Cache unavailable";
  }
}

function renderRagShotCards(scenes) {
  const grid = $("rag-results-grid");
  if (!scenes || !scenes.length) {
    grid.innerHTML = `<div style="grid-column:1/-1;color:var(--ink-muted);font-size:0.84rem;padding:18px;text-align:center;">No cached scenes found yet. Run a Dry Run or Edit Pipeline to index clips.</div>`;
    return;
  }

  const grads = [
    "linear-gradient(135deg,#D94E34,#E59A24)",
    "linear-gradient(135deg,#1F7A6E,#2B59C3)",
    "linear-gradient(135deg,#2B59C3,#5B3E96)",
    "linear-gradient(135deg,#E59A24,#D94E34)",
  ];

  grid.innerHTML = scenes.map((s, idx) => {
    const src = s.source_rel || toWorkspaceRel(s.source_file);
    const clipName = src.split("/").pop();
    return `
      <div class="rag-shot-card">
        <div class="rag-shot-banner" style="background:${grads[idx % grads.length]};">
          <span class="similarity-badge">${esc(clipName)}</span>
          <span class="similarity-badge">${Number(s.start_time).toFixed(1)}s – ${Number(s.end_time).toFixed(1)}s</span>
        </div>
        <div class="rag-shot-body">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px;">
            <strong style="font-size:0.8rem;">Scene #${s.scene_id}</strong>
            ${s.mood ? `<span class="tag-chip" style="background:var(--indigo-soft);color:var(--indigo);">${esc(s.mood)}</span>` : ""}
          </div>
          <p>${esc(s.visual_description)}</p>
          ${s.dialogue ? `<p style="color:var(--jade);font-style:italic;">"${esc(s.dialogue)}"</p>` : ""}
          <button class="btn btn-ghost btn-jump-rag" data-src="${esc(src)}" data-start="${Number(s.start_time) || 0}" style="width:100%;padding:5px;font-size:0.74rem;margin-top:auto;" type="button">
            Preview in Studio NLE
          </button>
        </div>
      </div>
    `;
  }).join("");

  grid.querySelectorAll(".btn-jump-rag").forEach((btn) => {
    btn.addEventListener("click", () => {
      switchPage("studio");
      $("monitor-source-select").value = btn.dataset.src;
      loadMonitorVideo(btn.dataset.src, true, Number(btn.dataset.start) || 0);
      showToast(`Jumped to ${btn.dataset.src} at ${Number(btn.dataset.start).toFixed(1)}s`);
    });
  });
}

function renderIngestSceneLog(scenes) {
  const box = $("transcript-box");
  if (!scenes || !scenes.length) {
    box.innerHTML = `<div style="color:var(--ink-muted);">No analyzed scenes or dialogue segments cached yet.</div>`;
    return;
  }
  box.innerHTML = scenes.map((s) => {
    const src = s.source_rel || toWorkspaceRel(s.source_file);
    return `
      <div class="scene-log-item" data-src="${esc(src)}" data-start="${Number(s.start_time) || 0}">
        <div style="display:flex;justify-content:space-between;font-family:var(--font-mono);font-size:0.72rem;color:var(--cobalt);margin-bottom:3px;">
          <span>${esc(src)}</span>
          <span>${Number(s.start_time).toFixed(1)}s – ${Number(s.end_time).toFixed(1)}s</span>
        </div>
        <div style="font-size:0.79rem;color:var(--ink-primary);">${esc(s.visual_description)}</div>
        ${s.dialogue ? `<div style="font-size:0.77rem;color:var(--jade);margin-top:3px;">Dialogue: "${esc(s.dialogue)}"</div>` : ""}
      </div>
    `;
  }).join("");

  box.querySelectorAll(".scene-log-item").forEach((el) => {
    el.addEventListener("click", () => {
      switchPage("studio");
      $("monitor-source-select").value = el.dataset.src;
      loadMonitorVideo(el.dataset.src, true, Number(el.dataset.start) || 0);
    });
  });
}

$("ingest-clip-filter").addEventListener("change", (e) => {
  const val = e.target.value;
  const filtered = val ? state.cachedScenes.filter((s) => (s.source_rel || toWorkspaceRel(s.source_file)) === val) : state.cachedScenes;
  renderIngestSceneLog(filtered);
});

async function runRagSearch() {
  const q = $("rag-query-input").value.trim();
  if (!q) {
    renderRagShotCards(state.cachedScenes);
    return;
  }
  $("btn-rag-search").disabled = true;
  try {
    const res = await apiJson("/api/rag/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q, top_k: 9 }),
    });
    renderRagShotCards(res.matches || []);
    showToast(`Found ${(res.matches || []).length} semantic match(es)`);
  } catch (err) {
    showToast(`RAG search error: ${err.message}`);
  } finally {
    $("btn-rag-search").disabled = false;
  }
}

$("btn-rag-search").addEventListener("click", runRagSearch);
$("rag-query-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") runRagSearch();
});
$("btn-rag-show-all").addEventListener("click", () => renderRagShotCards(state.cachedScenes));

// ===========================================================================
// PAGE 3: STYLE DNA ANALYZER
// ===========================================================================

$("btn-analyze-style").addEventListener("click", async () => {
  const videoPath = $("style-video-select").value;
  if (!videoPath) {
    showToast("Select or upload a reference video first");
    return;
  }
  $("btn-analyze-style").disabled = true;
  $("style-progress-card").style.display = "block";
  $("style-console").textContent = "Starting motion-adaptive style analysis...";
  $("style-stage-pill").textContent = "Running...";

  const fpsVal = $("style-fps").value ? Number($("style-fps").value) : null;
  try {
    const res = await apiJson("/api/style/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_path: videoPath,
        fps: fpsVal,
        vision_model: $("cfg-vision-model").value || null,
        llm_model: $("cfg-llm-model").value || null,
        no_cache: $("style-no-cache").checked,
      }),
    });
    state.styleJobId = res.job_id;
    state.styleLogOffset = 0;
    if (state.stylePollTimer) clearInterval(state.stylePollTimer);
    state.stylePollTimer = setInterval(pollStyleJob, 1000);
    await pollStyleJob();
  } catch (err) {
    showToast(`Style analysis error: ${err.message}`);
    $("btn-analyze-style").disabled = false;
  }
});

async function pollStyleJob() {
  if (!state.styleJobId) return;
  try {
    const data = await apiJson(`/api/jobs/${state.styleJobId}?since=${state.styleLogOffset}`);
    state.styleLogOffset = data.next_offset;
    if (data.logs && data.logs.length) {
      data.logs.forEach((line) => appendLog($("style-console"), line));
    }

    if (data.status === "completed" && data.result) {
      clearInterval(state.stylePollTimer);
      state.stylePollTimer = null;
      $("btn-analyze-style").disabled = false;
      $("style-stage-pill").textContent = "Complete";
      renderStyleDashboard(data.result);
      await loadWorkspace();
      await loadCachedFootage();
      showToast("Style DNA & reference scene breakdown complete");
    } else if (data.status === "failed") {
      clearInterval(state.stylePollTimer);
      state.stylePollTimer = null;
      $("btn-analyze-style").disabled = false;
      $("style-stage-pill").textContent = "Failed";
      appendLog($("style-console"), `\n❌ Error: ${data.error}`);
    }
  } catch (err) {
    console.error("Style poll error:", err);
  }
}

async function loadSavedStyleProfile(path) {
  if (!path) return;
  try {
    const data = await apiJson(`/api/style/load?path=${encodeURIComponent(path)}`);
    renderStyleDashboard({ style: data.style, markdown_report: data.markdown_report, json_path: data.path });
  } catch (err) {
    showToast(`Failed to load profile: ${err.message}`);
  }
}

$("style-saved-select").addEventListener("change", (e) => loadSavedStyleProfile(e.target.value));

function renderStyleDashboard(payload) {
  state.currentStylePayload = payload;
  const style = payload.style;
  const m = style.editing_metrics || {};

  $("style-empty-banner").style.display = "none";
  $("style-dashboard").style.display = "flex";
  $("btn-apply-style").style.display = payload.json_path ? "inline-flex" : "none";
  $("style-source-name").textContent = `Source: ${style.source_video || payload.json_path || "Reference Video"}`;
  $("style-summary-text").textContent = style.summary || "No executive summary recorded.";

  if (m.cuts_per_minute) {
    $("badge-style").textContent = `${Number(m.cuts_per_minute).toFixed(1)} CPM`;
  }

  const tCounts = m.transition_counts || {};
  const totalTr = Object.values(tCounts).reduce((a, b) => a + b, 0);
  const trSub = Object.entries(tCounts).map(([k, v]) => `${k}: ${v}`).join(", ") || "Hard-cut baseline";

  const kpis = [
    { label: "Avg Shot Length", val: `${(m.average_shot_length_sec || 0).toFixed(2)}s`, sub: m.pacing_category || "Standard" },
    { label: "Cuts Per Minute", val: `${(m.cuts_per_minute || 0).toFixed(1)}`, sub: `${m.shot_count || 0} shots (${(m.total_duration_sec || 0).toFixed(0)}s)` },
    { label: "Fast Cuts (<1s / <2s)", val: `${m.fast_cuts_under_1s || 0} / ${m.fast_cuts_under_2s || 0}`, sub: `Avg motion: ${(m.avg_motion_score || 0).toFixed(2)}` },
    { label: "Transitions", val: `${totalTr}`, sub: trSub },
    { label: "Speech Coverage", val: `${((m.speech_coverage_ratio || 0) * 100).toFixed(0)}%`, sub: `${Math.round(m.words_per_minute || 0)} WPM` },
  ];
  $("style-kpis").innerHTML = kpis.map((k) => `
    <div class="metric-tile">
      <div class="m-label">${esc(k.label)}</div>
      <div class="m-val">${esc(k.val)}</div>
      <div class="m-sub">${esc(k.sub)}</div>
    </div>
  `).join("");

  // Bar chart combining Shot Scale + Camera Motion distributions
  const distEntries = [
    ...Object.entries(m.shot_scale_distribution || {}).map(([k, v]) => ({ label: k.replace(/_/g, " "), val: v })),
    ...Object.entries(m.camera_motion_distribution || {}).map(([k, v]) => ({ label: k.replace(/_/g, " "), val: v })),
  ].filter((d) => d.val > 0);
  const maxV = Math.max(1, ...distEntries.map((d) => d.val));
  $("pacing-bars-container").innerHTML = distEntries.length
    ? distEntries.map((d) => {
        const pct = Math.max(10, Math.round((d.val / maxV) * 100));
        return `
          <div class="p-bar-col" title="${esc(d.label)}: ${d.val}">
            <span style="font-family:var(--font-mono);font-size:0.68rem;color:var(--ink-secondary);">${d.val}</span>
            <div class="p-bar" style="height:${pct}%;"></div>
            <span style="font-family:var(--font-mono);font-size:0.62rem;color:var(--ink-muted);text-align:center;">${esc(d.label.slice(0, 10))}</span>
          </div>
        `;
      }).join("")
    : `<div style="width:100%;text-align:center;color:var(--ink-muted);align-self:center;">No framing/motion bars recorded</div>`;

  // Rules
  $("style-rules-container").innerHTML = (style.editing_rules || []).map((r, i) => `
    <div style="padding:10px 12px;background:var(--bg-canvas);border-radius:10px;border:1px solid var(--border-hairline);">
      <strong>${i + 1}.</strong> ${esc(String(r).replace(/^[-\d.\s]+/, ""))}
    </div>
  `).join("") || `<div style="color:var(--ink-muted);">No editing rules extracted.</div>`;

  // 8 Dimensions
  const dims = [
    style.editing_rhythm,
    style.visual_storytelling,
    style.camera_dynamics,
    style.color_lighting,
    style.narrative_arc,
    style.hook_strategy,
    style.emotional_tone,
    style.audio_pacing,
  ].filter(Boolean);

  $("style-dimensions").innerHTML = dims.map((d) => `
    <div class="dim-craft-card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
        <strong style="font-size:0.82rem;">${esc(d.label)}</strong>
        <span style="font-family:var(--font-mono);font-size:0.72rem;color:var(--indigo);font-weight:700;">${Number(d.score || 0).toFixed(2)}</span>
      </div>
      <div style="font-size:0.8rem;font-weight:600;color:var(--vermilion);margin-bottom:4px;">${esc(d.value)}</div>
      <div style="font-size:0.76rem;color:var(--ink-secondary);line-height:1.45;">${esc(d.notes)}</div>
    </div>
  `).join("");

  // Reference narrative beats + scene-by-scene breakdown
  const refBeats = style.narrative_beats || [];
  const refScenes = style.reference_scenes || [];
  if ($("style-scenes-count")) {
    $("style-scenes-count").textContent = `${refScenes.length} Scenes · ${refBeats.length} Beats`;
  }
  if ($("style-reference-beats")) {
    $("style-reference-beats").innerHTML = refBeats.map((nb, idx) => `
      <span class="tag-chip" style="background:var(--marigold-soft);color:#8A5808;padding:4px 10px;">
        ${idx + 1}. ${esc(nb.role || "Beat")}${nb.duration_sec ? ` (~${Number(nb.duration_sec).toFixed(1)}s)` : ""}
      </span>
    `).join("");
  }
  if ($("style-reference-scenes")) {
    $("style-reference-scenes").innerHTML = refScenes.length
      ? refScenes.map((sc, idx) => `
        <div class="dim-craft-card">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
            <strong style="font-size:0.82rem;">Ref Scene ${idx + 1} [${Number(sc.start_time || 0).toFixed(1)}s – ${Number(sc.end_time || 0).toFixed(1)}s]</strong>
            <span class="tag-chip" style="background:var(--indigo-soft);color:var(--indigo);">${esc(sc.mood || "neutral")}</span>
          </div>
          <div style="font-size:0.76rem;color:var(--ink-secondary);line-height:1.45;">${esc(sc.visual_description || "")}</div>
          ${sc.dialogue ? `<div style="font-size:0.74rem;color:var(--jade);margin-top:5px;font-style:italic;">"${esc(sc.dialogue)}"</div>` : ""}
        </div>
      `).join("")
      : `<div style="color:var(--ink-muted);font-size:0.8rem;">Re-run Style Analysis to populate timestamped scene descriptions for this reference video.</div>`;
  }
}

$("btn-apply-style").addEventListener("click", () => {
  if (!state.currentStylePayload?.json_path) return;
  $("edit-style-profile").value = state.currentStylePayload.json_path;
  switchPage("planner");
  showToast(`Applied Style DNA "${state.currentStylePayload.json_path}" to AI Planner`);
});

function triggerDownload(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

$("btn-download-style-json").addEventListener("click", () => {
  if (!state.currentStylePayload) return;
  triggerDownload("style_profile.json", JSON.stringify(state.currentStylePayload.style, null, 2), "application/json");
});

$("btn-download-style-md").addEventListener("click", () => {
  if (!state.currentStylePayload) return;
  triggerDownload("style_dossier.md", state.currentStylePayload.markdown_report || "", "text/markdown");
});

// ===========================================================================
// PAGE 4: AI PLANNER, AUTO-BEAT & REVIEWER QA
// ===========================================================================

$("script-file-select").addEventListener("change", (e) => {
  if (e.target.value) {
    $("edit-auto-beat").checked = false;
    $("auto-beat-options").style.display = "none";
    $("script-textarea").disabled = false;
    loadScriptFile(e.target.value);
  }
});

$("edit-auto-beat").addEventListener("change", (e) => {
  const auto = e.target.checked;
  $("auto-beat-options").style.display = auto ? "grid" : "none";
  $("script-textarea").disabled = auto;
  if (auto) {
    $("script-textarea").placeholder = "Auto-Beat Mode enabled: AI will synthesize narrative beats from your Media Bin clips...";
  }
});

$("edit-music-vol").addEventListener("input", (e) => {
  $("music-vol-label").textContent = Number(e.target.value).toFixed(2);
});

$("btn-clear-edit-logs").addEventListener("click", () => {
  $("edit-console").textContent = "";
});

function appendLog(el, line) {
  el.textContent += (el.textContent ? "\n" : "") + line;
  el.scrollTop = el.scrollHeight;
}

function resolveKeepRawAudioChoice() {
  const modeEl = $("edit-raw-audio-mode");
  const mode = modeEl ? modeEl.value : "ask";
  if (mode === "keep") return Promise.resolve(true);
  if (mode === "mute") return Promise.resolve(false);

  return new Promise((resolve) => {
    const modal = $("raw-audio-modal");
    if (!modal) {
      resolve(true);
      return;
    }
    const finish = (choice) => {
      modal.classList.remove("open");
      $("btn-raw-audio-keep").onclick = null;
      $("btn-raw-audio-mute").onclick = null;
      $("btn-raw-audio-cancel").onclick = null;
      $("btn-raw-audio-close").onclick = null;
      if (choice !== null && modeEl) {
        modeEl.value = choice ? "keep" : "mute";
        if (getVideoClipsOrdered().length > 0) repackVideoSequence(false);
      }
      resolve(choice);
    };
    $("btn-raw-audio-keep").onclick = () => finish(true);
    $("btn-raw-audio-mute").onclick = () => finish(false);
    $("btn-raw-audio-cancel").onclick = () => finish(null);
    $("btn-raw-audio-close").onclick = () => finish(null);
    modal.classList.add("open");
  });
}

async function startEditPipeline(dryRun = false, customOutput = null, planOnly = false) {
  const selectedPaths = Array.from(state.selectedMediaPaths);
  if (!selectedPaths.length) {
    showToast("Select at least one folder or clip in the Media Bin (Studio NLE)");
    switchPage("studio");
    return;
  }

  let keepRawAudio = true;
  if (!dryRun && !planOnly) {
    const choice = await resolveKeepRawAudioChoice();
    if (choice === null) return;
    keepRawAudio = choice;
  }

  const autoBeat = $("edit-auto-beat").checked || !$("script-textarea").value.trim();
  const scriptText = autoBeat ? "" : $("script-textarea").value.trim();
  if (autoBeat && !$("edit-auto-beat").checked) {
    $("edit-auto-beat").checked = true;
    $("auto-beat-options").style.display = "grid";
  }

  state.lastJobWasPlanOnly = Boolean(planOnly);
  $("post-edit-timeline-banner").style.display = "none";
  $("btn-run-edit").disabled = true;
  $("btn-dry-run").disabled = true;
  if ($("btn-preview-plan")) $("btn-preview-plan").disabled = true;
  $("edit-console").textContent = "";
  $("edit-stage-pill").textContent = dryRun ? "Dry Run..." : planOnly ? "Drafting Script & Cuts..." : "Starting...";
  if (planOnly) {
    $("end-script-status").textContent = "Generating Script...";
    $("end-script-status").style.background = "var(--marigold-soft)";
    $("end-script-status").style.color = "#8A5808";
  }
  $("header-status-dot").className = "status-dot running";

  const outName = customOutput || $("cfg-output").value.trim() || "output_ui.mp4";
  const targetDurVal = $("edit-auto-duration").value ? Number($("edit-auto-duration").value) : null;

  const payload = {
    video_paths: selectedPaths,
    script_text: scriptText,
    auto_beat: autoBeat,
    target_duration: targetDurVal,
    vibe: $("edit-auto-vibe").value.trim() || null,
    output_path: outName,
    vision_model: $("cfg-vision-model").value || null,
    llm_model: $("cfg-llm-model").value || null,
    whisper_model: $("cfg-whisper").value || "small",
    fps: $("cfg-fps").value ? Number($("cfg-fps").value) : null,
    adaptive_fps: $("cfg-adaptive-fps").checked,
    max_iterations: Number($("cfg-max-iter").value) || 3,
    threshold: Number($("cfg-threshold").value) || 80,
    use_rag: $("cfg-use-rag").checked,
    on_missing: $("cfg-on-missing").value,
    no_loop: $("cfg-no-loop").checked,
    dry_run: dryRun,
    plan_only: planOnly,
    style_profile: $("edit-style-profile").value || null,
    style_video: $("edit-style-video").value || null,
    music_path: $("edit-music-select").value || null,
    music_volume: Number($("edit-music-vol").value),
    music_fade_in: Number($("edit-fade-in").value) || 2.0,
    music_fade_out: Number($("edit-fade-out").value) || 3.0,
    music_loop: $("edit-music-loop").checked,
    keep_raw_audio: keepRawAudio,
  };

  try {
    const res = await apiJson("/api/edit/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.editJobId = res.job_id;
    state.editLogOffset = 0;
    if (state.editPollTimer) clearInterval(state.editPollTimer);
    state.editPollTimer = setInterval(pollEditJob, 1200);
    await pollEditJob();
    showToast(dryRun ? "Dry Run started" : planOnly ? "Generating end-video script & cut plan..." : "AI Edit Pipeline started");
  } catch (err) {
    showToast(`Failed to start: ${err.message}`);
    $("btn-run-edit").disabled = false;
    $("btn-dry-run").disabled = false;
    if ($("btn-preview-plan")) $("btn-preview-plan").disabled = false;
    $("edit-stage-pill").textContent = "Error";
    $("header-status-dot").className = "status-dot err";
  }
}

async function pollEditJob() {
  if (!state.editJobId) return;
  try {
    const data = await apiJson(`/api/jobs/${state.editJobId}?since=${state.editLogOffset}`);
    state.editLogOffset = data.next_offset;

    if (data.logs && data.logs.length) {
      data.logs.forEach((line) => appendLog($("edit-console"), line));
    }

    $("edit-stage-pill").textContent = data.stage || data.status;

    if (data.auto_script) {
      $("script-textarea").value = data.auto_script;
      if (state.lastJobWasPlanOnly && $("edit-auto-beat").checked) {
        // Switch script box to editable so user can refine the generated script before committing
        $("edit-auto-beat").checked = false;
        $("auto-beat-options").style.display = "none";
        $("script-textarea").disabled = false;
      }
    }

    if (data.end_script) {
      $("end-script-textarea").value = data.end_script;
      const pill = $("end-script-status");
      if (state.lastJobWasPlanOnly) {
        pill.textContent = "Draft Script Ready (Before Commit)";
        pill.style.background = "var(--marigold-soft)";
        pill.style.color = "#8A5808";
      } else {
        pill.textContent = data.output_path ? "Committed & Rendered" : "Script Ready";
        pill.style.background = "var(--jade-soft)";
        pill.style.color = "var(--jade)";
      }
    }

    if (data.plan) {
      renderEdlTable(data.plan);
      populateTimelineFromPlan(data.plan);
    }

    if (data.reviews && data.reviews.length) {
      renderQaAudit(data.reviews);
    }

    if (data.output_path) {
      await loadWorkspace();
      $("monitor-source-select").value = data.output_path;
      loadMonitorVideo(data.output_path, false);
    }

    if (data.status === "completed" || data.status === "failed") {
      clearInterval(state.editPollTimer);
      state.editPollTimer = null;
      $("btn-run-edit").disabled = false;
      $("btn-dry-run").disabled = false;
      if ($("btn-preview-plan")) $("btn-preview-plan").disabled = false;
      $("header-status-dot").className = data.status === "completed" ? "status-dot" : "status-dot err";
      if (data.error) appendLog($("edit-console"), `\n❌ Error: ${data.error}`);
      await loadWorkspace();
      await loadCachedFootage();

      if (data.status === "completed") {
        if (state.lastJobWasPlanOnly) {
          $("post-edit-banner-msg").textContent =
            "Draft script & planned cuts are ready! Review the End-Video Script above, click 'Approve & Commit Edit' to render, or adjust cuts on the bottom timeline.";
          $("post-edit-timeline-banner").style.display = "flex";
          showToast("End-video script ready before commit — review or open bottom timeline!");
        } else {
          $("post-edit-banner-msg").textContent =
            `Video saved to ${data.output_path || "output"}. Open the bottom timeline bar in Studio NLE to trim, split, reorder, or re-render changes if needed.`;
          $("post-edit-timeline-banner").style.display = "flex";
          showToast("Edit complete! You can refine any cut in the bottom timeline.");
        }
      } else {
        showToast("Pipeline failed — check console");
      }
    }
  } catch (err) {
    console.error("Poll error:", err);
  }
}

function renderEdlTable(plan) {
  const instructions = plan.instructions || [];
  $("edl-count-pill").textContent = `${instructions.length} Cuts Planned`;
  const tbody = $("edl-table-body");
  if (!instructions.length) {
    tbody.innerHTML = `<tr><td colspan="4" style="color:var(--ink-muted);text-align:center;">No cuts generated.</td></tr>`;
    return;
  }

  let cursor = 0;
  tbody.innerHTML = instructions.map((instr) => {
    const dur = Math.max(0.5, Number(instr.source_end) - Number(instr.source_start));
    const tc = `${fmtSec(cursor)} → ${fmtSec(cursor + dur)}`;
    cursor += dur;
    const isBlank = Boolean(instr.is_placeholder || (instr.source_file || "").includes("__BLANK__"));
    const srcName = isBlank ? "BLANK" : toWorkspaceRel(instr.source_file);
    return `
      <tr>
        <td style="font-family:var(--font-mono);font-weight:700;">${String(instr.order).padStart(2, "0")}</td>
        <td style="font-family:var(--font-mono);font-size:0.74rem;">${tc}</td>
        <td><span class="tag-chip" style="background:${isBlank ? "var(--marigold-soft)" : "var(--vermilion-soft)"};color:${isBlank ? "#8A5808" : "var(--vermilion)"};">${isBlank ? "V2" : "V1"}</span></td>
        <td><strong>${esc(instr.script_section)}</strong> · <code>${esc(srcName)}</code><br><span style="color:var(--ink-secondary);font-size:0.75rem;">${esc(instr.reason || "")}</span></td>
      </tr>
    `;
  }).join("");
}

function renderQaAudit(reviews) {
  const latest = reviews[reviews.length - 1];
  if (!latest?.review) return;
  const rev = latest.review;

  const pill = $("qa-score-pill");
  pill.textContent = `${rev.score} / 100 ${rev.passed ? "PASS" : "NEEDS FIX"}`;
  pill.style.background = rev.passed ? "var(--jade-soft)" : "var(--vermilion-soft)";
  pill.style.color = rev.passed ? "var(--jade)" : "var(--vermilion)";
  $("badge-planner").textContent = `${rev.score}/100`;

  const issues = rev.issues || [];
  const summaryHtml = `
    <div class="audit-item ${rev.passed ? "fixed" : ""}">
      <div>
        <strong style="font-size:0.83rem;">Iteration ${rev.iteration} Audit Summary</strong>
        <p style="font-size:0.76rem;color:var(--ink-secondary);margin-top:3px;">${esc(rev.feedback_summary)}</p>
      </div>
      <span class="tag-chip" style="background:#fff;color:${rev.passed ? "var(--jade)" : "var(--vermilion)"};">${rev.passed ? "Passed" : "Refining"}</span>
    </div>
  `;

  const issuesHtml = issues.map((iss) => `
    <div class="audit-item ${iss.severity === "critical" ? "critical" : ""}">
      <div>
        <strong style="font-size:0.82rem;">[${esc(iss.severity).toUpperCase()}] ${esc(iss.issue_type)} — ${esc(iss.affected_script_section)}</strong>
        <p style="font-size:0.75rem;color:var(--ink-secondary);margin-top:3px;">${esc(iss.description)}</p>
        <p style="font-size:0.74rem;color:var(--cobalt);margin-top:3px;">Fix: ${esc(iss.suggestion)}</p>
      </div>
    </div>
  `).join("");

  $("qa-audit-list").innerHTML = summaryHtml + issuesHtml;
}

$("btn-run-edit").addEventListener("click", () => startEditPipeline(false, null, false));
$("btn-preview-plan").addEventListener("click", () => startEditPipeline(false, null, true));
$("btn-dry-run").addEventListener("click", () => startEditPipeline(true, null, false));
$("btn-sync-edl").addEventListener("click", () => {
  switchPage("studio");
  showToast("Synced active EDL onto bottom timeline bar");
});
$("btn-tweak-in-timeline").addEventListener("click", () => {
  switchPage("studio");
  showToast("Edit cuts on the bottom timeline bar, then click 'Render Timeline Edits'");
});
$("btn-open-post-edit-timeline").addEventListener("click", () => {
  switchPage("studio");
  showToast("Use the bottom timeline bar to trim, split, reorder, or re-render");
});
$("btn-commit-from-preview").addEventListener("click", () => {
  if (state.timelineModifiedAfterPlan && getVideoClipsOrdered().length > 0) {
    switchPage("studio");
    renderTimelineChanges();
  } else {
    startEditPipeline(false, null, false);
  }
});
$("btn-download-end-script").addEventListener("click", () => {
  const txt = $("end-script-textarea").value.trim();
  if (!txt) {
    showToast("Generate a script preview first");
    return;
  }
  triggerDownload("end_video_script.txt", txt, "text/plain");
});
$("edit-music-select").addEventListener("change", () => {
  if (getVideoClipsOrdered().length > 0) repackVideoSequence(false);
});
$("edit-raw-audio-mode").addEventListener("change", () => {
  if (getVideoClipsOrdered().length > 0) repackVideoSequence(false);
});

// ===========================================================================
// RENDER MASTER MODAL
// ===========================================================================

$("btn-open-render-modal").addEventListener("click", () => {
  $("modal-output-name").value = $("cfg-output").value || "output_ui.mp4";
  if ($("modal-raw-audio") && $("edit-raw-audio-mode")) {
    $("modal-raw-audio").value = $("edit-raw-audio-mode").value;
  }
  $("export-modal").classList.add("open");
});
$("btn-close-modal").addEventListener("click", () => $("export-modal").classList.remove("open"));
$("btn-cancel-modal").addEventListener("click", () => $("export-modal").classList.remove("open"));
$("btn-modal-preview-script").addEventListener("click", () => {
  const outName = $("modal-output-name").value.trim() || "output_ui.mp4";
  $("cfg-output").value = outName;
  if ($("modal-raw-audio") && $("edit-raw-audio-mode")) {
    $("edit-raw-audio-mode").value = $("modal-raw-audio").value;
  }
  $("export-modal").classList.remove("open");
  switchPage("planner");
  startEditPipeline(false, outName, true);
});
$("btn-modal-start-render").addEventListener("click", () => {
  const outName = $("modal-output-name").value.trim() || "output_ui.mp4";
  $("cfg-output").value = outName;
  if ($("modal-raw-audio") && $("edit-raw-audio-mode")) {
    $("edit-raw-audio-mode").value = $("modal-raw-audio").value;
  }
  $("export-modal").classList.remove("open");
  switchPage("planner");
  startEditPipeline(false, outName, false);
});

$("btn-refresh-all").addEventListener("click", async () => {
  await Promise.all([loadHealth(), loadWorkspace(), loadCachedFootage()]);
  showToast("Workspace & engine status refreshed");
});

// Keyboard shortcuts: Space = Play/Pause, C = Razor Split
window.addEventListener("keydown", (e) => {
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
  if (e.code === "Space") {
    e.preventDefault();
    togglePlayback();
  } else if (e.key === "c" || e.key === "C") {
    e.preventDefault();
    splitClipAtPlayhead();
  }
});

// Boot
window.addEventListener("DOMContentLoaded", async () => {
  runIntroSplash();
  renderTimelineRuler();
  renderTimelineClips();
  startCanvasRenderLoop();
  await loadHealth();
  await loadWorkspace();
  await loadCachedFootage();
});
