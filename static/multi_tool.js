const state = {
  smartClips: [],
  uploads: [],
  uploadTab: "latest",
  selected: null, // { scope, name, title, taskId? }
  suggestSensitivity: "standard",
  suggestEtaByLevel: { conservative: "--", standard: "--", aggressive: "--" },
  mosaic: {
    drawMode: false,
    size: "large",
    currentRegions: [],
    pendingRegion: null,
    draftRect: null,
    drawing: false,
    startPoint: null,
    activeSegment: null,
    segments: [],
    recommendations: [],
    finalized: false,
    editingIndex: -1,
  },
  rendering: false,
  suggesting: false,
  lastRenderedName: "",
};

const smartClipsBox = document.getElementById("smart-clips-box");
const smartClipsToggle = document.getElementById("smart-clips-toggle");
const smartClipsCount = document.getElementById("smart-clips-count");
const smartClipsList = document.getElementById("smart-clips-list");

const uploadsBox = document.getElementById("uploads-box");
const uploadsToggle = document.getElementById("uploads-toggle");
const uploadsCount = document.getElementById("uploads-count");
const uploadTabBtns = document.querySelectorAll(".seg-tab[data-upload-tab]");
const uploadTabLatest = document.getElementById("upload-tab-latest");
const uploadTabOther = document.getElementById("upload-tab-other");
const uploadTabNew = document.getElementById("upload-tab-new");
const uploadsLatestList = document.getElementById("uploads-latest-list");
const uploadsOtherList = document.getElementById("uploads-other-list");

const multiUploadInput = document.getElementById("multi-upload-input");
const multiUploadName = document.getElementById("multi-upload-name");
const multiUploadStatus = document.getElementById("multi-upload-status");

const mosaicVideo = document.getElementById("mosaic-video");
const previewStage = document.getElementById("preview-stage");
const mosaicCanvas = document.getElementById("mosaic-canvas");
const mosaicCtx = mosaicCanvas.getContext("2d");
const mosaicTimeline = document.getElementById("mosaic-timeline");
const timelineStrip = document.getElementById("timeline-strip");
const mosaicTimeLabel = document.getElementById("mosaic-time-label");
const playbackRateSelect = document.getElementById("playback-rate-select");
const addMosaicBtn = document.getElementById("add-mosaic-btn");
const autoSuggestBtn = document.getElementById("auto-suggest-btn");
const applySuggestBtn = document.getElementById("apply-suggest-btn");
const suggestSensitivityList = document.getElementById("suggest-sensitivity-list");
const suggestEtaHint = document.getElementById("suggest-eta-hint");
const confirmStartBtn = document.getElementById("confirm-start-btn");
const confirmEndBtn = document.getElementById("confirm-end-btn");
const finalizeMosaicBtn = document.getElementById("finalize-mosaic-btn");
const mosaicSizeList = document.getElementById("mosaic-size-list");
const mosaicSegmentList = document.getElementById("mosaic-segment-list");
const mosaicStatus = document.getElementById("mosaic-status");
const regionToolbarActions = document.getElementById("region-toolbar-actions");
const regionConfirmBtn = document.getElementById("region-confirm-btn");
const regionCancelBtn = document.getElementById("region-cancel-btn");
const regionModifyBtn = document.getElementById("region-modify-btn");
const mosaicCount = document.getElementById("mosaic-count");

const renderMosaicBtn = document.getElementById("render-mosaic-btn");
const renderStatus = document.getElementById("render-status");
const renderResult = document.getElementById("render-result");
const renderResultPath = document.getElementById("render-result-path");
const renderResultVideo = document.getElementById("render-result-video");
const openOutputLocationBtn = document.getElementById("open-output-location-btn");

function formatTime(sec) {
  const t = Math.max(0, Math.floor(Number(sec || 0)));
  const m = Math.floor(t / 60);
  const s = t % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function formatEtaSeconds(v) {
  const sec = Math.max(1, Math.round(Number(v || 0)));
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}m ${String(s).padStart(2, "0")}s`;
}

function estimateSuggestEtaByDuration(durationSec) {
  const d = Math.max(1, Number(durationSec || 0));
  return {
    conservative: Math.max(2, Math.round(d * 0.14 + 2)),
    standard: Math.max(3, Math.round(d * 0.26 + 3)),
    aggressive: Math.max(4, Math.round(d * 0.42 + 4)),
  };
}

function normalizeEtaValue(v) {
  const n = Number(v);
  return Number.isFinite(n) && n > 0 ? Math.round(n) : "--";
}

function renderSensitivityUI() {
  if (!suggestSensitivityList) return;
  suggestSensitivityList.querySelectorAll(".sens-btn").forEach((btn) => {
    const key = String(btn.dataset.sens || "");
    btn.classList.toggle("active", key === state.suggestSensitivity);
    const eta = btn.querySelector(".eta");
    if (eta) {
      const val = state.suggestEtaByLevel[key];
      eta.textContent = `预计 ${val === "--" ? "--" : formatEtaSeconds(val)}`;
    }
  });
  if (suggestEtaHint) {
    const v = state.suggestEtaByLevel[state.suggestSensitivity];
    suggestEtaHint.textContent = v === "--"
      ? "预计耗时会根据视频时长自动更新"
      : `当前灵敏度：${state.suggestSensitivity === "conservative" ? "保守" : state.suggestSensitivity === "aggressive" ? "激进" : "标准"}，预计 ${formatEtaSeconds(v)}`;
  }
}

function setStatus(el, msg, type = "") {
  if (!el) return;
  el.textContent = msg;
  el.className = `status ${type}`.trim();
}

function stripExt(name) {
  return String(name || "").replace(/\.[^.]+$/, "");
}

function groupKey(captureDate) {
  const txt = String(captureDate || "").trim();
  if (/^\d{4}-\d{2}-\d{2}$/.test(txt)) return txt;
  return "unknown";
}

function showUploadTab(tab) {
  state.uploadTab = tab;
  uploadTabBtns.forEach(btn => btn.classList.toggle("active", btn.dataset.uploadTab === tab));
  uploadTabLatest.style.display = tab === "latest" ? "block" : "none";
  uploadTabOther.style.display = tab === "other" ? "block" : "none";
  uploadTabNew.style.display = tab === "new" ? "block" : "none";
}

function renderVideoCard(item, opts = {}) {
  const card = document.createElement("div");
  card.className = "video-item";
  const active = state.selected && state.selected.scope === opts.scope && state.selected.name === opts.name;
  if (active) card.classList.add("active");

  const thumbSrc = item.thumb_b64 ? `data:image/jpeg;base64,${item.thumb_b64}` : "";
  const duration = Number(item.duration || 0);
  const mins = Math.floor(duration / 60);
  const secs = Math.round(duration % 60);

  let renameHtml = "";
  if (opts.renamable) renameHtml = `<button class=\"rename-btn\" type=\"button\">重命名</button>`;

  card.innerHTML = `
    <img src="${thumbSrc}" alt="${item.original_name || opts.name}" />
    <div class="video-info">
      <div class="video-name" title="${item.original_name || opts.name}">${item.original_name || opts.name}</div>
      <div class="video-meta">${mins}分${secs}秒 · ${item.width || "--"}×${item.height || "--"}</div>
      <div class="video-actions">
        ${renameHtml}
      </div>
    </div>`;

  card.addEventListener("click", (e) => {
    if (e.target.classList.contains("rename-btn")) return;
    selectVideo({
      scope: opts.scope,
      name: opts.name,
      title: item.original_name || opts.name,
      taskId: item.task_id || null,
    });
  });

  const renameBtn = card.querySelector(".rename-btn");
  if (renameBtn) {
    renameBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const currentName = String(item.original_name || opts.name || "");
      const nextBase = prompt("输入新名称（不含扩展名）", stripExt(currentName));
      if (!nextBase) return;
      try {
        const res = await fetch("/api/rename_history_upload", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ task_id: item.task_id, new_name: nextBase }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "重命名失败");
        await loadVideos();
        setStatus(multiUploadStatus, "重命名成功", "ok");
      } catch (err) {
        setStatus(multiUploadStatus, `重命名失败: ${err.message}`, "err");
      }
    });
  }

  return card;
}

function renderSmartClips() {
  smartClipsList.innerHTML = "";
  smartClipsCount.textContent = `${state.smartClips.length} 个`;
  if (!state.smartClips.length) {
    smartClipsList.innerHTML = `<div class=\"status\">暂无已智能剪辑视频</div>`;
    return;
  }
  state.smartClips.forEach((c) => {
    const card = renderVideoCard(c, {
      scope: "output",
      name: c.output_name,
      renamable: false,
    });
    smartClipsList.appendChild(card);
  });
}

function renderUploads() {
  const sorted = [...state.uploads].sort((a, b) => Number(b.upload_time || 0) - Number(a.upload_time || 0));
  uploadsCount.textContent = `${sorted.length} 个`;
  uploadsLatestList.innerHTML = "";
  uploadsOtherList.innerHTML = "";

  if (!sorted.length) {
    uploadsLatestList.innerHTML = `<div class=\"status\">暂无上传视频</div>`;
    uploadsOtherList.innerHTML = `<div class=\"status\">暂无其他上传视频</div>`;
    return;
  }

  const latest = sorted.slice(0, Math.min(6, sorted.length));
  const other = sorted.slice(latest.length);

  latest.forEach((u) => {
    uploadsLatestList.appendChild(renderVideoCard(u, { scope: "upload", name: u.video_file, renamable: true }));
  });

  if (!other.length) {
    uploadsOtherList.innerHTML = `<div class=\"status\">暂无其他已上传视频</div>`;
  } else {
    other.forEach((u) => {
      uploadsOtherList.appendChild(renderVideoCard(u, { scope: "upload", name: u.video_file, renamable: true }));
    });
  }
}

async function loadVideos() {
  smartClipsList.innerHTML = `<div class=\"status\">加载中...</div>`;
  uploadsLatestList.innerHTML = `<div class=\"status\">加载中...</div>`;
  try {
    const [smartRes, uploadsRes] = await Promise.all([
      fetch("/api/completed_clips"),
      fetch("/api/uploads"),
    ]);
    if (!smartRes.ok || !uploadsRes.ok) throw new Error("加载失败");
    const smartData = await smartRes.json();
    const uploadsData = await uploadsRes.json();
    state.smartClips = smartData.clips || [];
    state.uploads = uploadsData.uploads || [];
    renderSmartClips();
    renderUploads();
  } catch (err) {
    smartClipsList.innerHTML = `<div class=\"status err\">已智能剪辑视频加载失败</div>`;
    uploadsLatestList.innerHTML = `<div class=\"status err\">已上传视频加载失败</div>`;
  }
}

async function loadTimelineScan() {
  if (!state.selected || !timelineStrip) return;
  timelineStrip.innerHTML = `<div class="status">时间轴采样中...</div>`;
  try {
    const qs = new URLSearchParams({
      scope: state.selected.scope,
      name: state.selected.name,
      count: "14",
    });
    const res = await fetch(`/api/multi/timeline_scan?${qs.toString()}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "扫描失败");

    timelineStrip.innerHTML = "";
    const facePoints = (data.points || []).filter(p => p && p.has_face && p.thumb_b64);
    if (!facePoints.length) {
      timelineStrip.innerHTML = `<div class="status">未检测到明显正脸</div>`;
      return;
    }
    facePoints.forEach((p) => {
      const wrap = document.createElement("div");
      wrap.className = "timeline-thumb-wrap";
      wrap.title = `检测到正脸：${formatTime(p.time_sec || 0)}${p.face_count ? ` · ${p.face_count}张` : ""}`;
      wrap.innerHTML = `
        <img class="timeline-thumb" src="data:image/jpeg;base64,${p.thumb_b64}" alt="face-${p.time_sec}" />
        <div class="t-time">${formatTime(p.time_sec || 0)}</div>`;
      wrap.addEventListener("click", () => {
        mosaicVideo.currentTime = Number(p.time_sec || 0);
        syncTimelineFromVideo();
      });
      timelineStrip.appendChild(wrap);
    });
  } catch (err) {
    timelineStrip.innerHTML = `<div class="status err">时间轴采样失败</div>`;
  }
}

function resetMosaicState(full = false) {
  state.mosaic.drawMode = false;
  state.mosaic.currentRegions = [];
  state.mosaic.pendingRegion = null;
  state.mosaic.draftRect = null;
  state.mosaic.drawing = false;
  state.mosaic.startPoint = null;
  state.mosaic.activeSegment = null;
  state.mosaic.segments = [];
  state.mosaic.recommendations = [];
  state.mosaic.finalized = false;
  state.mosaic.editingIndex = -1;
  if (full) {
    mosaicTimeline.value = "0";
    renderResult.style.display = "none";
    state.lastRenderedName = "";
    if (openOutputLocationBtn) openOutputLocationBtn.disabled = true;
    state.suggestEtaByLevel = { conservative: "--", standard: "--", aggressive: "--" };
  }
  updateMosaicStatus();
  renderSegmentList();
  updateToolbarState();
  drawOverlay();
  renderSensitivityUI();
}

function setDrawMode(active) {
  state.mosaic.drawMode = !!active;
  if (mosaicCanvas) {
    mosaicCanvas.classList.toggle("draw-active", !!active);
  }
  updateToolbarState();
}

function updateToolbarState() {
  const hasPending = !!state.mosaic.pendingRegion;
  if (regionToolbarActions) {
    regionToolbarActions.classList.toggle("show", hasPending);
  }

  const canAdd = !!state.selected && !state.mosaic.activeSegment && !hasPending;
  const canSuggest = !!state.selected && !state.suggesting;
  const canApplySuggest = state.mosaic.recommendations.length > 0 && !state.mosaic.activeSegment && !hasPending;
  const canStart = !!state.selected && state.mosaic.currentRegions.length > 0 && !hasPending && !state.mosaic.activeSegment;
  const canEnd = !!state.mosaic.activeSegment;
  const canFinalize = !state.mosaic.activeSegment && state.mosaic.segments.length > 0;

  if (addMosaicBtn) addMosaicBtn.disabled = !canAdd;
  if (autoSuggestBtn) autoSuggestBtn.disabled = !canSuggest;
  if (applySuggestBtn) applySuggestBtn.disabled = !canApplySuggest;
  if (confirmStartBtn) confirmStartBtn.disabled = !canStart;
  if (confirmEndBtn) confirmEndBtn.disabled = !canEnd;
  if (finalizeMosaicBtn) finalizeMosaicBtn.disabled = !canFinalize;
  if (regionConfirmBtn) regionConfirmBtn.disabled = !hasPending;
  if (regionCancelBtn) regionCancelBtn.disabled = !hasPending;
  if (regionModifyBtn) regionModifyBtn.disabled = !hasPending;

  if (mosaicCount) {
    const segCount = state.mosaic.segments.length + state.mosaic.recommendations.length;
    const suffix = state.mosaic.activeSegment ? " + 草稿1" : "";
    const rec = state.mosaic.recommendations.length;
    mosaicCount.textContent = rec > 0 ? `${segCount} 段（含推荐${rec}）${suffix}` : `${segCount} 段${suffix}`;
  }
}

function refreshPendingActions() {
  const hasPending = !!state.mosaic.pendingRegion;
  if (!hasPending) {
    updateToolbarState();
    return;
  }
  updateToolbarState();
}

function onRegionConfirm() {
  if (!state.mosaic.pendingRegion) return;
  state.mosaic.currentRegions.push({ ...state.mosaic.pendingRegion });
  state.mosaic.pendingRegion = null;
  refreshPendingActions();
  drawOverlay();
  updateMosaicStatus();
  updateToolbarState();
}

function onRegionCancel() {
  state.mosaic.pendingRegion = null;
  setDrawMode(false);
  refreshPendingActions();
  drawOverlay();
  updateMosaicStatus();
  updateToolbarState();
}

function onRegionModify() {
  state.mosaic.pendingRegion = null;
  setDrawMode(true);
  refreshPendingActions();
  drawOverlay();
  updateMosaicStatus();
  updateToolbarState();
}

function selectVideo(sel) {
  state.selected = sel;
  resetMosaicState(true);
  const src = `/api/video_preview_file?scope=${encodeURIComponent(sel.scope)}&name=${encodeURIComponent(sel.name)}`;
  mosaicVideo.src = src;
  mosaicVideo.load();
  renderSmartClips();
  renderUploads();
  setStatus(mosaicStatus, `已选择视频：${sel.title}`, "ok");
  loadTimelineScan();
}

function getVideoRectInCanvas() {
  const cw = mosaicCanvas.width;
  const ch = mosaicCanvas.height;
  const vw = mosaicVideo.videoWidth || 1;
  const vh = mosaicVideo.videoHeight || 1;
  const scale = Math.min(cw / vw, ch / vh);
  const dw = vw * scale;
  const dh = vh * scale;
  const dx = (cw - dw) / 2;
  const dy = (ch - dh) / 2;
  return { dx, dy, dw, dh, vw, vh };
}

function canvasToNorm(x, y) {
  const r = getVideoRectInCanvas();
  if (x < r.dx || x > r.dx + r.dw || y < r.dy || y > r.dy + r.dh) return null;
  return {
    x: (x - r.dx) / r.dw,
    y: (y - r.dy) / r.dh,
  };
}

function normToCanvasRect(rr) {
  const r = getVideoRectInCanvas();
  return {
    x: r.dx + rr.x * r.dw,
    y: r.dy + rr.y * r.dh,
    w: rr.w * r.dw,
    h: rr.h * r.dh,
  };
}

function normalizeRect(a, b) {
  const x1 = Math.min(a.x, b.x);
  const y1 = Math.min(a.y, b.y);
  const x2 = Math.max(a.x, b.x);
  const y2 = Math.max(a.y, b.y);
  return { x: x1, y: y1, w: x2 - x1, h: y2 - y1 };
}

function resizeCanvas() {
  const rect = mosaicCanvas.getBoundingClientRect();
  mosaicCanvas.width = Math.max(1, Math.floor(rect.width));
  mosaicCanvas.height = Math.max(1, Math.floor(rect.height));
  drawOverlay();
  updateToolbarState();
}

function drawRect(rr, color, width = 2) {
  const c = normToCanvasRect(rr);
  mosaicCtx.strokeStyle = color;
  mosaicCtx.lineWidth = width;
  mosaicCtx.strokeRect(c.x, c.y, c.w, c.h);
}

function drawOverlay() {
  const w = mosaicCanvas.width;
  const h = mosaicCanvas.height;
  mosaicCtx.clearRect(0, 0, w, h);

  const t = Number(mosaicVideo.currentTime || 0);
  state.mosaic.segments.forEach((seg) => {
    if (seg.start_time <= t && t <= seg.end_time) {
      seg.regions.forEach(r => drawRect(r, "#7de6bd", 2));
    }
  });
  state.mosaic.recommendations.forEach((seg) => {
    if (seg.start_time <= t && t <= seg.end_time) {
      seg.regions.forEach(r => drawRect(r, "#d6b36c", 2));
    }
  });
  state.mosaic.currentRegions.forEach((r) => drawRect(r, "#66b3ff", 2));
  if (state.mosaic.pendingRegion) drawRect(state.mosaic.pendingRegion, "#f8bf6b", 2);
  if (state.mosaic.draftRect) drawRect(state.mosaic.draftRect, "#f8bf6b", 2);

  if (state.mosaic.drawMode && !state.mosaic.pendingRegion) {
    mosaicCtx.fillStyle = "rgba(12, 20, 35, 0.25)";
    mosaicCtx.fillRect(0, 0, w, h);
  }
}

function renderSegmentList() {
  if (!mosaicSegmentList) return;
  mosaicSegmentList.innerHTML = "";
  if (!state.mosaic.segments.length && !state.mosaic.activeSegment) {
    mosaicSegmentList.textContent = "暂无马赛克片段";
    updateToolbarState();
    return;
  }

  state.mosaic.segments.forEach((s, idx) => {
    const row = document.createElement("div");
    row.className = "seg-row";
    const editing = state.mosaic.editingIndex === idx;
    if (!editing) {
      row.innerHTML = `
        <div class="seg-main">
          <div class="seg-text">${idx + 1}. ${formatTime(s.start_time)} - ${formatTime(s.end_time)} · 区域${s.regions.length} · ${s.size}</div>
          <button type="button" class="jump-btn">跳转</button>
          <button type="button" class="edit-btn">编辑</button>
          <button type="button" class="del-btn">删除</button>
        </div>`;
      row.querySelector(".jump-btn").addEventListener("click", () => {
        mosaicVideo.currentTime = Number(s.start_time || 0);
        syncTimelineFromVideo();
      });
      row.querySelector(".edit-btn").addEventListener("click", () => {
        state.mosaic.editingIndex = idx;
        renderSegmentList();
      });
      row.querySelector(".del-btn").addEventListener("click", () => {
        state.mosaic.segments.splice(idx, 1);
        state.mosaic.editingIndex = -1;
        state.mosaic.finalized = false;
        renderSegmentList();
        drawOverlay();
        updateMosaicStatus();
        updateToolbarState();
      });
    } else {
      row.innerHTML = `
        <div class="seg-edit">
          <span>开始</span>
          <input type="number" min="0" step="0.1" class="s-start" value="${Number(s.start_time).toFixed(1)}" />
          <span>结束</span>
          <input type="number" min="0" step="0.1" class="s-end" value="${Number(s.end_time).toFixed(1)}" />
          <span>大小</span>
          <select class="s-size">
            <option value="small" ${s.size === "small" ? "selected" : ""}>小</option>
            <option value="medium" ${s.size === "medium" ? "selected" : ""}>中</option>
            <option value="large" ${s.size === "large" ? "selected" : ""}>大</option>
          </select>
          <button type="button" class="save-btn">保存</button>
          <button type="button" class="cancel-btn">取消</button>
        </div>`;
      row.querySelector(".save-btn").addEventListener("click", () => {
        const nStart = Number(row.querySelector(".s-start").value);
        const nEnd = Number(row.querySelector(".s-end").value);
        const nSize = String(row.querySelector(".s-size").value || "small");
        if (!Number.isFinite(nStart) || !Number.isFinite(nEnd) || nEnd <= nStart) {
          setStatus(mosaicStatus, "片段参数不合法（结束需大于开始）", "err");
          return;
        }
        s.start_time = Math.max(0, nStart);
        s.end_time = Math.max(s.start_time + 0.01, nEnd);
        s.size = ["small", "medium", "large"].includes(nSize) ? nSize : "small";
        state.mosaic.editingIndex = -1;
        state.mosaic.finalized = false;
        renderSegmentList();
        drawOverlay();
        updateMosaicStatus();
        updateToolbarState();
      });
      row.querySelector(".cancel-btn").addEventListener("click", () => {
        state.mosaic.editingIndex = -1;
        renderSegmentList();
      });
    }
    mosaicSegmentList.appendChild(row);
  });

  if (state.mosaic.activeSegment) {
    const draft = document.createElement("div");
    draft.className = "seg-row";
    draft.innerHTML = `<div class="seg-main"><div class="seg-text">草稿：${formatTime(state.mosaic.activeSegment.start_time)} - (待结束) · 区域${state.mosaic.activeSegment.regions.length} · ${state.mosaic.activeSegment.size}</div></div>`;
    mosaicSegmentList.appendChild(draft);
  }
  updateToolbarState();
}

function updateMosaicStatus() {
  if (!state.selected) {
    setStatus(mosaicStatus, "请先从左侧选择视频");
    return;
  }
  if (state.mosaic.activeSegment) {
    setStatus(mosaicStatus, "已确认开始点，请拖动时间轴后确认结束点", "ok");
    return;
  }
  if (state.mosaic.pendingRegion) {
    setStatus(mosaicStatus, "待确认圈选已创建：请在右侧工具栏执行确认/取消/修改", "ok");
    return;
  }
  if (state.mosaic.finalized) {
    setStatus(mosaicStatus, `马赛克已完成，共 ${state.mosaic.segments.length} 段，可开始渲染`, "ok");
    return;
  }
  if (state.suggesting) {
    setStatus(mosaicStatus, "正在自动分析路人经过片段，请稍候...");
    return;
  }
  if (state.mosaic.recommendations.length > 0) {
    setStatus(mosaicStatus, `已生成 ${state.mosaic.recommendations.length} 条自动推荐，可一键确认加入`, "ok");
    return;
  }
  if (state.mosaic.drawMode) {
    setStatus(mosaicStatus, "画框模式：拖拽圈选后，右侧工具栏会出现确认/取消/修改");
    return;
  }
  setStatus(mosaicStatus, "可点击“添加马赛克”开始圈选区域；下方正脸缩略图可快速跳转");
}

function setSize(size) {
  state.mosaic.size = size;
  document.querySelectorAll(".size-item").forEach(item => item.classList.toggle("active", item.dataset.size === size));
}

function currentDuration() {
  return Number.isFinite(mosaicVideo.duration) ? mosaicVideo.duration : 0;
}

function syncTimelineFromVideo() {
  const dur = currentDuration();
  const cur = Number(mosaicVideo.currentTime || 0);
  if (dur > 0) mosaicTimeline.value = String(Math.round((cur / dur) * 1000));
  mosaicTimeLabel.textContent = `${formatTime(cur)} / ${formatTime(dur)}`;
  drawOverlay();
}

function addMosaicMode() {
  if (!state.selected) {
    setStatus(mosaicStatus, "请先选择视频", "err");
    return;
  }
  if (state.mosaic.activeSegment) {
    setStatus(mosaicStatus, "当前已有未结束片段，请先确认结束", "err");
    return;
  }
  setDrawMode(true);
  state.mosaic.currentRegions = [];
  state.mosaic.pendingRegion = null;
  state.mosaic.draftRect = null;
  state.mosaic.finalized = false;
  refreshPendingActions();
  updateMosaicStatus();
  drawOverlay();
  updateToolbarState();
}

function confirmMosaicStart() {
  if (!state.selected) {
    setStatus(mosaicStatus, "请先选择视频", "err");
    return;
  }
  if (!state.mosaic.currentRegions.length) {
    setStatus(mosaicStatus, "请先画出至少一个马赛克区域", "err");
    return;
  }
  if (state.mosaic.pendingRegion) {
    setStatus(mosaicStatus, "请先处理当前待确认圈选", "err");
    return;
  }
  if (state.mosaic.activeSegment) {
    setStatus(mosaicStatus, "已有未结束片段", "err");
    return;
  }
  state.mosaic.activeSegment = {
    start_time: Number(mosaicVideo.currentTime || 0),
    regions: state.mosaic.currentRegions.map(r => ({ ...r })),
    size: state.mosaic.size,
  };
  setDrawMode(false);
  renderSegmentList();
  updateMosaicStatus();
  drawOverlay();
  updateToolbarState();
}

function confirmMosaicEnd() {
  const draft = state.mosaic.activeSegment;
  if (!draft) {
    setStatus(mosaicStatus, "请先确认马赛克开始", "err");
    return;
  }
  const endTime = Number(mosaicVideo.currentTime || 0);
  if (endTime <= draft.start_time) {
    setStatus(mosaicStatus, "结束时间需要晚于开始时间", "err");
    return;
  }
  state.mosaic.segments.push({
    start_time: draft.start_time,
    end_time: endTime,
    regions: draft.regions,
    size: draft.size,
  });
  state.mosaic.activeSegment = null;
  state.mosaic.currentRegions = [];
  state.mosaic.finalized = false;
  renderSegmentList();
  updateMosaicStatus();
  drawOverlay();
  updateToolbarState();
}

function finalizeMosaic() {
  if (state.mosaic.activeSegment) {
    setStatus(mosaicStatus, "存在未结束片段，请先确认结束", "err");
    return;
  }
  if (!state.mosaic.segments.length) {
    setStatus(mosaicStatus, "没有可提交的马赛克片段", "err");
    return;
  }
  state.mosaic.finalized = true;
  updateMosaicStatus();
  updateToolbarState();
}

async function autoSuggestPassers() {
  if (!state.selected) {
    setStatus(mosaicStatus, "请先选择视频", "err");
    return;
  }
  if (state.suggesting) return;
  state.suggesting = true;
  state.mosaic.recommendations = [];
  updateToolbarState();
  updateMosaicStatus();
  drawOverlay();

  try {
    const qs = new URLSearchParams({
      scope: state.selected.scope,
      name: state.selected.name,
      sensitivity: state.suggestSensitivity,
    });
    const res = await fetch(`/api/multi/auto_suggest_passers?${qs.toString()}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "自动推荐失败");
    if (data && data.eta_by_level) {
      const src = data.eta_by_level;
      state.suggestEtaByLevel = {
        conservative: normalizeEtaValue(src.conservative),
        standard: normalizeEtaValue(src.standard),
        aggressive: normalizeEtaValue(src.aggressive),
      };
      renderSensitivityUI();
    }
    state.mosaic.recommendations = Array.isArray(data.suggestions) ? data.suggestions : [];
    if (!state.mosaic.recommendations.length) {
      setStatus(mosaicStatus, "未识别到明显路人经过片段，可继续手动添加");
    } else {
      setStatus(mosaicStatus, `已生成 ${state.mosaic.recommendations.length} 条路人推荐，点击“一键确认推荐”即可加入`, "ok");
    }
  } catch (err) {
    setStatus(mosaicStatus, `自动推荐失败: ${err.message}`, "err");
  } finally {
    state.suggesting = false;
    updateToolbarState();
    drawOverlay();
  }
}

function applySuggestedSegments() {
  if (!state.mosaic.recommendations.length) {
    setStatus(mosaicStatus, "当前没有可确认的推荐片段", "err");
    return;
  }
  if (state.mosaic.activeSegment || state.mosaic.pendingRegion) {
    setStatus(mosaicStatus, "请先完成当前手动圈选/片段后再确认推荐", "err");
    return;
  }
  const incoming = state.mosaic.recommendations.map((s) => ({
    start_time: Number(s.start_time || 0),
    end_time: Number(s.end_time || 0),
    regions: (s.regions || []).map(r => ({ ...r })),
    size: String(s.size || state.mosaic.size || "large"),
  }));
  state.mosaic.segments.push(...incoming);
  state.mosaic.recommendations = [];
  state.mosaic.finalized = false;
  renderSegmentList();
  updateMosaicStatus();
  updateToolbarState();
  drawOverlay();
}

async function uploadNewVideo(file) {
  const custom = (multiUploadName.value || "").trim();
  setStatus(multiUploadStatus, "上传中...");
  const form = new FormData();
  form.append("video", file);
  if (custom) form.append("custom_name", custom);

  try {
    const res = await fetch("/api/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "上传失败");
    setStatus(multiUploadStatus, `上传成功：${data.original_name}`, "ok");
    uploadsBox.classList.remove("collapsed");
    showUploadTab("latest");
    await loadVideos();
    selectVideo({ scope: "upload", name: data.original_name, title: data.original_name, taskId: data.task_id || null });
  } catch (err) {
    setStatus(multiUploadStatus, `上传失败: ${err.message}`, "err");
  }
}

async function renderMosaicVideo() {
  if (!state.selected) {
    setStatus(renderStatus, "请先选择视频", "err");
    return;
  }
  if (!state.mosaic.finalized) {
    setStatus(renderStatus, "请先点击“完成所有马赛克生成”", "err");
    return;
  }
  if (state.rendering) return;

  state.rendering = true;
  renderMosaicBtn.disabled = true;
  setStatus(renderStatus, "渲染中，请稍候...");

  try {
    const res = await fetch("/api/multi/render_mosaic", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scope: state.selected.scope,
        video_name: state.selected.name,
        segments: state.mosaic.segments,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "渲染失败");

    setStatus(renderStatus, "渲染完成（当前阶段输出到 temp）", "ok");
    renderResult.style.display = "block";
    renderResultPath.textContent = `输出：temp/${data.output_name}`;
    renderResultVideo.src = `/api/multi/temp_file?name=${encodeURIComponent(data.output_name)}`;
    renderResultVideo.load();
    state.lastRenderedName = String(data.output_name || "");
    if (openOutputLocationBtn) openOutputLocationBtn.disabled = !state.lastRenderedName;
  } catch (err) {
    setStatus(renderStatus, `渲染失败: ${err.message}`, "err");
  } finally {
    state.rendering = false;
    renderMosaicBtn.disabled = false;
  }
}

async function openOutputLocation() {
  if (!state.lastRenderedName) {
    setStatus(renderStatus, "请先完成一次渲染", "err");
    return;
  }
  if (openOutputLocationBtn) openOutputLocationBtn.disabled = true;
  try {
    const res = await fetch("/api/multi/open_temp_location", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: state.lastRenderedName }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "打开失败");
    setStatus(renderStatus, "已打开输出文件所在位置", "ok");
  } catch (err) {
    setStatus(renderStatus, `打开失败: ${err.message}`, "err");
  } finally {
    if (openOutputLocationBtn) openOutputLocationBtn.disabled = !state.lastRenderedName;
  }
}

function bindEvents() {
  if (smartClipsToggle) {
    smartClipsToggle.addEventListener("click", () => smartClipsBox.classList.toggle("collapsed"));
  }
  if (uploadsToggle) {
    uploadsToggle.addEventListener("click", () => uploadsBox.classList.toggle("collapsed"));
  }

  uploadTabBtns.forEach((btn) => {
    btn.addEventListener("click", () => showUploadTab(btn.dataset.uploadTab));
  });

  if (multiUploadInput) {
    multiUploadInput.addEventListener("change", () => {
      const f = multiUploadInput.files && multiUploadInput.files[0];
      if (f) uploadNewVideo(f);
      multiUploadInput.value = "";
    });
  }

  if (mosaicVideo) {
    mosaicVideo.addEventListener("loadedmetadata", () => {
      syncTimelineFromVideo();
      resizeCanvas();
      state.suggestEtaByLevel = estimateSuggestEtaByDuration(currentDuration());
      renderSensitivityUI();
      const rate = Number(playbackRateSelect ? playbackRateSelect.value : 1);
      mosaicVideo.playbackRate = Number.isFinite(rate) && rate > 0 ? rate : 1;
      refreshPendingActions();
      updateToolbarState();
    });
    mosaicVideo.addEventListener("timeupdate", syncTimelineFromVideo);
  }

  if (playbackRateSelect) {
    playbackRateSelect.addEventListener("change", () => {
      const rate = Number(playbackRateSelect.value || 1);
      mosaicVideo.playbackRate = Number.isFinite(rate) && rate > 0 ? rate : 1;
    });
  }

  if (mosaicTimeline) {
    mosaicTimeline.addEventListener("input", () => {
      const dur = currentDuration();
      if (dur <= 0) return;
      const ratio = Number(mosaicTimeline.value || 0) / 1000;
      mosaicVideo.currentTime = dur * ratio;
      syncTimelineFromVideo();
    });
  }

  if (mosaicSizeList) {
    mosaicSizeList.addEventListener("click", (e) => {
      const el = e.target.closest(".size-item");
      if (!el) return;
      setSize(el.dataset.size || "small");
    });
  }
  if (suggestSensitivityList) {
    suggestSensitivityList.addEventListener("click", (e) => {
      const btn = e.target.closest(".sens-btn");
      if (!btn) return;
      const next = String(btn.dataset.sens || "standard");
      if (!["conservative", "standard", "aggressive"].includes(next)) return;
      state.suggestSensitivity = next;
      renderSensitivityUI();
    });
  }

  if (addMosaicBtn) addMosaicBtn.addEventListener("click", addMosaicMode);
  if (autoSuggestBtn) autoSuggestBtn.addEventListener("click", autoSuggestPassers);
  if (applySuggestBtn) applySuggestBtn.addEventListener("click", applySuggestedSegments);
  if (confirmStartBtn) confirmStartBtn.addEventListener("click", confirmMosaicStart);
  if (confirmEndBtn) confirmEndBtn.addEventListener("click", confirmMosaicEnd);
  if (finalizeMosaicBtn) finalizeMosaicBtn.addEventListener("click", finalizeMosaic);
  if (renderMosaicBtn) renderMosaicBtn.addEventListener("click", renderMosaicVideo);
  if (openOutputLocationBtn) openOutputLocationBtn.addEventListener("click", openOutputLocation);

  if (mosaicCanvas) {
    mosaicCanvas.addEventListener("mousedown", (e) => {
      if (!state.mosaic.drawMode || state.mosaic.pendingRegion) return;
      const rect = mosaicCanvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const norm = canvasToNorm(x, y);
      if (!norm) return;
      state.mosaic.drawing = true;
      state.mosaic.startPoint = norm;
      state.mosaic.draftRect = null;
    });

    window.addEventListener("mousemove", (e) => {
      if (!state.mosaic.drawMode || !state.mosaic.drawing || !state.mosaic.startPoint) return;
      const rect = mosaicCanvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const norm = canvasToNorm(x, y);
      if (!norm) return;
      state.mosaic.draftRect = normalizeRect(state.mosaic.startPoint, norm);
      drawOverlay();
    });

    window.addEventListener("mouseup", () => {
      if (!state.mosaic.drawMode || !state.mosaic.drawing) return;
      state.mosaic.drawing = false;
      if (state.mosaic.draftRect && state.mosaic.draftRect.w > 0.01 && state.mosaic.draftRect.h > 0.01) {
        state.mosaic.pendingRegion = { ...state.mosaic.draftRect };
        // 单次圈选完成后退出画框，进入“就地确认/取消/修改”步骤
        setDrawMode(false);
      }
      state.mosaic.startPoint = null;
      state.mosaic.draftRect = null;
      refreshPendingActions();
      drawOverlay();
      updateMosaicStatus();
      updateToolbarState();
    });
  }

  if (regionConfirmBtn) regionConfirmBtn.addEventListener("click", onRegionConfirm);
  if (regionCancelBtn) regionCancelBtn.addEventListener("click", onRegionCancel);
  if (regionModifyBtn) regionModifyBtn.addEventListener("click", onRegionModify);

  window.addEventListener("resize", resizeCanvas);
}

function init() {
  bindEvents();
  showUploadTab("latest");
  setSize("large");
  renderSensitivityUI();
  if (openOutputLocationBtn) openOutputLocationBtn.disabled = true;
  if (timelineStrip) timelineStrip.innerHTML = `<div class="status">选择视频后生成缩略图</div>`;
  loadVideos();
  updateMosaicStatus();
  updateToolbarState();
}

init();
