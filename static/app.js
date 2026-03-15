/**
 * 攀岩视频智能跟随剪辑 - 前端交互逻辑
 */

// ── 状态 ─────────────────────────────────────────────────────────
const state = {
  taskId: null,
  videoMeta: null,
  keyframes: [],
  selectedKeyframe: null,
  aspect: "9:16",
  zoom: 30,
  zoomMode: "weak",
  smooth: 40,
  modelSize: "medium",
  followMode: "balanced",
  lostMode: "hold",
  processMode: "fast",
  interval: 5,         // 关键帧间隔（秒）
  maxCount: 30,        // 最多预览帧数
  device: "cpu",
  previewDebounce: null,
  analyzing: false,
  uploadNameLocked: false,
  historyRename: {
    taskId: null,
    oldName: "",
  },
  // 参考框选
  ref: {
    timeSec: 0,
    displayW: 0,
    displayH: 0,
    drawing: false,
    startX: 0, startY: 0,
    endX: 0,   endY: 0,
    confirmed: false,
    img: null,           // HTMLImageElement (当前参考帧)
  },
  correction: {
    open: false,
    frameIdx: null,
    timeSec: 0,
    image: null,
    displayW: 0,
    displayH: 0,
    videoW: 0,
    videoH: 0,
    candidates: [],
    selectedCandidateId: null,
    customRect: null,
    drawing: false,
    startX: 0,
    startY: 0,
    endX: 0,
    endY: 0,
  },
  result: {
    outputPath: null,
    runLogPath: null,
  },
  timing: {
    estimateSec: 0,
    processStartedAt: 0,
    emaSecPerPct: null,
  },
};

// ── DOM 引用 ──────────────────────────────────────────────────────
const dropZone       = document.getElementById("drop-zone");
const fileInput      = document.getElementById("file-input");
const uploadNameInput = document.getElementById("upload-name");
const nameConfirmBtn = document.getElementById("name-confirm-btn");
const nameEditBtn    = document.getElementById("name-edit-btn");
const namingDateInput = document.getElementById("naming-date");
const namingGymSelect = document.getElementById("naming-gym-select");
const namingGymAddBtn = document.getElementById("naming-gym-add-btn");
const namingGradeSelect = document.getElementById("naming-grade-select");
const namingGradeAddBtn = document.getElementById("naming-grade-add-btn");
const namingColorSelect = document.getElementById("naming-color-select");
const namingColorAddBtn = document.getElementById("naming-color-add-btn");
const namingApplyBtn = document.getElementById("naming-apply-btn");
const namingPreviewEl = document.getElementById("naming-preview");
const historyRenameModal = document.getElementById("history-rename-modal");
const historyRenameMeta = document.getElementById("history-rename-meta");
const historyRenameCloseBtn = document.getElementById("history-rename-close-btn");
const historyRenameDateInput = document.getElementById("history-rename-date");
const historyRenameGymSelect = document.getElementById("history-rename-gym-select");
const historyRenameGymAddBtn = document.getElementById("history-rename-gym-add-btn");
const historyRenameGradeSelect = document.getElementById("history-rename-grade-select");
const historyRenameGradeAddBtn = document.getElementById("history-rename-grade-add-btn");
const historyRenameColorSelect = document.getElementById("history-rename-color-select");
const historyRenameColorAddBtn = document.getElementById("history-rename-color-add-btn");
const historyRenameNameInput = document.getElementById("history-rename-name-input");
const historyRenameGenerateBtn = document.getElementById("history-rename-generate-btn");
const historyRenameConfirmBtn = document.getElementById("history-rename-confirm-btn");
const historyRenameCancelBtn = document.getElementById("history-rename-cancel-btn");
const historyRenamePreviewEl = document.getElementById("history-rename-preview");
const uploadBar      = document.getElementById("upload-bar");
const uploadFill     = document.getElementById("upload-fill");
const videoInfoEl    = document.getElementById("video-info");
const viName         = document.getElementById("vi-name");
const viMeta         = document.getElementById("vi-meta");

const analyzeBtn     = document.getElementById("analyze-btn");
const analyzeIcon    = document.getElementById("analyze-icon");
const analyzeText    = document.getElementById("analyze-text");
const zoomSlider     = document.getElementById("zoom-slider");
const zoomVal        = document.getElementById("zoom-val");
const zoomModeSelect = document.getElementById("zoom-mode-select");
const smoothSlider   = document.getElementById("smooth-slider");
const smoothVal      = document.getElementById("smooth-val");
const modelSelect    = document.getElementById("model-select");
const followModeSelect = document.getElementById("follow-mode-select");
const lostModeSelect = document.getElementById("lost-mode-select");
const processModeSelect = document.getElementById("process-mode-select");
const intervalSlider = document.getElementById("interval-slider");
const intervalVal    = document.getElementById("interval-val");
const maxcountSlider = document.getElementById("maxcount-slider");
const maxcountVal    = document.getElementById("maxcount-val");
// Reference selector
const referenceCard  = document.getElementById("reference-card");
const refTimeSlider  = document.getElementById("ref-time-slider");
const refTimeVal     = document.getElementById("ref-time-val");
const refCanvas      = document.getElementById("ref-canvas");
const refPlaceholder = document.getElementById("ref-placeholder");
const refHint        = document.getElementById("ref-hint");
const refResetBtn    = document.getElementById("ref-reset-btn");
const refConfirmBtn  = document.getElementById("ref-confirm-btn");
const refConfirmedBadge = document.getElementById("ref-confirmed-badge");
const refCtx         = refCanvas.getContext("2d");
const aspectBtns     = document.querySelectorAll(".aspect-btn");

const previewSection = document.getElementById("preview-section");
const previewStrip   = document.getElementById("preview-strip");
const croppedGrid    = document.getElementById("cropped-grid");
const largePrevWrap  = document.getElementById("large-preview-wrap");
const largePreview   = document.getElementById("large-preview");
const largePrevInfo  = document.getElementById("large-preview-info");
const correctBtn     = document.getElementById("correct-btn");
const clearCorrectBtn = document.getElementById("clear-correct-btn");

const processCard    = document.getElementById("process-card");
const processBtn     = document.getElementById("process-btn");
const estTime        = document.getElementById("est-time");

const progressSect   = document.getElementById("progress-section");
const progressFill   = document.getElementById("progress-fill");
const progressMsg    = document.getElementById("progress-msg");
const progressPct    = document.getElementById("progress-pct");
const progressEta    = document.getElementById("progress-eta");
const progressError  = document.getElementById("progress-error");

const downloadSect   = document.getElementById("download-section");
const downloadBtn    = document.getElementById("download-btn");
const resultPathEl   = document.getElementById("result-path");
const openVideoBtn   = document.getElementById("open-video-btn");
const openFolderBtn  = document.getElementById("open-folder-btn");
const copyPathBtn    = document.getElementById("copy-path-btn");

const toast          = document.getElementById("toast");
const deviceBadge    = document.getElementById("device-badge");

// Correction modal
const corrModal      = document.getElementById("corr-modal");
const corrCanvas     = document.getElementById("corr-canvas");
const corrCtx        = corrCanvas.getContext("2d");
const corrMeta       = document.getElementById("corr-meta");
const corrHint       = document.getElementById("corr-hint");
const corrCloseBtn   = document.getElementById("corr-close-btn");
const corrSaveBtn    = document.getElementById("corr-save-btn");
const corrRemoveBtn  = document.getElementById("corr-remove-btn");
const completedCompareModal = document.getElementById("completed-compare-modal");
const completedCompareCloseBtn = document.getElementById("completed-compare-close-btn");
const completedCompareTitle = document.getElementById("completed-compare-title");
const completedCompareInputVideo = document.getElementById("completed-compare-input-video");
const completedCompareOutputVideo = document.getElementById("completed-compare-output-video");
const comparePlayBtn = document.getElementById("compare-play-btn");
const compareMuteBtn = document.getElementById("compare-mute-btn");
const compareProgress = document.getElementById("compare-progress");
const compareTimeLabel = document.getElementById("compare-time-label");
const compareSyncState = {
  dragging: false,
  syncing: false,
};

if (deviceBadge) {
  const txt = deviceBadge.textContent || "";
  if (txt.includes("MPS")) state.device = "mps";
  else if (txt.includes("CUDA")) state.device = "cuda";
  else state.device = "cpu";
}

// ── Toast ─────────────────────────────────────────────────────────
function showToast(msg, isError = false, duration = 3000) {
  toast.textContent = msg;
  toast.className = "show" + (isError ? " error" : "");
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => { toast.className = ""; }, duration);
}

function clampInt(value, min, max, fallback) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, Math.round(n)));
}

function pickOption(value, allowed, fallback) {
  return allowed.includes(value) ? value : fallback;
}

function collectProcessConfig() {
  return {
    aspect: state.aspect,
    zoom: state.zoom,
    zoomMode: state.zoomMode,
    smooth: state.smooth,
    modelSize: state.modelSize,
    followMode: state.followMode,
    lostMode: state.lostMode,
    processMode: state.processMode,
    interval: state.interval,
    maxCount: state.maxCount,
  };
}

function saveLastProcessConfig() {
  try {
    localStorage.setItem(LAST_PROCESS_CONFIG_KEY, JSON.stringify(collectProcessConfig()));
  } catch (_) {
    // ignore storage failures
  }
}

function loadLastProcessConfig() {
  try {
    const raw = localStorage.getItem(LAST_PROCESS_CONFIG_KEY);
    if (!raw) return null;
    const cfg = JSON.parse(raw);
    if (!cfg || typeof cfg !== "object") return null;
    return cfg;
  } catch {
    return null;
  }
}

function applyProcessConfigToStateAndUI(cfg) {
  if (!cfg || typeof cfg !== "object") return;

  state.aspect = pickOption(cfg.aspect, ASPECT_OPTIONS, state.aspect);
  state.zoom = clampInt(cfg.zoom, 20, 95, state.zoom);
  state.zoomMode = pickOption(cfg.zoomMode, ZOOM_MODE_OPTIONS, state.zoomMode);
  state.smooth = clampInt(cfg.smooth, 1, 100, state.smooth);
  state.modelSize = pickOption(cfg.modelSize, MODEL_OPTIONS, state.modelSize);
  state.followMode = pickOption(cfg.followMode, FOLLOW_MODE_OPTIONS, state.followMode);
  state.lostMode = pickOption(cfg.lostMode, LOST_MODE_OPTIONS, state.lostMode);
  state.processMode = pickOption(cfg.processMode, PROCESS_MODE_OPTIONS, state.processMode);
  state.interval = clampInt(cfg.interval, 1, 30, state.interval);
  state.maxCount = clampInt(cfg.maxCount, 4, 30, state.maxCount);

  aspectBtns.forEach(btn => {
    btn.classList.toggle("active", btn.dataset.aspect === state.aspect);
  });

  if (zoomSlider) zoomSlider.value = String(state.zoom);
  if (zoomVal) zoomVal.textContent = state.zoom + "%";
  if (zoomModeSelect) zoomModeSelect.value = state.zoomMode;
  if (smoothSlider) smoothSlider.value = String(state.smooth);
  if (smoothVal) smoothVal.textContent = String(state.smooth);
  if (modelSelect) modelSelect.value = state.modelSize;
  if (followModeSelect) followModeSelect.value = state.followMode;
  if (lostModeSelect) lostModeSelect.value = state.lostMode;
  if (processModeSelect) processModeSelect.value = state.processMode;
  if (intervalSlider) intervalSlider.value = String(state.interval);
  if (intervalVal) intervalVal.textContent = state.interval + " 秒";
  if (maxcountSlider) maxcountSlider.value = String(state.maxCount);
  if (maxcountVal) maxcountVal.textContent = state.maxCount + " 张";
}

const NAMING_GYM_KEY = "naming_custom_gyms";
const NAMING_GYM_LABELS_KEY = "naming_gym_labels";
const NAMING_GRADE_KEY = "naming_custom_grades";
const NAMING_COLOR_KEY = "naming_custom_colors";
const LAST_PROCESS_CONFIG_KEY = "last_process_config_v1";
const ASPECT_OPTIONS = ["9:16", "1:1", "16:9"];
const MODEL_OPTIONS = ["nano", "small", "medium"];
const ZOOM_MODE_OPTIONS = ["weak", "fixed"];
const FOLLOW_MODE_OPTIONS = ["balanced", "stable", "tight"];
const LOST_MODE_OPTIONS = ["hold", "center"];
const PROCESS_MODE_OPTIONS = ["fast", "quality"];
const DEFAULT_GYMS = [
  "goat1",
  "goat2",
  "vmore1",
  "vmore2",
  "infinite",
  "shenzhen_lightening",
  "shenzhen_banana",
];
const DEFAULT_GYM_LABELS = {
  infinite: "无界攀岩",
  shenzhen_lightening: "深圳闪电",
  shenzhen_banana: "深圳香蕉",
};
const DEFAULT_GRADES = ["5.9", "5.10a", "5.10b", "5.10c", "5.10d"];
const DEFAULT_COLORS = [
  { zh: "绿", en: "green" },
  { zh: "紫", en: "purple" },
  { zh: "橙", en: "orange" },
  { zh: "黑", en: "black" },
  { zh: "红", en: "red" },
  { zh: "黄", en: "yellow" },
  { zh: "浅蓝", en: "lightblue" },
  { zh: "深蓝", en: "darkblue" },
];

function todayISO() {
  const d = new Date();
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

function normalizeOptionValue(raw) {
  return (raw || "")
    .trim()
    .replace(/\s+/g, "")
    .replace(/[^0-9a-zA-Z._-]/g, "")
    .toLowerCase();
}

function loadCustomOptions(storageKey) {
  try {
    const text = localStorage.getItem(storageKey);
    const arr = JSON.parse(text || "[]");
    return Array.isArray(arr) ? arr.filter(Boolean) : [];
  } catch {
    return [];
  }
}

function saveCustomOptions(storageKey, arr) {
  localStorage.setItem(storageKey, JSON.stringify(arr));
}

function loadGymLabels() {
  try {
    const raw = localStorage.getItem(NAMING_GYM_LABELS_KEY);
    const parsed = JSON.parse(raw || "{}");
    const out = { ...DEFAULT_GYM_LABELS };
    if (!parsed || typeof parsed !== "object") return out;
    Object.keys(parsed).forEach((k) => {
      const key = normalizeOptionValue(k);
      const val = String(parsed[k] || "").trim();
      if (!key || !val) return;
      out[key] = val;
    });
    // 兼容历史拼写：lightning -> lightening
    if (out.shenzhen_lightning && !out.shenzhen_lightening) {
      out.shenzhen_lightening = out.shenzhen_lightning;
    }
    if (out.shenzhen_lightning) {
      delete out.shenzhen_lightning;
    }
    return out;
  } catch {
    return { ...DEFAULT_GYM_LABELS };
  }
}

function saveGymLabels(labels) {
  const merged = { ...DEFAULT_GYM_LABELS };
  Object.keys(labels || {}).forEach((k) => {
    let key = normalizeOptionValue(k);
    if (key === "shenzhen_lightning") key = "shenzhen_lightening";
    const val = String(labels[k] || "").trim();
    if (!key || !val) return;
    merged[key] = val;
  });
  localStorage.setItem(NAMING_GYM_LABELS_KEY, JSON.stringify(merged));
}

function getGymDisplayName(gymKey) {
  let key = normalizeOptionValue(gymKey);
  if (key === "shenzhen_lightning") key = "shenzhen_lightening";
  if (!key) return "";
  const labels = loadGymLabels();
  return labels[key] || key;
}

function fillGymSelect(selectEl, gymOptions) {
  if (!selectEl) return;
  const current = selectEl.value;
  const labels = loadGymLabels();
  selectEl.innerHTML = "";
  gymOptions.forEach((gym) => {
    const opt = document.createElement("option");
    opt.value = gym;
    const zh = labels[gym];
    opt.textContent = zh ? `${zh} (${gym})` : gym;
    selectEl.appendChild(opt);
  });
  if (gymOptions.includes(current)) selectEl.value = current;
}

function fillPlainSelect(selectEl, options) {
  if (!selectEl) return;
  const current = selectEl.value;
  selectEl.innerHTML = "";
  options.forEach(v => {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    selectEl.appendChild(opt);
  });
  if (options.includes(current)) selectEl.value = current;
}

function fillColorSelect(selectEl) {
  if (!selectEl) return;
  const current = selectEl.value;
  selectEl.innerHTML = "";
  const colorMap = new Map();
  DEFAULT_COLORS.forEach(c => {
    colorMap.set((c.en || "").toLowerCase(), c);
  });
  loadCustomColorOptions().forEach(c => {
    const enKey = (c.en || "").toLowerCase();
    if (!enKey) return;
    if (!colorMap.has(enKey)) colorMap.set(enKey, c);
  });
  const colors = Array.from(colorMap.values());
  colors.forEach(c => {
    const opt = document.createElement("option");
    opt.value = c.en;
    opt.textContent = `${c.zh} (${c.en})`;
    selectEl.appendChild(opt);
  });
  if (!colors.length) return;
  selectEl.value = colors.some(c => c.en === current) ? current : colors[0].en;
}

function refreshNamingSelects() {
  const gyms = [...DEFAULT_GYMS, ...loadCustomOptions(NAMING_GYM_KEY)];
  const grades = [...DEFAULT_GRADES, ...loadCustomOptions(NAMING_GRADE_KEY)];
  const uniqGyms = [...new Set(gyms)];
  const uniqGrades = [...new Set(grades)];
  fillGymSelect(namingGymSelect, uniqGyms);
  fillPlainSelect(namingGradeSelect, uniqGrades);
  fillGymSelect(historyRenameGymSelect, uniqGyms);
  fillPlainSelect(historyRenameGradeSelect, uniqGrades);
  fillColorSelect(namingColorSelect);
  fillColorSelect(historyRenameColorSelect);
}

function formatGradeToken(rawGrade) {
  return String(rawGrade || "").trim().replace(/\./g, "p").toLowerCase();
}

function dateTokenFromPicker(dateInputEl) {
  const iso = dateInputEl && dateInputEl.value ? dateInputEl.value : todayISO();
  return iso.replace(/-/g, "");
}

function buildRuleName(dateInputEl, gymSelectEl, gradeSelectEl, colorSelectEl) {
  const datePart = dateTokenFromPicker(dateInputEl);
  const gym = gymSelectEl ? (gymSelectEl.value || "").trim() : "";
  const gradeRaw = gradeSelectEl ? (gradeSelectEl.value || "").trim() : "";
  const grade = formatGradeToken(gradeRaw);
  const color = colorSelectEl ? (colorSelectEl.value || "").trim() : "";
  if (!datePart || !gym || !grade || !color) return "";
  return `${datePart}_${gym}_${grade}_${color}`;
}

function renderRuleNamePreview(previewEl, dateInputEl, gymSelectEl, gradeSelectEl, colorSelectEl) {
  if (!previewEl) return;
  const name = buildRuleName(dateInputEl, gymSelectEl, gradeSelectEl, colorSelectEl);
  previewEl.textContent = `预览：${name || "--"}`;
}

function renderQuickNamePreview() {
  renderRuleNamePreview(
    namingPreviewEl,
    namingDateInput,
    namingGymSelect,
    namingGradeSelect,
    namingColorSelect
  );
}

function renderHistoryRenamePreview() {
  renderRuleNamePreview(
    historyRenamePreviewEl,
    historyRenameDateInput,
    historyRenameGymSelect,
    historyRenameGradeSelect,
    historyRenameColorSelect
  );
}

function loadCustomColorOptions() {
  try {
    const text = localStorage.getItem(NAMING_COLOR_KEY);
    const arr = JSON.parse(text || "[]");
    if (!Array.isArray(arr)) return [];
    const list = [];
    arr.forEach(item => {
      if (typeof item === "string") {
        const en = normalizeOptionValue(item);
        if (!en) return;
        list.push({ zh: en, en });
        return;
      }
      const en = normalizeOptionValue(item && item.en ? item.en : "");
      const zhRaw = item && typeof item.zh === "string" ? item.zh.trim() : "";
      if (!en) return;
      list.push({ zh: zhRaw || en, en });
    });
    return list;
  } catch {
    return [];
  }
}

function saveCustomColorOptions(colors) {
  localStorage.setItem(NAMING_COLOR_KEY, JSON.stringify(colors));
}

function addNamingOption(kind, target = "upload") {
  const isGym = kind === "gym";
  const isGrade = kind === "grade";
  const isColor = kind === "color";
  const key = isGym ? NAMING_GYM_KEY : NAMING_GRADE_KEY;
  const label = isGym ? "岩馆英文名（例如 goat3）" : "难度英文名（例如 5.11a）";
  const input = prompt(
    isColor
      ? "请输入颜色：可输入“中文,english”（例如 粉,pink），或只输英文（例如 pink）"
      : `请输入${label}`
  );
  if (input == null) return;
  if (isColor) {
    const raw = input.trim();
    if (!raw) {
      showToast("新增颜色为空", true);
      return;
    }
    let zh = "";
    let enRaw = raw;
    if (raw.includes(",")) {
      const parts = raw.split(",");
      zh = (parts[0] || "").trim();
      enRaw = (parts[1] || "").trim();
    } else if (raw.includes("，")) {
      const parts = raw.split("，");
      zh = (parts[0] || "").trim();
      enRaw = (parts[1] || "").trim();
    }
    const en = normalizeOptionValue(enRaw);
    if (!en) {
      showToast("颜色英文值为空或包含非法字符", true);
      return;
    }
    const existingColors = [
      ...DEFAULT_COLORS,
      ...loadCustomColorOptions(),
    ];
    const exists = existingColors.some(c => (c.en || "").toLowerCase() === en.toLowerCase());
    if (exists) {
      showToast("该颜色已存在");
      return;
    }
    const customColors = loadCustomColorOptions();
    customColors.push({ zh: zh || en, en });
    saveCustomColorOptions(customColors);
    refreshNamingSelects();
    if (target === "history") {
      if (historyRenameColorSelect) historyRenameColorSelect.value = en;
    } else if (namingColorSelect) {
      namingColorSelect.value = en;
    }
    renderQuickNamePreview();
    renderHistoryRenamePreview();
    return;
  }

  const value = normalizeOptionValue(input);
  if (!value) {
    showToast("新增选项为空或包含非法字符", true);
    return;
  }
  let gymZhName = "";
  if (isGym) {
    const zhInput = prompt("可选：请输入岩馆中文名（直接留空可跳过）", "");
    if (zhInput !== null) gymZhName = String(zhInput || "").trim();
  }
  const defaults = isGym ? DEFAULT_GYMS : DEFAULT_GRADES;
  const existing = new Set([...defaults, ...loadCustomOptions(key)].map(v => v.toLowerCase()));
  if (existing.has(value.toLowerCase())) {
    if (isGym && gymZhName) {
      const labels = loadGymLabels();
      labels[value] = gymZhName;
      saveGymLabels(labels);
      refreshNamingSelects();
      if (target === "history") {
        if (historyRenameGymSelect) historyRenameGymSelect.value = value;
      } else if (namingGymSelect) {
        namingGymSelect.value = value;
      }
      renderQuickNamePreview();
      renderHistoryRenamePreview();
      showToast("岩馆已存在，中文名已更新");
      return;
    }
    showToast("该选项已存在");
    return;
  }
  const arr = loadCustomOptions(key);
  arr.push(value);
  saveCustomOptions(key, arr);
  if (isGym && gymZhName) {
    const labels = loadGymLabels();
    labels[value] = gymZhName;
    saveGymLabels(labels);
  }
  refreshNamingSelects();
  if (target === "history") {
    if (isGym && historyRenameGymSelect) historyRenameGymSelect.value = value;
    if (isGrade && historyRenameGradeSelect) historyRenameGradeSelect.value = value;
  } else {
    if (isGym && namingGymSelect) namingGymSelect.value = value;
    if (isGrade && namingGradeSelect) namingGradeSelect.value = value;
  }
  renderQuickNamePreview();
  renderHistoryRenamePreview();
}

async function applyQuickUploadName() {
  const generated = buildRuleName(
    namingDateInput,
    namingGymSelect,
    namingGradeSelect,
    namingColorSelect
  );
  if (!generated) {
    showToast("请先完成日期/岩馆/难度/颜色选择", true);
    return;
  }
  if (state.uploadNameLocked) setUploadNameLocked(false);
  if (uploadNameInput) uploadNameInput.value = generated;
  await confirmUploadName();
}

function stripExt(name) {
  return (name || "").replace(/\.[^.]+$/, "").trim();
}

function setUploadNameLocked(locked) {
  state.uploadNameLocked = !!locked;
  if (uploadNameInput) uploadNameInput.readOnly = !!locked;
  if (nameConfirmBtn) nameConfirmBtn.disabled = !!locked;
  if (nameEditBtn) nameEditBtn.disabled = !locked;
}

async function confirmUploadName() {
  const name = uploadNameInput ? (uploadNameInput.value || "").trim() : "";
  if (!name) {
    showToast("请先输入名称", true);
    return;
  }

  if (!state.taskId) {
    setUploadNameLocked(true);
    showToast("名称已确认，上传时将使用该名称");
    return;
  }

  if (nameConfirmBtn) nameConfirmBtn.disabled = true;
  try {
    const res = await fetch("/api/rename_upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task_id: state.taskId,
        new_name: name,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.error || "重命名失败", true);
      if (nameConfirmBtn) nameConfirmBtn.disabled = false;
      return;
    }
    const saved = data.original_name || name;
    if (uploadNameInput) uploadNameInput.value = stripExt(saved);
    viName.textContent = saved;
    setUploadNameLocked(true);
    loadHistory();
    showToast(`✅ 已确认名称：${saved}`);
  } catch (e) {
    showToast("重命名失败: " + e.message, true);
    if (nameConfirmBtn) nameConfirmBtn.disabled = false;
  }
}

function unlockUploadName() {
  setUploadNameLocked(false);
  if (uploadNameInput) uploadNameInput.focus();
}

function normalizeISODate(raw) {
  const text = String(raw || "").trim();
  if (/^\d{4}-\d{2}-\d{2}$/.test(text)) return text;
  return "";
}

function applyCaptureDateToUploadNaming(captureDate) {
  const iso = normalizeISODate(captureDate);
  if (!iso || !namingDateInput) return;
  namingDateInput.value = iso;
  renderQuickNamePreview();
}

function gradeTokenToDisplay(token) {
  const txt = String(token || "").trim().toLowerCase();
  if (!txt) return "";
  return txt.replace(/^(\d+)p/, "$1.");
}

function allGymOptions() {
  const gyms = [...DEFAULT_GYMS, ...loadCustomOptions(NAMING_GYM_KEY)];
  const normalized = gyms
    .map(g => normalizeOptionValue(g))
    .filter(Boolean)
    .map(g => (g === "shenzhen_lightning" ? "shenzhen_lightening" : g));
  return [...new Set(normalized)];
}

function parseStructuredName(originalName) {
  const base = stripExt(originalName || "");
  const parts = base.split("_").filter(Boolean);
  const parsed = {
    base,
    dateToken: "",
    gymToken: "",
    gradeToken: "",
    colorToken: "",
  };
  if (parts.length < 2 || !/^\d{8}$/.test(parts[0])) return parsed;

  parsed.dateToken = parts[0];
  const rest = parts.slice(1);
  const gyms = allGymOptions().sort((a, b) => b.split("_").length - a.split("_").length);
  let matchedGym = "";
  let restAfterGym = rest;
  for (const gym of gyms) {
    const gymParts = gym.split("_");
    const matched = gymParts.every((seg, idx) => (rest[idx] || "").toLowerCase() === seg);
    if (matched) {
      matchedGym = gym;
      restAfterGym = rest.slice(gymParts.length);
      break;
    }
  }

  if (!matchedGym) {
    if (rest.length >= 3) {
      matchedGym = rest.slice(0, -2).join("_");
      restAfterGym = rest.slice(-2);
    } else {
      matchedGym = rest[0] || "";
      restAfterGym = rest.slice(1);
    }
  }

  parsed.gymToken = normalizeOptionValue(matchedGym);
  const knownColors = new Set(
    [...DEFAULT_COLORS.map(c => c.en), ...loadCustomColorOptions().map(c => c.en)]
      .map(v => String(v || "").toLowerCase())
  );
  if (restAfterGym.length >= 2) {
    parsed.gradeToken = String(restAfterGym[0] || "").toLowerCase();
    parsed.colorToken = String(restAfterGym[1] || "").toLowerCase();
  } else if (restAfterGym.length === 1) {
    const only = String(restAfterGym[0] || "").toLowerCase();
    if (knownColors.has(only)) parsed.colorToken = only;
    else parsed.gradeToken = only;
  }
  return parsed;
}

function historyDisplayTitle(originalName) {
  const p = parseStructuredName(originalName);
  if (!p.dateToken || !p.gymToken) return stripExt(originalName || "");
  const gymLabel = getGymDisplayName(p.gymToken);
  const gradeLabel = gradeTokenToDisplay(p.gradeToken);
  if (gymLabel && gradeLabel) return `${gymLabel} · ${gradeLabel}`;
  if (gymLabel) return gymLabel;
  return stripExt(originalName || "");
}

function openHistoryRenameModal(uploadMeta) {
  if (!historyRenameModal || !uploadMeta) return;
  state.historyRename.taskId = uploadMeta.task_id;
  state.historyRename.oldName = uploadMeta.original_name || "";
  if (historyRenameMeta) {
    historyRenameMeta.textContent = `当前：${uploadMeta.original_name || "--"}`;
  }

  const parsed = parseStructuredName(uploadMeta.original_name || "");
  const base = parsed.base;
  const captureDate = normalizeISODate(uploadMeta.capture_date);
  if (historyRenameDateInput) {
    if (captureDate) historyRenameDateInput.value = captureDate;
    else if (/^\d{8}$/.test(parsed.dateToken || "")) {
      historyRenameDateInput.value = `${parsed.dateToken.slice(0, 4)}-${parsed.dateToken.slice(4, 6)}-${parsed.dateToken.slice(6, 8)}`;
    } else {
      historyRenameDateInput.value = todayISO();
    }
  }

  refreshNamingSelects();
  if (historyRenameGymSelect && parsed.gymToken) historyRenameGymSelect.value = parsed.gymToken;
  if (historyRenameGradeSelect && parsed.gradeToken) {
    const displayGrade = gradeTokenToDisplay(parsed.gradeToken);
    if ([...historyRenameGradeSelect.options].some(o => o.value === displayGrade)) {
      historyRenameGradeSelect.value = displayGrade;
    }
  }
  if (historyRenameColorSelect && parsed.colorToken) {
    const c = parsed.colorToken.toLowerCase();
    if ([...historyRenameColorSelect.options].some(o => o.value === c)) {
      historyRenameColorSelect.value = c;
    }
  }
  if (historyRenameNameInput) historyRenameNameInput.value = base;
  renderHistoryRenamePreview();
  historyRenameModal.classList.add("show");
}

function closeHistoryRenameModal() {
  if (!historyRenameModal) return;
  historyRenameModal.classList.remove("show");
}

function applyHistoryRenameGeneratedName() {
  if (!historyRenameNameInput) return;
  const generated = buildRuleName(
    historyRenameDateInput,
    historyRenameGymSelect,
    historyRenameGradeSelect,
    historyRenameColorSelect
  );
  if (!generated) {
    showToast("请先完成日期/岩馆/难度/颜色选择", true);
    return;
  }
  historyRenameNameInput.value = generated;
  renderHistoryRenamePreview();
}

async function submitHistoryRename() {
  const taskId = state.historyRename.taskId;
  const nextName = historyRenameNameInput ? historyRenameNameInput.value.trim() : "";
  if (!taskId) return;
  if (!nextName) {
    showToast("名称不能为空", true);
    return;
  }
  if (historyRenameConfirmBtn) historyRenameConfirmBtn.disabled = true;
  try {
    const res = await fetch("/api/rename_history_upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task_id: taskId,
        new_name: nextName,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.error || "重命名失败", true);
      return;
    }
    const outCount = Number(data.renamed_output_count || 0);
    showToast(`✅ 已重命名（同步更新输出 ${outCount} 个）`);
    if (viName && viName.textContent === state.historyRename.oldName) {
      viName.textContent = data.original_name || state.historyRename.oldName;
      if (uploadNameInput) uploadNameInput.value = stripExt(data.original_name || "");
    }
    closeHistoryRenameModal();
    await loadHistory();
  } catch (err) {
    showToast("重命名失败: " + err.message, true);
  } finally {
    if (historyRenameConfirmBtn) historyRenameConfirmBtn.disabled = false;
  }
}

// ── 历史上传 ──────────────────────────────────────────────────────
const historyList    = document.getElementById("history-list");
const historyRefresh = document.getElementById("history-refresh");
const historySection = document.getElementById("history-section");
const historyToggle = document.getElementById("history-toggle");
const completedList = document.getElementById("completed-list");
const completedSection = document.getElementById("completed-section");
const completedToggle = document.getElementById("completed-toggle");
const completedTabMeta = document.getElementById("completed-tab-meta");

async function loadHistory() {
  historyList.innerHTML = `<div style="color:#444;font-size:13px;padding:8px">加载中...</div>`;
  if (completedList) {
    completedList.innerHTML = `<div style="color:#444;font-size:13px;padding:8px">加载中...</div>`;
  }
  try {
    const [uploadsRes, completedRes] = await Promise.all([
      fetch("/api/uploads"),
      fetch("/api/completed_clips"),
    ]);
    if (!uploadsRes.ok || !completedRes.ok) {
      throw new Error("history fetch failed");
    }
    const uploadsData = await uploadsRes.json();
    const completedData = await completedRes.json();
    renderHistory(uploadsData.uploads || []);
    renderCompletedClips(completedData.clips || []);
  } catch (e) {
    historyList.innerHTML = `<div style="color:#f87171;font-size:12px;padding:8px">加载失败</div>`;
    if (completedList) {
      completedList.innerHTML = `<div style="color:#f87171;font-size:12px;padding:8px">加载失败</div>`;
    }
  }
}

function normalizeCaptureDate(rawDate) {
  const txt = String(rawDate || "").trim();
  if (/^\d{4}-\d{2}-\d{2}$/.test(txt)) return txt;
  return "";
}

function historyGroupKeyFromCaptureDate(captureDate) {
  return normalizeCaptureDate(captureDate) || "unknown";
}

function historyGroupLabel(groupKey) {
  return groupKey === "unknown" ? "未知日期" : groupKey;
}

function sortHistoryGroupKeysDesc(a, b) {
  if (a === "unknown" && b === "unknown") return 0;
  if (a === "unknown") return 1;
  if (b === "unknown") return -1;
  return b.localeCompare(a);
}

function parseHistoryTagsFromName(originalName) {
  const p = parseStructuredName(originalName);
  const gymKey = p.gymToken || "";
  const gymLabel = gymKey ? getGymDisplayName(gymKey) : "";
  const grade = p.gradeToken ? gradeTokenToDisplay(p.gradeToken) : "";
  return { gymKey, gymLabel, grade };
}

const HISTORY_GYM_PALETTE = [
  { bg: "rgba(59,130,246,0.20)", border: "rgba(96,165,250,0.42)", text: "#bfdbfe" },
  { bg: "rgba(16,185,129,0.20)", border: "rgba(52,211,153,0.42)", text: "#a7f3d0" },
  { bg: "rgba(245,158,11,0.20)", border: "rgba(251,191,36,0.42)", text: "#fde68a" },
  { bg: "rgba(244,114,182,0.20)", border: "rgba(244,114,182,0.42)", text: "#fbcfe8" },
  { bg: "rgba(99,102,241,0.20)", border: "rgba(129,140,248,0.42)", text: "#c7d2fe" },
];

const HISTORY_GRADE_PALETTE = [
  { bg: "rgba(132,204,22,0.18)", border: "rgba(163,230,53,0.40)", text: "#d9f99d" },
  { bg: "rgba(14,165,233,0.18)", border: "rgba(56,189,248,0.40)", text: "#bae6fd" },
  { bg: "rgba(168,85,247,0.18)", border: "rgba(192,132,252,0.40)", text: "#e9d5ff" },
  { bg: "rgba(251,146,60,0.18)", border: "rgba(251,191,36,0.40)", text: "#fed7aa" },
  { bg: "rgba(248,113,113,0.18)", border: "rgba(252,165,165,0.40)", text: "#fecaca" },
];

function hashTagValue(text) {
  const s = String(text || "");
  let h = 0;
  for (let i = 0; i < s.length; i++) {
    h = ((h << 5) - h + s.charCodeAt(i)) | 0;
  }
  return Math.abs(h);
}

function gymTagColor(gym) {
  const raw = String(gym || "").trim().toLowerCase();
  const normalized = normalizeOptionValue(raw);
  const key = normalized || raw;
  const fixed = {
    goat1: { bg: "rgba(59,130,246,0.20)", border: "rgba(96,165,250,0.42)", text: "#bfdbfe" },
    goat2: { bg: "rgba(16,185,129,0.20)", border: "rgba(52,211,153,0.42)", text: "#a7f3d0" },
    vmore1: { bg: "rgba(245,158,11,0.20)", border: "rgba(251,191,36,0.42)", text: "#fde68a" },
    vmore2: { bg: "rgba(244,114,182,0.20)", border: "rgba(244,114,182,0.42)", text: "#fbcfe8" },
    infinite: { bg: "rgba(99,102,241,0.20)", border: "rgba(129,140,248,0.42)", text: "#c7d2fe" },
  };
  if (fixed[key]) return fixed[key];
  return HISTORY_GYM_PALETTE[hashTagValue(key) % HISTORY_GYM_PALETTE.length];
}

function gradeTagColor(grade) {
  const key = String(grade || "").toLowerCase();
  return HISTORY_GRADE_PALETTE[hashTagValue(key) % HISTORY_GRADE_PALETTE.length];
}

function tagStyle(c) {
  return `background:${c.bg};border-color:${c.border};color:${c.text};`;
}

function formatClipZoomText(zoom) {
  const n = Number(zoom);
  if (!Number.isFinite(n) || n <= 0) return "--";
  const pct = n <= 1.5 ? n * 100 : n;
  const rounded = Math.round(pct * 10) / 10;
  return `${Number.isInteger(rounded) ? rounded.toFixed(0) : rounded.toFixed(1)}%`;
}

function formatClipSmoothText(smooth) {
  const n = Number(smooth);
  if (!Number.isFinite(n) || n < 0) return "--";
  const rounded = Math.round(n * 10) / 10;
  return Number.isInteger(rounded) ? rounded.toFixed(0) : rounded.toFixed(1);
}

function closeCompletedCompareModal() {
  if (!completedCompareModal) return;
  completedCompareModal.classList.remove("show");
  compareSyncState.dragging = false;
  if (completedCompareInputVideo) {
    completedCompareInputVideo.pause();
    completedCompareInputVideo.removeAttribute("src");
    completedCompareInputVideo.load();
  }
  if (completedCompareOutputVideo) {
    completedCompareOutputVideo.pause();
    completedCompareOutputVideo.removeAttribute("src");
    completedCompareOutputVideo.load();
  }
  updateCompareControls();
}

function applyCompareVideoLayout() {
  if (!completedCompareModal || !completedCompareInputVideo || !completedCompareOutputVideo) return;
  const iw = Number(completedCompareInputVideo.videoWidth || 0);
  const ih = Number(completedCompareInputVideo.videoHeight || 0);
  const ow = Number(completedCompareOutputVideo.videoWidth || 0);
  const oh = Number(completedCompareOutputVideo.videoHeight || 0);

  const ratios = [];
  if (iw > 0 && ih > 0) ratios.push(iw / ih);
  if (ow > 0 && oh > 0) ratios.push(ow / oh);
  const avgRatio = ratios.length ? (ratios.reduce((a, b) => a + b, 0) / ratios.length) : (9 / 16);
  const isPortrait = avgRatio < 0.95;

  const vh = window.innerHeight || 900;
  const targetPx = isPortrait ? Math.round(vh * 0.70) : Math.round(vh * 0.46);
  const clampedPx = Math.max(280, Math.min(760, targetPx));
  completedCompareModal.style.setProperty("--compare-video-height", `${clampedPx}px`);
}

function getCompareVideos() {
  const list = [];
  if (completedCompareInputVideo && completedCompareInputVideo.src) list.push(completedCompareInputVideo);
  if (completedCompareOutputVideo && completedCompareOutputVideo.src) list.push(completedCompareOutputVideo);
  return list;
}

function getCompareMasterVideo() {
  if (completedCompareOutputVideo && completedCompareOutputVideo.src) return completedCompareOutputVideo;
  if (completedCompareInputVideo && completedCompareInputVideo.src) return completedCompareInputVideo;
  return null;
}

function updateCompareControls() {
  const master = getCompareMasterVideo();
  const videos = getCompareVideos();
  const hasVideo = videos.length > 0;
  const duration = (master && Number.isFinite(master.duration) && master.duration > 0)
    ? master.duration
    : Math.max(...videos.map(v => (Number.isFinite(v.duration) ? v.duration : 0)), 0);
  const current = master ? Number(master.currentTime || 0) : 0;

  if (compareProgress) {
    compareProgress.disabled = !hasVideo || duration <= 0;
    if (!compareSyncState.dragging && duration > 0) {
      compareProgress.value = String(Math.round((current / duration) * 1000));
    }
  }
  if (compareTimeLabel) {
    compareTimeLabel.textContent = `${formatTime(current)} / ${formatTime(duration)}`;
  }
  if (comparePlayBtn) {
    const anyPlaying = videos.some(v => !v.paused && !v.ended);
    comparePlayBtn.textContent = anyPlaying ? "暂停" : "播放";
    comparePlayBtn.disabled = !hasVideo;
  }
  if (compareMuteBtn) {
    const muted = videos.length ? videos.every(v => v.muted) : true;
    compareMuteBtn.textContent = muted ? "有声" : "静音";
    compareMuteBtn.disabled = !hasVideo;
  }
}

function setCompareMuted(muted) {
  getCompareVideos().forEach((v) => {
    v.muted = !!muted;
  });
  updateCompareControls();
}

async function setComparePlaying(playing) {
  const videos = getCompareVideos();
  if (!videos.length) return;
  if (playing) {
    await Promise.all(videos.map(async (v) => {
      try { await v.play(); } catch (_) {}
    }));
  } else {
    videos.forEach(v => v.pause());
  }
  updateCompareControls();
}

async function syncPlayFromSource(sourceVideo) {
  if (compareSyncState.syncing) return;
  compareSyncState.syncing = true;
  try {
    const videos = getCompareVideos();
    await Promise.all(videos.map(async (v) => {
      if (v === sourceVideo) return;
      if (v.paused) {
        try { await v.play(); } catch (_) {}
      }
    }));
  } finally {
    compareSyncState.syncing = false;
  }
  updateCompareControls();
}

function syncPauseFromSource(sourceVideo) {
  if (compareSyncState.syncing) return;
  compareSyncState.syncing = true;
  try {
    getCompareVideos().forEach((v) => {
      if (v !== sourceVideo) v.pause();
    });
  } finally {
    compareSyncState.syncing = false;
  }
  updateCompareControls();
}

function seekCompareTo(seconds) {
  if (compareSyncState.syncing) return;
  const t = Math.max(0, Number(seconds) || 0);
  compareSyncState.syncing = true;
  getCompareVideos().forEach((v) => {
    if (Number.isFinite(v.duration) && t > v.duration) v.currentTime = v.duration;
    else v.currentTime = t;
  });
  compareSyncState.syncing = false;
  updateCompareControls();
}

function openCompletedCompareModal(clip) {
  if (!completedCompareModal || !clip) return;
  const outputName = String(clip.output_name || "").trim();
  const inputName = String(clip.input_name || "").trim();
  if (!outputName) {
    showToast("未找到已剪辑视频文件", true);
    return;
  }

  if (completedCompareTitle) {
    const name = historyDisplayTitle(clip.original_name || outputName);
    completedCompareTitle.textContent = `对比播放 · ${name}`;
  }
  if (completedCompareInputVideo) {
    completedCompareInputVideo.muted = true;
    if (inputName) {
      completedCompareInputVideo.src = `/api/video_preview_file?scope=upload&name=${encodeURIComponent(inputName)}`;
    } else {
      completedCompareInputVideo.removeAttribute("src");
    }
    completedCompareInputVideo.load();
  }
  if (completedCompareOutputVideo) {
    completedCompareOutputVideo.muted = true;
    completedCompareOutputVideo.src = `/api/video_preview_file?scope=output&name=${encodeURIComponent(outputName)}`;
    completedCompareOutputVideo.load();
  }

  completedCompareModal.classList.add("show");
  applyCompareVideoLayout();
  updateCompareControls();
  if (!inputName) {
    showToast("未找到对应原视频，仅可播放已完成剪辑", true, 2600);
  }
}

function renderHistory(uploads) {
  if (!uploads.length) {
    historyList.innerHTML = `<div style="color:#444;font-size:13px;padding:8px">暂无历史上传</div>`;
    return;
  }

  historyList.innerHTML = "";
  const sorted = [...uploads].sort((a, b) => Number(b.upload_time || 0) - Number(a.upload_time || 0));
  const latestUploadTime = Number(sorted[0]?.upload_time || 0);
  const latestTaskId = String(sorted[0]?.task_id || "");
  const groups = new Map();
  sorted.forEach(u => {
    const key = historyGroupKeyFromCaptureDate(u.capture_date);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(u);
  });

  const orderedGroupKeys = [...groups.keys()].sort(sortHistoryGroupKeysDesc);
  orderedGroupKeys.forEach((groupKey) => {
    const items = groups.get(groupKey) || [];
    const groupEl = document.createElement("div");
    groupEl.className = "history-group";
    const barEl = document.createElement("button");
    barEl.className = "history-group-bar";
    barEl.type = "button";
    barEl.innerHTML = `
      <span class="history-group-date">${historyGroupLabel(groupKey)}</span>
      <span class="history-group-meta">${items.length} 个视频</span>
      <span class="history-group-chevron">▾</span>`;

    const rowEl = document.createElement("div");
    rowEl.className = "history-group-row";
    groupEl.appendChild(barEl);
    groupEl.appendChild(rowEl);

    barEl.addEventListener("click", () => {
      groupEl.classList.toggle("collapsed");
    });

    items.forEach(u => {
      const card = document.createElement("div");
      card.className = "history-card" + (u.has_output ? " has-done" : "");
      card.dataset.taskId = u.task_id;

      const mins = Math.floor(u.duration / 60);
      const secs = Math.round(u.duration % 60);
      const title = historyDisplayTitle(u.original_name);
      const tags = parseHistoryTagsFromName(u.original_name);
      const uploadDateStr = new Date(u.upload_time * 1000).toLocaleDateString("zh-CN",
        { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
      const captureLabel = normalizeCaptureDate(u.capture_date)
        ? `拍摄 ${u.capture_date}`
        : `拍摄日期未知 · 上传 ${uploadDateStr}`;
      const isLatest = Number(u.upload_time || 0) === latestUploadTime && String(u.task_id || "") === latestTaskId;
      const gymTagHtml = tags.gymLabel
        ? `<span class="hc-tag gym" style="${tagStyle(gymTagColor(tags.gymKey || tags.gymLabel))}">${tags.gymLabel}</span>`
        : "";
      const gradeTagHtml = tags.grade
        ? `<span class="hc-tag grade" style="${tagStyle(gradeTagColor(tags.grade))}">${tags.grade}</span>`
        : "";
      const latestBadgeHtml = isLatest
        ? `<span class="hc-latest-badge">最新上传</span>`
        : "";
      const doneBadgeHtml = u.has_output
        ? `<span class="hc-done-badge" title="已完成剪辑">✓</span>`
        : "";

      card.innerHTML = `
        <div class="hc-thumb-wrap">
          <img src="${u.thumb_b64 ? "data:image/jpeg;base64," + u.thumb_b64 : ""}" alt="${u.original_name}" />
          ${doneBadgeHtml}
          ${latestBadgeHtml}
          <button class="hc-rename" title="重命名">✎</button>
          <button class="hc-delete" title="删除此记录">✕</button>
        </div>
        <div class="hc-info">
          <div class="hc-name" title="${u.original_name}">${title}</div>
          <div class="hc-meta">${mins}分${secs}秒 · ${u.width}×${u.height}</div>
          <div class="hc-meta">${captureLabel}</div>
          <div class="hc-tags">
            ${gymTagHtml}
            ${gradeTagHtml}
          </div>
        </div>`;

      // 选中
      card.addEventListener("click", (e) => {
        if (e.target.classList.contains("hc-delete") || e.target.classList.contains("hc-rename")) return;
        selectHistoryUpload(u, card);
      });

      // 重命名
      card.querySelector(".hc-rename").addEventListener("click", async (e) => {
        e.stopPropagation();
        openHistoryRenameModal(u);
      });

      // 删除
      card.querySelector(".hc-delete").addEventListener("click", async (e) => {
        e.stopPropagation();
        if (!confirm(`删除「${u.original_name}」的上传记录？`)) return;
        try {
          await fetch("/api/delete_upload", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ task_id: u.task_id }),
          });
          await loadHistory();
          showToast("已删除");
        } catch (e) {
          showToast("删除失败", true);
        }
      });

      rowEl.appendChild(card);
    });

    historyList.appendChild(groupEl);
  });
}

function renderCompletedClips(clips) {
  if (!completedList) return;
  const count = clips.length;
  if (completedTabMeta) completedTabMeta.textContent = `${count} 个视频`;
  if (!count) {
    completedList.innerHTML = `<div style="color:#444;font-size:13px;padding:8px">暂无已完成剪辑</div>`;
    return;
  }

  completedList.innerHTML = "";
  const sorted = [...clips].sort((a, b) => Number(b.finished_time || 0) - Number(a.finished_time || 0));
  const groups = new Map();
  sorted.forEach((c) => {
    const key = historyGroupKeyFromCaptureDate(c.capture_date);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(c);
  });

  const orderedGroupKeys = [...groups.keys()].sort(sortHistoryGroupKeysDesc);
  orderedGroupKeys.forEach((groupKey) => {
    const items = groups.get(groupKey) || [];
    const groupEl = document.createElement("div");
    groupEl.className = "history-group";
    const barEl = document.createElement("button");
    barEl.className = "history-group-bar";
    barEl.type = "button";
    barEl.innerHTML = `
      <span class="history-group-date">${historyGroupLabel(groupKey)}</span>
      <span class="history-group-meta">${items.length} 个视频</span>
      <span class="history-group-chevron">▾</span>`;

    const rowEl = document.createElement("div");
    rowEl.className = "history-group-row";
    groupEl.appendChild(barEl);
    groupEl.appendChild(rowEl);

    barEl.addEventListener("click", () => {
      groupEl.classList.toggle("collapsed");
    });

    items.forEach((c) => {
      const card = document.createElement("div");
      card.className = "history-card has-done readonly";

      const mins = Math.floor((Number(c.duration || 0)) / 60);
      const secs = Math.round((Number(c.duration || 0)) % 60);
      const title = historyDisplayTitle(c.original_name || c.output_name);
      const tags = parseHistoryTagsFromName(c.original_name || c.output_name);
      const finishDateStr = new Date(Number(c.finished_time || 0) * 1000).toLocaleDateString("zh-CN",
        { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
      const captureLabel = normalizeCaptureDate(c.capture_date)
        ? `拍摄 ${c.capture_date}`
        : `拍摄日期未知 · 完成 ${finishDateStr}`;
      const gymTagHtml = tags.gymLabel
        ? `<span class="hc-tag gym" style="${tagStyle(gymTagColor(tags.gymKey || tags.gymLabel))}">${tags.gymLabel}</span>`
        : "";
      const gradeTagHtml = tags.grade
        ? `<span class="hc-tag grade" style="${tagStyle(gradeTagColor(tags.grade))}">${tags.grade}</span>`
        : "";
      const paramLine = `剪辑参数：跟随缩放 ${formatClipZoomText(c.zoom)} · 平滑 ${formatClipSmoothText(c.smooth)}`;

      card.innerHTML = `
        <div class="hc-thumb-wrap">
          <img src="${c.thumb_b64 ? "data:image/jpeg;base64," + c.thumb_b64 : ""}" alt="${c.output_name || "completed"}" />
          <span class="hc-done-badge" title="已完成剪辑">✓</span>
        </div>
        <div class="hc-info">
          <div class="hc-name" title="${c.original_name || c.output_name || ""}">${title}</div>
          <div class="hc-meta">${mins}分${secs}秒 · ${c.width}×${c.height}</div>
          <div class="hc-meta">${captureLabel}</div>
          <div class="hc-params">${paramLine}</div>
          <div class="hc-tags">
            ${gymTagHtml}
            ${gradeTagHtml}
          </div>
        </div>`;

      card.addEventListener("click", () => {
        openCompletedCompareModal(c);
      });

      rowEl.appendChild(card);
    });

    completedList.appendChild(groupEl);
  });
}

async function selectHistoryUpload(meta, cardEl) {
  // 高亮选中卡片
  document.querySelectorAll(".history-card").forEach(c => c.classList.remove("active-history"));
  cardEl.classList.add("active-history");

  showToast("正在载入视频...");
  try {
    const res = await fetch("/api/select_upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ task_id: meta.task_id }),
    });
    const data = await res.json();
    if (!res.ok) { showToast(data.error || "载入失败", true); return; }

    // 复用上传完成后的同一套逻辑
    state.taskId = data.task_id;
    state.videoMeta = data;

    viName.textContent = data.original_name || meta.original_name;
    if (uploadNameInput) {
      uploadNameInput.value = stripExt(data.original_name || meta.original_name || "");
    }
    applyCaptureDateToUploadNaming(data.capture_date || meta.capture_date);
    setUploadNameLocked(true);
    const mins = Math.floor(data.duration / 60);
    const secs = Math.round(data.duration % 60);
    viMeta.textContent =
      `${data.width}×${data.height} · ${mins}分${secs}秒 · ${data.fps.toFixed(1)} fps`;
    videoInfoEl.style.display = "flex";

    // 重置下游状态
    previewSection.style.display = "none";
    processCard.style.display = "none";
    progressSect.style.display = "none";
    downloadSect.style.display = "none";
    state.keyframes = [];
    state.selectedKeyframe = null;
    state.result.outputPath = null;
    state.result.runLogPath = null;
    if (progressError) {
      progressError.classList.remove("show");
      progressError.textContent = "";
    }
    correctBtn.disabled = true;
    clearCorrectBtn.disabled = true;
    if (croppedGrid) croppedGrid.innerHTML = "";

    updateEstTime();
    analyzeBtn.disabled = false;
    analyzeIcon.className = "";
    analyzeIcon.textContent = "🔍";
    analyzeText.textContent = "分析关键帧 · 生成预览";

    // 显示参考框选卡
    referenceCard.style.display = "block";
    refTimeSlider.max = data.duration;
    refTimeSlider.value = 0;
    state.ref.timeSec = 0;
    refTimeVal.textContent = "00:00";
    refCanvas.style.display = "none";
    refPlaceholder.style.display = "block";
    resetRefDraw();
    refConfirmedBadge.style.display = "none";
    state.ref.confirmed = false;
    refHint.textContent = "";
    // 自动加载首帧
    loadRefFrame(0);

    showToast(`✅ 已选中「${data.original_name || "视频"}」，点击分析预览`);
  } catch (e) {
    showToast("载入失败: " + e.message, true);
  }
}

if (historyRefresh) historyRefresh.addEventListener("click", loadHistory);
if (historyToggle && historySection) {
  historyToggle.addEventListener("click", () => {
    historySection.classList.toggle("collapsed");
  });
}
if (completedToggle && completedSection) {
  completedToggle.addEventListener("click", () => {
    completedSection.classList.toggle("collapsed");
  });
}
if (completedCompareCloseBtn) {
  completedCompareCloseBtn.addEventListener("click", closeCompletedCompareModal);
}
if (completedCompareModal) {
  completedCompareModal.addEventListener("click", (e) => {
    if (e.target === completedCompareModal) closeCompletedCompareModal();
  });
}
if (completedCompareInputVideo) {
  completedCompareInputVideo.addEventListener("loadedmetadata", applyCompareVideoLayout);
  completedCompareInputVideo.addEventListener("loadedmetadata", updateCompareControls);
  completedCompareInputVideo.addEventListener("timeupdate", updateCompareControls);
  completedCompareInputVideo.addEventListener("play", () => syncPlayFromSource(completedCompareInputVideo));
  completedCompareInputVideo.addEventListener("pause", () => syncPauseFromSource(completedCompareInputVideo));
  completedCompareInputVideo.addEventListener("seeking", () => {
    if (!compareSyncState.dragging && !compareSyncState.syncing) {
      seekCompareTo(completedCompareInputVideo.currentTime || 0);
    }
  });
}
if (completedCompareOutputVideo) {
  completedCompareOutputVideo.addEventListener("loadedmetadata", applyCompareVideoLayout);
  completedCompareOutputVideo.addEventListener("loadedmetadata", updateCompareControls);
  completedCompareOutputVideo.addEventListener("timeupdate", updateCompareControls);
  completedCompareOutputVideo.addEventListener("play", () => syncPlayFromSource(completedCompareOutputVideo));
  completedCompareOutputVideo.addEventListener("pause", () => syncPauseFromSource(completedCompareOutputVideo));
  completedCompareOutputVideo.addEventListener("ended", () => setComparePlaying(false));
  completedCompareOutputVideo.addEventListener("seeking", () => {
    if (!compareSyncState.dragging && !compareSyncState.syncing) {
      seekCompareTo(completedCompareOutputVideo.currentTime || 0);
    }
  });
}
if (comparePlayBtn) {
  comparePlayBtn.addEventListener("click", async () => {
    const anyPlaying = getCompareVideos().some(v => !v.paused && !v.ended);
    await setComparePlaying(!anyPlaying);
  });
}
if (compareMuteBtn) {
  compareMuteBtn.addEventListener("click", () => {
    const videos = getCompareVideos();
    if (!videos.length) return;
    const muted = videos.every(v => v.muted);
    setCompareMuted(!muted);
  });
}
if (compareProgress) {
  compareProgress.addEventListener("input", () => {
    compareSyncState.dragging = true;
    const master = getCompareMasterVideo();
    const duration = master && Number.isFinite(master.duration) ? master.duration : 0;
    const ratio = Number(compareProgress.value || 0) / 1000;
    const t = duration > 0 ? duration * ratio : 0;
    seekCompareTo(t);
  });
  compareProgress.addEventListener("change", async () => {
    compareSyncState.dragging = false;
    updateCompareControls();
  });
}
window.addEventListener("resize", applyCompareVideoLayout);

// 页面加载时自动拉取历史
loadHistory();
setUploadNameLocked(false);
if (uploadNameInput) uploadNameInput.value = "";
if (namingDateInput && !namingDateInput.value) namingDateInput.value = todayISO();
if (historyRenameDateInput && !historyRenameDateInput.value) historyRenameDateInput.value = todayISO();
refreshNamingSelects();
renderQuickNamePreview();
renderHistoryRenamePreview();
applyProcessConfigToStateAndUI(loadLastProcessConfig());
updateEstTime();

if (nameConfirmBtn) nameConfirmBtn.addEventListener("click", confirmUploadName);
if (nameEditBtn) nameEditBtn.addEventListener("click", unlockUploadName);
if (uploadNameInput) {
  uploadNameInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !state.uploadNameLocked) {
      e.preventDefault();
      confirmUploadName();
    }
  });
}
if (namingDateInput) namingDateInput.addEventListener("change", renderQuickNamePreview);
if (namingGymSelect) namingGymSelect.addEventListener("change", renderQuickNamePreview);
if (namingGradeSelect) namingGradeSelect.addEventListener("change", renderQuickNamePreview);
if (namingColorSelect) namingColorSelect.addEventListener("change", renderQuickNamePreview);
if (namingGymAddBtn) namingGymAddBtn.addEventListener("click", () => addNamingOption("gym"));
if (namingGradeAddBtn) namingGradeAddBtn.addEventListener("click", () => addNamingOption("grade"));
if (namingColorAddBtn) namingColorAddBtn.addEventListener("click", () => addNamingOption("color"));
if (namingApplyBtn) namingApplyBtn.addEventListener("click", applyQuickUploadName);
if (historyRenameDateInput) historyRenameDateInput.addEventListener("change", renderHistoryRenamePreview);
if (historyRenameGymSelect) historyRenameGymSelect.addEventListener("change", renderHistoryRenamePreview);
if (historyRenameGradeSelect) historyRenameGradeSelect.addEventListener("change", renderHistoryRenamePreview);
if (historyRenameColorSelect) historyRenameColorSelect.addEventListener("change", renderHistoryRenamePreview);
if (historyRenameGymAddBtn) historyRenameGymAddBtn.addEventListener("click", () => addNamingOption("gym", "history"));
if (historyRenameGradeAddBtn) historyRenameGradeAddBtn.addEventListener("click", () => addNamingOption("grade", "history"));
if (historyRenameColorAddBtn) historyRenameColorAddBtn.addEventListener("click", () => addNamingOption("color", "history"));
if (historyRenameGenerateBtn) historyRenameGenerateBtn.addEventListener("click", applyHistoryRenameGeneratedName);
if (historyRenameConfirmBtn) historyRenameConfirmBtn.addEventListener("click", submitHistoryRename);
if (historyRenameCancelBtn) historyRenameCancelBtn.addEventListener("click", closeHistoryRenameModal);
if (historyRenameCloseBtn) historyRenameCloseBtn.addEventListener("click", closeHistoryRenameModal);
if (historyRenameModal) {
  historyRenameModal.addEventListener("click", (e) => {
    if (e.target === historyRenameModal) closeHistoryRenameModal();
  });
}
if (historyRenameNameInput) {
  historyRenameNameInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      submitHistoryRename();
    }
  });
}

// ── 文件拖拽 / 选择 ───────────────────────────────────────────────
dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("dragover", e => { e.preventDefault(); dropZone.classList.add("drag-over"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", e => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) handleFile(fileInput.files[0]);
});

function handleFile(file) {
  if (!file.type.startsWith("video/") && !/\.(mp4|mov|avi|mkv|m4v)$/i.test(file.name)) {
    showToast("请上传视频文件", true);
    return;
  }
  uploadVideo(file);
}

// ── 上传视频 ──────────────────────────────────────────────────────
function uploadVideo(file) {
  const formData = new FormData();
  formData.append("video", file);
  const customName = uploadNameInput ? (uploadNameInput.value || "").trim() : "";
  if (customName) formData.append("custom_name", customName);

  uploadBar.style.display = "block";
  uploadFill.style.width = "0%";
  analyzeBtn.disabled = true;
  analyzeText.textContent = "上传中...";

  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/upload");

  xhr.upload.addEventListener("progress", e => {
    if (e.lengthComputable) {
      const pct = Math.round(e.loaded / e.total * 100);
      uploadFill.style.width = pct + "%";
    }
  });

  xhr.addEventListener("load", () => {
    uploadBar.style.display = "none";
    try {
      const data = JSON.parse(xhr.responseText);
      if (xhr.status !== 200) { showToast(data.error || "上传失败", true); return; }

      state.taskId = data.task_id;
      state.videoMeta = data;
      state.result.outputPath = null;
      state.result.runLogPath = null;
      if (progressError) {
        progressError.classList.remove("show");
        progressError.textContent = "";
      }

      // 显示视频信息
      viName.textContent = data.original_name || file.name;
      if (uploadNameInput) {
        const base = stripExt(data.original_name || file.name).slice(0, 80);
        uploadNameInput.value = base;
      }
      applyCaptureDateToUploadNaming(data.capture_date);
      const mins = Math.floor(data.duration / 60);
      const secs = Math.round(data.duration % 60);
      viMeta.textContent =
        `${data.width}×${data.height} · ${mins}分${secs}秒 · ${data.fps.toFixed(1)} fps · ${(file.size/1024/1024).toFixed(1)} MB`;
      videoInfoEl.style.display = "flex";

      // 预估处理时间
      updateEstTime();
      correctBtn.disabled = true;
      clearCorrectBtn.disabled = true;
      if (croppedGrid) croppedGrid.innerHTML = "";

      analyzeBtn.disabled = false;
      analyzeIcon.className = "";
      analyzeText.textContent = "分析关键帧 · 生成预览";
      showToast("✅ 视频上传完成，点击「分析预览」按钮");
      loadHistory();

      // 显示参考框选卡，设置时间轴范围
      referenceCard.style.display = "block";
      refTimeSlider.max = data.duration;
      refTimeSlider.value = 0;
      state.ref.timeSec = 0;
      refTimeVal.textContent = "00:00";
      refCanvas.style.display = "none";
      refPlaceholder.style.display = "block";
      resetRefDraw();
      refConfirmedBadge.style.display = "none";
      refHint.textContent = "";
      // 自动加载首帧
      loadRefFrame(0);
    } catch (e) {
      showToast("服务器响应异常", true);
    }
  });

  xhr.addEventListener("error", () => showToast("上传失败，请检查网络", true));
  xhr.send(formData);
}

// ── 参数变化 ──────────────────────────────────────────────────────
zoomSlider.addEventListener("input", () => {
  state.zoom = parseInt(zoomSlider.value);
  zoomVal.textContent = state.zoom + "%";
  schedulePreviewRefresh();
});

zoomModeSelect.addEventListener("change", () => {
  state.zoomMode = zoomModeSelect.value;
  schedulePreviewRefresh();
  updateEstTime();
});

smoothSlider.addEventListener("input", () => {
  state.smooth = parseInt(smoothSlider.value);
  smoothVal.textContent = state.smooth;
  schedulePreviewRefresh();
  updateEstTime();
});

modelSelect.addEventListener("change", () => {
  state.modelSize = modelSelect.value;
  updateEstTime();
});

followModeSelect.addEventListener("change", () => {
  state.followMode = followModeSelect.value;
  updateEstTime();
});

lostModeSelect.addEventListener("change", () => {
  state.lostMode = lostModeSelect.value;
  updateEstTime();
});

processModeSelect.addEventListener("change", () => {
  state.processMode = processModeSelect.value;
  updateEstTime();
});

intervalSlider.addEventListener("input", () => {
  state.interval = parseInt(intervalSlider.value);
  intervalVal.textContent = state.interval + " 秒";
});

maxcountSlider.addEventListener("input", () => {
  state.maxCount = parseInt(maxcountSlider.value);
  maxcountVal.textContent = state.maxCount + " 张";
});

// ── 参考框选 Canvas ───────────────────────────────────────────────
let refFrameDebounce = null;

// 时间轴拖动 → 加载参考帧
refTimeSlider.addEventListener("input", () => {
  if (!state.videoMeta) return;
  const timeSec = parseFloat(refTimeSlider.value);
  state.ref.timeSec = timeSec;
  refTimeVal.textContent = formatTime(timeSec);

  // 清除当前框选
  resetRefDraw();

  clearTimeout(refFrameDebounce);
  refFrameDebounce = setTimeout(() => loadRefFrame(timeSec), 200);
});

async function loadRefFrame(timeSec) {
  if (!state.taskId) return;
  refHint.textContent = "加载中...";
  try {
    const res = await fetch("/api/get_frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ task_id: state.taskId, time_sec: timeSec }),
    });
    const data = await res.json();
    if (!res.ok) { refHint.textContent = "帧加载失败"; return; }

    state.ref.displayW = data.display_w;
    state.ref.displayH = data.display_h;

    // 设置 canvas 实际像素尺寸
    refCanvas.width  = data.display_w;
    refCanvas.height = data.display_h;

    // 加载图片
    const img = new Image();
    img.onload = () => {
      state.ref.img = img;
      redrawRefCanvas();
      refCanvas.style.display = "block";
      refPlaceholder.style.display = "none";
      refHint.textContent = "在画面上拖拽框选攀岩者";
    };
    img.src = "data:image/jpeg;base64," + data.img_b64;
  } catch (e) {
    refHint.textContent = "帧加载出错: " + e.message;
  }
}

function redrawRefCanvas() {
  const { img, drawing, startX, startY, endX, endY } = state.ref;
  if (!img) return;
  refCtx.clearRect(0, 0, refCanvas.width, refCanvas.height);
  refCtx.drawImage(img, 0, 0);

  if (drawing || (endX !== startX && endY !== startY)) {
    const x = Math.min(startX, endX);
    const y = Math.min(startY, endY);
    const w = Math.abs(endX - startX);
    const h = Math.abs(endY - startY);
    if (w > 4 && h > 4) {
      // 半透明遮罩（框外变暗）
      refCtx.save();
      refCtx.fillStyle = "rgba(0,0,0,0.45)";
      refCtx.fillRect(0, 0, refCanvas.width, refCanvas.height);
      refCtx.clearRect(x, y, w, h);         // 框内挖洞
      refCtx.drawImage(img, x, y, w, h, x, y, w, h);  // 补回原图
      refCtx.restore();
      // 绿色边框
      refCtx.strokeStyle = "#00dc50";
      refCtx.lineWidth = 2.5;
      refCtx.setLineDash([]);
      refCtx.strokeRect(x, y, w, h);
      // 角标
      refCtx.fillStyle = "#00dc50";
      refCtx.font = "bold 13px -apple-system, sans-serif";
      refCtx.fillText("追踪目标", x + 6, y + 18);
    }
  }
}

// 获取鼠标在 canvas 上的像素坐标（考虑 CSS 缩放）
function getCanvasPos(e) {
  const rect = refCanvas.getBoundingClientRect();
  const scaleX = refCanvas.width  / rect.width;
  const scaleY = refCanvas.height / rect.height;
  return {
    x: (e.clientX - rect.left) * scaleX,
    y: (e.clientY - rect.top)  * scaleY,
  };
}

refCanvas.addEventListener("mousedown", e => {
  const pos = getCanvasPos(e);
  state.ref.drawing = true;
  state.ref.startX = pos.x;
  state.ref.startY = pos.y;
  state.ref.endX   = pos.x;
  state.ref.endY   = pos.y;
  state.ref.confirmed = false;
  refConfirmBtn.disabled = true;
  refConfirmBtn.style.opacity = "0.4";
  refConfirmedBadge.style.display = "none";
});

refCanvas.addEventListener("mousemove", e => {
  if (!state.ref.drawing) return;
  const pos = getCanvasPos(e);
  state.ref.endX = pos.x;
  state.ref.endY = pos.y;
  redrawRefCanvas();
});

refCanvas.addEventListener("mouseup", e => {
  if (!state.ref.drawing) return;
  state.ref.drawing = false;
  const pos = getCanvasPos(e);
  state.ref.endX = pos.x;
  state.ref.endY = pos.y;
  redrawRefCanvas();

  const w = Math.abs(state.ref.endX - state.ref.startX);
  const h = Math.abs(state.ref.endY - state.ref.startY);
  if (w > 10 && h > 10) {
    refConfirmBtn.disabled = false;
    refConfirmBtn.style.opacity = "1";
    refHint.textContent = `框选区域：${Math.round(w)} × ${Math.round(h)} px — 点击确认`;
  } else {
    refHint.textContent = "框选区域太小，请重新拖拽";
  }
});

refCanvas.addEventListener("mouseleave", e => {
  if (state.ref.drawing) {
    state.ref.drawing = false;
    redrawRefCanvas();
  }
});

refResetBtn.addEventListener("click", () => {
  resetRefDraw();
  refHint.textContent = "已重置，重新拖拽框选";
  refConfirmedBadge.style.display = "none";
  state.ref.confirmed = false;
  if (state.taskId) {
    // 清除后端的 reference_roi
    fetch("/api/set_reference", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task_id: state.taskId,
        clear: true,
      }),
    });
  }
});

refConfirmBtn.addEventListener("click", async () => {
  if (!state.taskId) return;
  const { startX, startY, endX, endY, displayW, displayH, timeSec } = state.ref;
  try {
    const res = await fetch("/api/set_reference", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task_id: state.taskId,
        x1: startX, y1: startY, x2: endX, y2: endY,
        display_w: displayW, display_h: displayH,
        time_sec: timeSec,
      }),
    });
    const data = await res.json();
    if (!res.ok) { showToast(data.error || "设定失败", true); return; }
    state.ref.confirmed = true;
    refConfirmedBadge.style.display = "inline-block";
    refHint.textContent = `✅ 追踪目标已设定（视频坐标 ${data.cx},${data.cy} 尺寸 ${data.bw}×${data.bh}）`;
    showToast("✅ 追踪目标设定成功");
  } catch (e) {
    showToast("设定失败: " + e.message, true);
  }
});

function resetRefDraw() {
  state.ref.startX = state.ref.endX = 0;
  state.ref.startY = state.ref.endY = 0;
  state.ref.drawing = false;
  if (state.ref.img) redrawRefCanvas();
  refConfirmBtn.disabled = true;
  refConfirmBtn.style.opacity = "0.4";
}

aspectBtns.forEach(btn => {
  btn.addEventListener("click", () => {
    aspectBtns.forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.aspect = btn.dataset.aspect;
    updatePreviewCardAspect();
    schedulePreviewRefresh();
    updateEstTime();
  });
});

function updatePreviewCardAspect() {
  const [w, h] = state.aspect.split(":").map(Number);
  document.querySelectorAll(".preview-card").forEach(card => {
    card.style.setProperty("--ar", `${w}/${h}`);
    const img = card.querySelector(".pv-thumb");
    if (img) img.style.aspectRatio = `${w}/${h}`;
  });
  document.querySelectorAll(".crop-card").forEach(card => {
    card.style.setProperty("--ar", `${w}/${h}`);
    const img = card.querySelector("img");
    if (img) img.style.aspectRatio = `${w}/${h}`;
  });
}

// ── 分析关键帧 ────────────────────────────────────────────────────
async function runAnalyze(selectFrameIdx = null) {
  if (!state.taskId || state.analyzing) return;
  state.analyzing = true;

  analyzeBtn.disabled = true;
  analyzeIcon.className = "spinner";
  analyzeIcon.textContent = "";
  analyzeText.textContent = "正在检测人物位置...";

  // 显示骨架屏
  previewSection.style.display = "block";
  renderSkeletons(8);
  if (croppedGrid) croppedGrid.innerHTML = "";

  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task_id: state.taskId,
        model_size: state.modelSize,
        interval: state.interval,
        max_count: state.maxCount,
        aspect: state.aspect,
        zoom: state.zoom / 100,
        zoom_mode: state.zoomMode,
      }),
    });
    const data = await res.json();
    if (!res.ok) { showToast(data.error || "分析失败", true); return; }

    state.keyframes = data.keyframes;
    updateEstTime();
    renderPreviewStrip(data.keyframes);
    renderCroppedGrid(data.keyframes);

    if (data.keyframes.length > 0) {
      let toSelect = data.keyframes[0];
      if (selectFrameIdx !== null) {
        let bestDist = Infinity;
        data.keyframes.forEach(kf => {
          const dist = Math.abs(kf.frame_idx - selectFrameIdx);
          if (dist < bestDist) {
            bestDist = dist;
            toSelect = kf;
          }
        });
      }
      const cardEl = [...document.querySelectorAll(".preview-card")]
        .find(c => Number(c.dataset.frameIdx) === Number(toSelect.frame_idx));
      selectKeyframe(toSelect, cardEl);
    } else {
      state.selectedKeyframe = null;
      correctBtn.disabled = true;
      clearCorrectBtn.disabled = true;
    }

    processCard.style.display = "block";
    correctBtn.disabled = !state.selectedKeyframe;
    clearCorrectBtn.disabled = !(state.selectedKeyframe && state.selectedKeyframe.manual_anchor);
    showToast(`✅ 已分析 ${data.keyframes.length} 个关键帧`);

  } catch (e) {
    showToast("分析请求失败: " + e.message, true);
  } finally {
    state.analyzing = false;
    analyzeBtn.disabled = false;
    analyzeIcon.className = "";
    analyzeIcon.textContent = "🔄";
    analyzeText.textContent = "重新分析";
  }
}

analyzeBtn.addEventListener("click", () => runAnalyze(null));

// ── 渲染预览条 ────────────────────────────────────────────────────
function renderSkeletons(count) {
  previewStrip.innerHTML = "";
  for (let i = 0; i < count; i++) {
    const el = document.createElement("div");
    el.className = "preview-skeleton";
    el.innerHTML = `<div class="skeleton-thumb"></div><div class="skeleton-text"></div>`;
    previewStrip.appendChild(el);
  }
}

function renderPreviewStrip(keyframes) {
  previewStrip.innerHTML = "";
  const [w, h] = state.aspect.split(":").map(Number);

  keyframes.forEach((kf, idx) => {
    const card = document.createElement("div");
    card.className = "preview-card";
    card.dataset.idx = idx;
    card.dataset.frameIdx = kf.frame_idx;
    card.style.setProperty("--ar", `${w}/${h}`);

    const detected = kf.cx !== null;
    const timeStr = formatTime(kf.time_sec);
    const manual = !!kf.manual_anchor;

    card.innerHTML = `
      <img class="pv-thumb" src="data:image/jpeg;base64,${kf.thumb_b64}"
           style="aspect-ratio:${w}/${h}" alt="${timeStr}" />
      <div class="pv-time">
        <span class="pv-badge ${detected ? "" : "no-detect"}"></span>${timeStr}
        ${manual ? `<span class="pv-manual">纠偏</span>` : ""}
      </div>`;

    card.addEventListener("click", () => selectKeyframe(kf, card));
    previewStrip.appendChild(card);
  });
}

function renderCroppedGrid(keyframes) {
  if (!croppedGrid) return;
  croppedGrid.innerHTML = "";
  const [w, h] = state.aspect.split(":").map(Number);
  keyframes.forEach(kf => {
    const card = document.createElement("div");
    card.className = "crop-card";
    card.dataset.frameIdx = kf.frame_idx;
    card.style.setProperty("--ar", `${w}/${h}`);

    const tag = kf.manual_anchor ? "纠偏" : (kf.cx !== null ? "检测" : "无检测");
    const imgSrc = kf.crop_b64 ? `data:image/jpeg;base64,${kf.crop_b64}` : "";
    card.innerHTML = `
      <img src="${imgSrc}" alt="${formatTime(kf.time_sec)}" style="aspect-ratio:${w}/${h}" />
      <div class="cc-meta">
        <span>${formatTime(kf.time_sec)}</span>
        <span class="cc-tag">${tag}</span>
      </div>`;

    card.addEventListener("click", () => {
      const target = state.keyframes.find(x => Number(x.frame_idx) === Number(kf.frame_idx));
      if (!target) return;
      const pv = [...document.querySelectorAll(".preview-card")]
        .find(c => Number(c.dataset.frameIdx) === Number(kf.frame_idx));
      selectKeyframe(target, pv);
    });
    croppedGrid.appendChild(card);
  });
}

function selectKeyframe(kf, cardEl) {
  state.selectedKeyframe = kf;
  correctBtn.disabled = false;
  clearCorrectBtn.disabled = !kf.manual_anchor;

  // 更新选中状态
  document.querySelectorAll(".preview-card").forEach(c => c.classList.remove("selected"));
  if (cardEl) cardEl.classList.add("selected");

  // 请求裁剪预览
  fetchCroppedPreview(kf);
}

// ── 裁剪预览（调参时节流刷新）────────────────────────────────────
function schedulePreviewRefresh() {
  if (!state.selectedKeyframe) return;
  clearTimeout(state.previewDebounce);
  state.previewDebounce = setTimeout(() => {
    fetchCroppedPreview(state.selectedKeyframe);
  }, 300);
}

async function fetchCroppedPreview(kf) {
  if (!kf || !state.taskId) return;

  try {
    const res = await fetch("/api/preview_frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task_id: state.taskId,
        frame_idx: kf.frame_idx,
        aspect: state.aspect,
        zoom: state.zoom / 100,
        zoom_mode: state.zoomMode,
      }),
    });
    const data = await res.json();
    if (!res.ok) return;

    const [rw, rh] = state.aspect.split(":").map(Number);
    const maxH = 400;
    const maxW = Math.round(maxH * rw / rh);

    largePreview.src = "data:image/jpeg;base64," + data.img_b64;
    largePreview.style.display = "block";
    largePreview.style.maxHeight = maxH + "px";
    largePreview.style.maxWidth = maxW + "px";

    // 信息面板
    const detected = kf.cx !== null;
    const manual = !!kf.manual_anchor;
    largePrevInfo.innerHTML = `
      <div style="margin-bottom:14px">
        <div style="font-size:15px;font-weight:600;color:#e8e8f0;margin-bottom:6px">
          ${formatTime(kf.time_sec)}
        </div>
        <div style="color:${detected ? "#4ade80" : "#f87171"}">
          ${detected ? "✅ 检测到攀岩者" : "⚠️ 未检测到人物（使用中心位置）"}
        </div>
      </div>
      <div style="line-height:2">
        <div>📐 输出比例：<strong>${state.aspect}</strong></div>
        <div>🔍 跟随缩放：<strong>${state.zoom}%</strong></div>
        <div>🔎 缩放策略：<strong>${zoomModeLabel(state.zoomMode)}</strong></div>
        <div>🎞 平滑程度：<strong>${state.smooth}</strong></div>
        <div>🎯 跟随模式：<strong>${followModeLabel(state.followMode)}</strong></div>
        <div>🧭 丢失策略：<strong>${lostModeLabel(state.lostMode)}</strong></div>
        ${manual ? `<div>🛠 已人工纠偏：<strong>${scopeLabel(kf.anchor_scope)}</strong></div>` : ""}
        ${detected ? `<div>📍 人物中心：<strong>${Math.round(kf.cx)}, ${Math.round(kf.cy)}</strong></div>` : ""}
      </div>
      <div style="margin-top:14px;font-size:11px;color:#444">
        拖动上方参数滑块，预览实时更新
      </div>`;

    clearCorrectBtn.disabled = !manual;

  } catch (e) {
    console.error("preview error", e);
  }
}

// ── 关键帧纠偏 ────────────────────────────────────────────────────
correctBtn.addEventListener("click", () => openCorrectionModal());
clearCorrectBtn.addEventListener("click", () => clearAnchorForSelectedFrame());
corrCloseBtn.addEventListener("click", closeCorrectionModal);
corrModal.addEventListener("click", (e) => {
  if (e.target === corrModal) closeCorrectionModal();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && state.correction.open) closeCorrectionModal();
  if (e.key === "Escape" && historyRenameModal && historyRenameModal.classList.contains("show")) {
    closeHistoryRenameModal();
  }
});

async function openCorrectionModal() {
  if (!state.taskId || !state.selectedKeyframe) return;
  const kf = state.selectedKeyframe;
  state.correction.open = true;
  state.correction.frameIdx = kf.frame_idx;
  state.correction.timeSec = kf.time_sec;
  state.correction.candidates = [];
  state.correction.selectedCandidateId = null;
  state.correction.customRect = null;
  state.correction.image = null;
  corrMeta.textContent = `帧 ${formatTime(kf.time_sec)} · 载入候选中...`;
  corrHint.textContent = "正在加载候选框...";
  corrModal.classList.add("show");

  try {
    const res = await fetch("/api/correction_candidates", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task_id: state.taskId,
        frame_idx: kf.frame_idx,
        model_size: state.modelSize,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.error || "加载候选失败", true);
      closeCorrectionModal();
      return;
    }

    state.correction.displayW = data.display_w;
    state.correction.displayH = data.display_h;
    state.correction.videoW = data.video_w;
    state.correction.videoH = data.video_h;
    state.correction.candidates = data.candidates || [];
    if (data.manual_anchor) {
      // 若已有纠偏，默认选中与其最接近候选
      const anchor = data.manual_anchor;
      let bestId = null;
      let bestDist = Infinity;
      state.correction.candidates.forEach(c => {
        const d = (c.cx - anchor.cx) ** 2 + (c.cy - anchor.cy) ** 2;
        if (d < bestDist) {
          bestDist = d;
          bestId = c.id;
        }
      });
      state.correction.selectedCandidateId = bestId;
    }

    corrCanvas.width = data.display_w;
    corrCanvas.height = data.display_h;
    const img = new Image();
    img.onload = () => {
      state.correction.image = img;
      drawCorrectionCanvas();
      corrMeta.textContent = `帧 ${formatTime(kf.time_sec)} · 候选 ${state.correction.candidates.length} 个`;
      corrHint.textContent = "点击候选框选择人物，或拖拽自定义纠偏框。";
    };
    img.src = "data:image/jpeg;base64," + data.img_b64;
  } catch (e) {
    showToast("加载候选失败: " + e.message, true);
    closeCorrectionModal();
  }
}

function closeCorrectionModal() {
  state.correction.open = false;
  state.correction.drawing = false;
  corrModal.classList.remove("show");
}

function getCorrPos(e) {
  const rect = corrCanvas.getBoundingClientRect();
  const scaleX = corrCanvas.width / rect.width;
  const scaleY = corrCanvas.height / rect.height;
  return {
    x: (e.clientX - rect.left) * scaleX,
    y: (e.clientY - rect.top) * scaleY,
  };
}

function findCandidateAt(x, y) {
  const cands = state.correction.candidates || [];
  for (let i = cands.length - 1; i >= 0; i--) {
    const c = cands[i];
    if (x >= c.dx1 && x <= c.dx2 && y >= c.dy1 && y <= c.dy2) return c;
  }
  return null;
}

function drawCorrectionCanvas() {
  const cst = state.correction;
  if (!cst.image) return;
  corrCtx.clearRect(0, 0, corrCanvas.width, corrCanvas.height);
  corrCtx.drawImage(cst.image, 0, 0);

  cst.candidates.forEach(c => {
    const selected = c.id === cst.selectedCandidateId;
    corrCtx.strokeStyle = selected ? "#fbbf24" : "rgba(80,210,120,0.95)";
    corrCtx.lineWidth = selected ? 2.8 : 2;
    corrCtx.strokeRect(c.dx1, c.dy1, c.dx2 - c.dx1, c.dy2 - c.dy1);
    corrCtx.fillStyle = selected ? "#fbbf24" : "rgba(80,210,120,0.95)";
    corrCtx.fillRect(c.dx1, Math.max(0, c.dy1 - 16), 58, 14);
    corrCtx.fillStyle = "#101014";
    corrCtx.font = "bold 10px -apple-system, sans-serif";
    corrCtx.fillText(`#${c.id} ${Math.round(c.conf * 100)}%`, c.dx1 + 3, Math.max(10, c.dy1 - 5));
  });

  if (cst.customRect) {
    const r = cst.customRect;
    corrCtx.strokeStyle = "#60a5fa";
    corrCtx.lineWidth = 2.5;
    corrCtx.setLineDash([6, 4]);
    corrCtx.strokeRect(r.x, r.y, r.w, r.h);
    corrCtx.setLineDash([]);
    corrCtx.fillStyle = "rgba(96,165,250,0.2)";
    corrCtx.fillRect(r.x, r.y, r.w, r.h);
  }

  if (cst.drawing) {
    const x = Math.min(cst.startX, cst.endX);
    const y = Math.min(cst.startY, cst.endY);
    const w = Math.abs(cst.endX - cst.startX);
    const h = Math.abs(cst.endY - cst.startY);
    if (w > 2 && h > 2) {
      corrCtx.strokeStyle = "#93c5fd";
      corrCtx.lineWidth = 2;
      corrCtx.setLineDash([6, 4]);
      corrCtx.strokeRect(x, y, w, h);
      corrCtx.setLineDash([]);
    }
  }
}

corrCanvas.addEventListener("mousedown", (e) => {
  if (!state.correction.open || !state.correction.image) return;
  const p = getCorrPos(e);
  state.correction.drawing = true;
  state.correction.startX = p.x;
  state.correction.startY = p.y;
  state.correction.endX = p.x;
  state.correction.endY = p.y;
});

corrCanvas.addEventListener("mousemove", (e) => {
  if (!state.correction.drawing) return;
  const p = getCorrPos(e);
  state.correction.endX = p.x;
  state.correction.endY = p.y;
  drawCorrectionCanvas();
});

corrCanvas.addEventListener("mouseup", (e) => {
  if (!state.correction.drawing) return;
  const p = getCorrPos(e);
  state.correction.drawing = false;
  state.correction.endX = p.x;
  state.correction.endY = p.y;

  const w = Math.abs(state.correction.endX - state.correction.startX);
  const h = Math.abs(state.correction.endY - state.correction.startY);
  if (w <= 6 && h <= 6) {
    const hit = findCandidateAt(p.x, p.y);
    if (hit) {
      state.correction.selectedCandidateId = hit.id;
      state.correction.customRect = null;
      corrHint.textContent = `已选候选 #${hit.id}（置信度 ${Math.round(hit.conf * 100)}%）`;
    } else {
      corrHint.textContent = "未点中候选，可拖拽绘制自定义纠偏框。";
    }
  } else {
    const x = Math.min(state.correction.startX, state.correction.endX);
    const y = Math.min(state.correction.startY, state.correction.endY);
    state.correction.customRect = { x, y, w, h };
    state.correction.selectedCandidateId = null;
    corrHint.textContent = `已创建自定义纠偏框 ${Math.round(w)}×${Math.round(h)} px`;
  }
  drawCorrectionCanvas();
});

async function saveCorrectionAnchor() {
  const cst = state.correction;
  if (!state.taskId || cst.frameIdx === null) return;
  const scopeEl = document.querySelector("input[name='corr-scope']:checked");
  const scope = scopeEl ? scopeEl.value : "to_next";
  const payload = {
    task_id: state.taskId,
    frame_idx: cst.frameIdx,
    scope,
  };

  if (cst.customRect) {
    payload.x1 = cst.customRect.x;
    payload.y1 = cst.customRect.y;
    payload.x2 = cst.customRect.x + cst.customRect.w;
    payload.y2 = cst.customRect.y + cst.customRect.h;
    payload.display_w = cst.displayW;
    payload.display_h = cst.displayH;
  } else {
    const selected = (cst.candidates || []).find(c => c.id === cst.selectedCandidateId);
    if (!selected) {
      showToast("请先选择候选框或拖拽自定义框", true);
      return;
    }
    payload.cx = selected.cx;
    payload.cy = selected.cy;
    payload.bw = selected.bw;
    payload.bh = selected.bh;
  }

  corrSaveBtn.disabled = true;
  try {
    const res = await fetch("/api/set_anchor", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.error || "保存纠偏失败", true);
      return;
    }
    closeCorrectionModal();
    showToast("✅ 纠偏已保存，正在刷新预览...");
    await runAnalyze(cst.frameIdx);
  } catch (e) {
    showToast("保存纠偏失败: " + e.message, true);
  } finally {
    corrSaveBtn.disabled = false;
  }
}

async function clearAnchorForSelectedFrame() {
  if (!state.taskId || !state.selectedKeyframe) return;
  const fi = state.selectedKeyframe.frame_idx;
  try {
    const res = await fetch("/api/set_anchor", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task_id: state.taskId,
        frame_idx: fi,
        clear: true,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.error || "清除纠偏失败", true);
      return;
    }
    closeCorrectionModal();
    showToast("已清除纠偏，刷新预览中...");
    await runAnalyze(fi);
  } catch (e) {
    showToast("清除纠偏失败: " + e.message, true);
  }
}

corrSaveBtn.addEventListener("click", saveCorrectionAnchor);
corrRemoveBtn.addEventListener("click", clearAnchorForSelectedFrame);

// ── 开始处理 ──────────────────────────────────────────────────────
processBtn.addEventListener("click", async () => {
  if (!state.taskId) return;
  processBtn.disabled = true;
  processBtn.innerHTML = `<span class="spinner"></span> 提交处理任务...`;
  state.timing.processStartedAt = Date.now();
  state.timing.emaSecPerPct = null;
  state.timing.estimateSec = estimateProcessingSeconds() || 0;
  state.result.outputPath = null;
  state.result.runLogPath = null;
  if (resultPathEl) resultPathEl.textContent = "输出路径：--";
  if (progressError) {
    progressError.classList.remove("show");
    progressError.textContent = "";
  }

  try {
    const res = await fetch("/api/process", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task_id: state.taskId,
        aspect: state.aspect,
        zoom: state.zoom / 100,
        zoom_mode: state.zoomMode,
        smooth: state.smooth,
        model_size: state.modelSize,
        follow_mode: state.followMode,
        lost_mode: state.lostMode,
        process_mode: state.processMode,
      }),
    });
    const data = await res.json();
    if (!res.ok) { showToast(data.error || "提交失败", true); processBtn.disabled = false; return; }
    saveLastProcessConfig();

    // 显示进度面板
    processCard.style.display = "none";
    progressSect.style.display = "block";
    progressEta.textContent = state.timing.estimateSec > 0
      ? `剩余 ${formatDuration(state.timing.estimateSec)}`
      : "剩余 计算中";
    listenProgress(state.taskId);

  } catch (e) {
    showToast("请求失败: " + e.message, true);
    processBtn.disabled = false;
  }
});

// ── SSE 进度监听 ──────────────────────────────────────────────────
function listenProgress(taskId) {
  const evtSource = new EventSource(`/api/progress/${taskId}`);

  evtSource.onmessage = (e) => {
    const data = JSON.parse(e.data);
    const pct = data.progress || 0;
    if (data.output_path) state.result.outputPath = data.output_path;
    if (data.run_log_path) state.result.runLogPath = data.run_log_path;

    progressFill.style.width = pct + "%";
    progressPct.textContent = pct + "%";
    progressMsg.textContent = data.status_msg || statusLabel(data.status);
    updateRemainingTime(pct, data.status);

    if (data.status === "done") {
      evtSource.close();
      saveLastProcessConfig();
      progressFill.style.width = "100%";
      progressPct.textContent = "100%";
      progressMsg.textContent = "🎉 处理完成！";
      progressEta.textContent = "剩余 00:00";

      downloadSect.style.display = "block";
      downloadBtn.href = `/api/download/${taskId}`;
      if (resultPathEl) {
        const runPart = state.result.runLogPath ? `；参数文件：${state.result.runLogPath}` : "";
        resultPathEl.textContent = `输出路径：${state.result.outputPath || "--"}${runPart}`;
      }
      showToast("✅ 视频已生成，点击下载！", false, 5000);
    } else if (data.status === "error") {
      evtSource.close();
      progressMsg.textContent = "❌ 处理出错";
      progressEta.textContent = "剩余 --";
      const msg = data.status_msg || "处理失败，请重试";
      if (progressError) {
        const runPath = data.run_log_path ? `\n日志文件: ${data.run_log_path}` : "";
        progressError.textContent = `${msg}${runPath}`;
        progressError.classList.add("show");
      }
      showToast(msg, true, 7000);
    }
  };

  evtSource.onerror = () => { evtSource.close(); };
}

function statusLabel(s) {
  return { processing: "处理中...", analyzing: "分析中...", done: "完成" }[s] || s;
}

async function openOutputTarget(type) {
  if (!state.result.outputPath) {
    showToast("还没有可打开的输出文件", true);
    return;
  }
  try {
    const res = await fetch("/api/open_output", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        path: state.result.outputPath,
        type,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.error || "打开失败", true);
      return;
    }
    showToast(type === "folder" ? "已打开输出目录" : "已打开输出视频");
  } catch (e) {
    showToast("打开失败: " + e.message, true);
  }
}

async function copyOutputPath() {
  if (!state.result.outputPath) {
    showToast("没有可复制的路径", true);
    return;
  }
  const text = state.result.runLogPath
    ? `${state.result.outputPath}\n${state.result.runLogPath}`
    : state.result.outputPath;
  try {
    await navigator.clipboard.writeText(text);
    showToast("已复制输出路径");
  } catch (e) {
    showToast("复制失败", true);
  }
}

if (openVideoBtn) openVideoBtn.addEventListener("click", () => openOutputTarget("file"));
if (openFolderBtn) openFolderBtn.addEventListener("click", () => openOutputTarget("folder"));
if (copyPathBtn) copyPathBtn.addEventListener("click", copyOutputPath);

// ── 预估时间 ──────────────────────────────────────────────────────
function estimateProcessingSeconds() {
  if (!state.videoMeta) return 0;
  const durSec = Number(state.videoMeta.duration || 0);
  if (durSec <= 0) return 0;

  const perMinByModel = { nano: 0.8, small: 1.25, medium: 2.0 };
  const deviceFactor = { mps: 1.0, cuda: 0.85, cpu: 2.4 };
  const followFactor = { stable: 1.08, balanced: 1.0, tight: 0.95 };
  const smoothFactor = 0.85 + (Number(state.smooth || 40) / 100) * 0.4;
  let modeFactor = state.processMode === "fast" ? 0.25 : 1.0;
  if (state.processMode === "fast") {
    const trackedKeyframes = (state.keyframes || []).filter(k => k && k.cx !== null).length;
    if (trackedKeyframes >= 8) modeFactor *= 0.82;
    else if (trackedKeyframes <= 2) modeFactor *= 1.18;
  }

  const px = (state.videoMeta.width || 1920) * (state.videoMeta.height || 1080);
  const resFactor = Math.min(3.0, Math.max(0.55, px / (1920 * 1080)));

  const minPerMin = (perMinByModel[state.modelSize] || 1.0)
    * (deviceFactor[state.device] || 1.0)
    * resFactor
    * (followFactor[state.followMode] || 1.0)
    * smoothFactor
    * modeFactor;

  // 增加固定开销（加载模型、写文件、合并音频）
  return Math.max(45, Math.round(durSec * minPerMin + 18));
}

function updateRemainingTime(pct, status) {
  if (!progressEta) return;
  if (status === "done") {
    progressEta.textContent = "剩余 00:00";
    return;
  }
  if (status === "error") {
    progressEta.textContent = "剩余 --";
    return;
  }

  const baseline = state.timing.estimateSec || estimateProcessingSeconds();
  if (pct <= 0 || !state.timing.processStartedAt) {
    progressEta.textContent = baseline > 0 ? `剩余 ${formatDuration(baseline)}` : "剩余 计算中";
    return;
  }

  const elapsedSec = Math.max(1, (Date.now() - state.timing.processStartedAt) / 1000);
  const observedSecPerPct = elapsedSec / pct;
  if (state.timing.emaSecPerPct == null) state.timing.emaSecPerPct = observedSecPerPct;
  state.timing.emaSecPerPct = state.timing.emaSecPerPct * 0.7 + observedSecPerPct * 0.3;

  const observedTotal = state.timing.emaSecPerPct * 100;
  let totalSec;
  if (baseline > 0) {
    // 早期观测样本太少时更信任预估，避免 ETA 剧烈跳变
    if (elapsedSec < 20 && pct < 30) {
      totalSec = baseline;
    } else {
      const blend = pct >= 70 ? 0.78 : (pct >= 45 ? 0.56 : 0.3);
      const observedClamped = Math.min(baseline * 2.4, Math.max(baseline * 0.45, observedTotal));
      totalSec = baseline * (1 - blend) + observedClamped * blend;
    }
  } else {
    totalSec = observedTotal;
  }
  const remainSec = Math.max(0, Math.round(totalSec - elapsedSec));
  progressEta.textContent = `剩余 ${formatDuration(remainSec)}`;
}

function updateEstTime() {
  if (!state.videoMeta) return;
  const estSec = estimateProcessingSeconds();
  state.timing.estimateSec = estSec;
  const modeText = state.processMode === "fast" ? "快速" : "高精度";
  estTime.textContent = `预计处理时间：约 ${formatDuration(estSec)}（${modeText} · ${state.modelSize} · ${state.device.toUpperCase()}）`;
}

// ── 工具函数 ──────────────────────────────────────────────────────
function followModeLabel(v) {
  return { stable: "稳", balanced: "标准", tight: "紧跟" }[v] || v;
}

function lostModeLabel(v) {
  return { hold: "保持最后位置", center: "回到中心" }[v] || v;
}

function scopeLabel(v) {
  return { single: "仅当前帧", to_next: "到下一个纠偏点", all: "到视频结束" }[v] || "已纠偏";
}

function zoomModeLabel(v) {
  return { weak: "弱化自动缩放", fixed: "固定缩放" }[v] || v;
}

function formatDuration(sec) {
  const total = Math.max(0, Math.round(sec || 0));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function formatTime(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2,"0")}:${String(s).padStart(2,"0")}`;
}
