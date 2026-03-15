"""
攀岩视频智能跟随剪辑 - Flask 后端
作者: ClimbingVideoEditor Project
"""

import cv2
import json
import sys
import re
import subprocess
import time
import uuid
import threading
import numpy as np
from collections import deque
from datetime import datetime
from pathlib import Path
from flask import Flask, render_template, request, jsonify, Response, send_file

# ── 可选依赖（启动时检测） ────────────────────────────────────────
try:
    from scipy.ndimage import gaussian_filter1d
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

try:
    import torch
    HAS_TORCH = True
    # Apple Silicon MPS 加速
    if torch.backends.mps.is_available():
        DEVICE = "mps"
    elif torch.cuda.is_available():
        DEVICE = "cuda"
    else:
        DEVICE = "cpu"
except ImportError:
    HAS_TORCH = False
    DEVICE = "cpu"

# ── Flask 应用 ────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
app = Flask(__name__, template_folder=str(BASE_DIR / "templates"),
            static_folder=str(BASE_DIR / "static"))
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024 * 1024  # 4GB 上限

UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "output"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# 全局任务状态
tasks: dict = {}
_model_cache = {}


# ── 工具函数 ──────────────────────────────────────────────────────

def get_model(model_size="nano"):
    """加载 YOLOv8 模型（缓存避免重复加载）"""
    if model_size not in _model_cache:
        name_map = {"nano": "yolov8n.pt", "small": "yolov8s.pt", "medium": "yolov8m.pt"}
        model_name = name_map.get(model_size, "yolov8n.pt")
        _model_cache[model_size] = YOLO(model_name)
    return _model_cache[model_size]


def detect_person_candidates(frame, model, conf=0.1, imgsz=1280):
    """检测帧内人物候选，返回 [(cx, cy, w, h, conf), ...]"""
    def _run_detect(img, detect_conf):
        results = model(img, classes=[0], verbose=False,
                        device=DEVICE, conf=detect_conf, imgsz=imgsz)
        persons = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                persons.append((
                    (x1 + x2) / 2, (y1 + y2) / 2,
                    max(2.0, x2 - x1), max(2.0, y2 - y1),
                    float(box.conf[0]),
                ))
        return persons

    persons = _run_detect(frame, conf)
    if persons:
        return persons

    # CLAHE 兜底
    try:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        enhanced = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        return _run_detect(enhanced, min(conf, 0.08))
    except Exception:
        return []


def _candidate_to_rect(cx, cy, bw, bh, frame_w, frame_h):
    x1 = int(max(0, min(frame_w - 1, cx - bw / 2)))
    y1 = int(max(0, min(frame_h - 1, cy - bh / 2)))
    x2 = int(max(0, min(frame_w, cx + bw / 2)))
    y2 = int(max(0, min(frame_h, cy + bh / 2)))
    if x2 <= x1:
        x2 = min(frame_w, x1 + 1)
    if y2 <= y1:
        y2 = min(frame_h, y1 + 1)
    return x1, y1, x2, y2


def extract_color_hist_from_candidate(frame, candidate):
    """提取候选框内的全身颜色直方图（HSV H-S）"""
    if frame is None or candidate is None:
        return None
    h, w = frame.shape[:2]
    cx, cy, bw, bh = candidate[:4]
    x1, y1, x2, y2 = _candidate_to_rect(cx, cy, bw, bh, w, h)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 24], [0, 180, 0, 256]).astype(np.float32)
    cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    return hist


def compare_color_hist(hist_a, hist_b):
    """颜色相似度，范围 [0, 1]"""
    if hist_a is None or hist_b is None:
        return 0.5
    dist = cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA)
    return float(max(0.0, min(1.0, 1.0 - dist)))


def blend_hist(old_hist, new_hist, alpha=0.1):
    """颜色模板平滑更新，避免单帧误检带偏"""
    if new_hist is None:
        return old_hist
    if old_hist is None:
        return new_hist
    out = (1.0 - alpha) * old_hist + alpha * new_hist
    cv2.normalize(out, out, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    return out.astype(np.float32)


def compute_reference_hist(task):
    """根据参考框与参考时间提取目标颜色模板。"""
    ref_roi = task.get("reference_roi")
    if not ref_roi:
        return None
    ref_time = float(task.get("reference_time", 0.0))
    cap = cv2.VideoCapture(task["video_path"])
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, ref_time) * 1000)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    cx, cy, bw, bh = ref_roi
    return extract_color_hist_from_candidate(frame, (cx, cy, bw, bh))


def choose_best_candidate(
    candidates,
    target_cx=None,
    target_cy=None,
    max_jump=None,
    frame=None,
    target_bw=None,
    target_bh=None,
    target_hist=None,
    frame_diag=None,
):
    """从候选中选最佳框，返回 (best_box, best_hist, best_score)"""
    if not candidates:
        return None, None, 0.0

    if target_cx is None or target_cy is None:
        best = max(candidates, key=lambda p: p[4])
        best_hist = extract_color_hist_from_candidate(frame, best) if frame is not None else None
        return best[:4], best_hist, float(best[4])

    if frame_diag is None:
        frame_diag = max(1.0, float(max_jump or 1000.0))
    if target_bw is None:
        target_bw = np.median([p[2] for p in candidates])
    if target_bh is None:
        target_bh = np.median([p[3] for p in candidates])

    best_score = -1.0
    best_box = None
    best_hist = None
    for cand in candidates:
        cx, cy, bw, bh, conf = cand
        dist = ((cx - target_cx) ** 2 + (cy - target_cy) ** 2) ** 0.5
        if max_jump is not None and dist > max_jump * 1.8:
            continue
        pos_score = 1.0 - min(1.0, dist / max(1.0, frame_diag * 0.35))
        size_log = abs(np.log((bh + 1.0) / (target_bh + 1.0)))
        size_score = 1.0 - min(1.0, size_log / np.log(2.8))
        cand_hist = extract_color_hist_from_candidate(frame, cand) if frame is not None else None
        color_score = compare_color_hist(cand_hist, target_hist)
        conf_score = float(max(0.0, min(1.0, conf)))

        score = 0.52 * color_score + 0.27 * pos_score + 0.15 * size_score + 0.06 * conf_score
        if score > best_score:
            best_score = score
            best_box = cand[:4]
            best_hist = cand_hist

    if best_box is None:
        return None, None, 0.0
    return best_box, best_hist, float(best_score)


def detect_person_in_frame(frame, model, conf=0.1, imgsz=1280,
                           target_cx=None, target_cy=None, max_jump=None,
                           target_bw=None, target_bh=None, target_hist=None,
                           frame_diag=None):
    """
    检测帧中所有人物，返回 (cx, cy, w, h)。
    - 若提供 target_cx/target_cy：选距离目标最近的那个人（多人场景锁定目标）
    - 否则：选置信度最高的人
    - 首次检测失败时用 CLAHE 增强后重试
    """
    persons = detect_person_candidates(frame, model, conf=conf, imgsz=imgsz)
    best_box, best_hist, best_score = choose_best_candidate(
        persons,
        target_cx=target_cx,
        target_cy=target_cy,
        max_jump=max_jump,
        frame=frame,
        target_bw=target_bw,
        target_bh=target_bh,
        target_hist=target_hist,
        frame_diag=frame_diag,
    )
    return best_box, best_hist, best_score


def smooth_path(coords, sigma):
    """对坐标序列做高斯平滑"""
    if not HAS_SCIPY or sigma < 1:
        return coords
    arr = np.array(coords, dtype=float)
    smoothed = gaussian_filter1d(arr, sigma=sigma, axis=0)
    return smoothed.tolist()


def resolve_manual_anchor(frame_idx, manual_anchors):
    """
    根据 scope 解析某帧应生效的手动纠偏锚点。
    scope:
      - single: 仅锚点帧
      - to_next: 锚点帧到下一锚点前
      - all: 从锚点帧到结束（可被后续锚点覆盖）
    """
    if not manual_anchors:
        return None

    frames = sorted(int(k) for k in manual_anchors.keys())
    for idx in range(len(frames) - 1, -1, -1):
        anchor_frame = frames[idx]
        if frame_idx < anchor_frame:
            continue
        anchor = manual_anchors[anchor_frame]
        scope = anchor.get("scope", "to_next")
        if scope == "single":
            if frame_idx == anchor_frame:
                return {"frame_idx": anchor_frame, **anchor}
            continue
        if scope == "to_next":
            next_frame = frames[idx + 1] if idx + 1 < len(frames) else None
            if next_frame is None or frame_idx < next_frame:
                return {"frame_idx": anchor_frame, **anchor}
            continue
        # all
        return {"frame_idx": anchor_frame, **anchor}
    return None


def normalize_zoom_mode(mode):
    """归一化缩放模式：fixed | weak"""
    m = str(mode or "weak").strip().lower()
    return m if m in {"fixed", "weak"} else "weak"


def compute_crop_rect(cx, cy, frame_w, frame_h, out_ratio, zoom, subject_h=None, zoom_mode="weak"):
    """
    根据人物中心点计算裁剪区域。
    out_ratio: (out_w_ratio, out_h_ratio) 相对比例
    zoom: 人物占输出画面高度的比例
    zoom_mode:
      - fixed: 固定缩放（忽略人物框高度变化）
      - weak: 弱化自动缩放（少量参考人物高度，降低“呼吸感”）
    返回 (x1, y1, x2, y2) 整数像素坐标（已 clamp 到画面范围）
    """
    ratio_w, ratio_h = out_ratio

    zoom = max(0.05, min(1.0, float(zoom)))
    zoom_mode = normalize_zoom_mode(zoom_mode)
    min_crop_h = max(64.0, frame_h * 0.18)
    max_crop_h = float(frame_h)
    fixed_crop_h = frame_h * (1.08 - 0.9 * zoom)

    # 根据 zoom_mode 决定缩放策略
    if subject_h is not None and subject_h > 2 and zoom_mode == "weak":
        auto_crop_h = subject_h / zoom
        # 弱化自动缩放：以固定缩放为主，少量参考人物尺寸
        crop_h = fixed_crop_h * 0.72 + auto_crop_h * 0.28
    else:
        crop_h = fixed_crop_h
    crop_h = max(min_crop_h, min(max_crop_h, crop_h))
    crop_w = crop_h * ratio_w / ratio_h

    # 如果裁剪宽超出画面，以画面宽为基准
    if crop_w > frame_w:
        crop_w = frame_w
        crop_h = crop_w * ratio_h / ratio_w
    if crop_h > frame_h:
        crop_h = frame_h
        crop_w = crop_h * ratio_w / ratio_h

    # 以人物中心为裁剪中心
    x1 = cx - crop_w / 2
    y1 = cy - crop_h / 2
    x2 = x1 + crop_w
    y2 = y1 + crop_h

    # Clamp 到画面范围
    if x1 < 0:
        x1, x2 = 0, crop_w
    if x2 > frame_w:
        x2, x1 = frame_w, frame_w - crop_w
    if y1 < 0:
        y1, y2 = 0, crop_h
    if y2 > frame_h:
        y2, y1 = frame_h, frame_h - crop_h

    return int(x1), int(y1), int(x2), int(y2)


def aspect_to_ratio(aspect_str):
    """'9:16' -> (9, 16)"""
    parts = aspect_str.split(":")
    return int(parts[0]), int(parts[1])


def frame_to_jpeg_b64(frame):
    """OpenCV frame -> base64 JPEG string"""
    import base64
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf).decode("utf-8")


def sanitize_upload_basename(name):
    """
    清洗上传文件名（不含扩展名）：
    - 去掉路径与非法字符
    - 去掉首尾空格/点
    - 限制长度，防止过长文件名
    """
    raw = str(name or "").strip()
    if not raw:
        return ""
    cleaned = re.sub(r"[\\/:*?\"<>|]+", "_", raw)
    cleaned = cleaned.replace("\x00", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned[:80].strip()


def resolve_upload_filename(base_name, ext, exclude_path=None):
    """根据目标名称生成 uploads 下不冲突的文件名。"""
    base = sanitize_upload_basename(base_name) or "video"
    ext = (ext or ".mp4").lower()
    candidate = f"{base}{ext}"
    exclude_resolved = None
    if exclude_path:
        try:
            exclude_resolved = Path(exclude_path).resolve()
        except Exception:
            exclude_resolved = None
    idx = 1
    while True:
        cpath = (UPLOAD_DIR / candidate)
        if not cpath.exists():
            return candidate
        if exclude_resolved is not None:
            try:
                if cpath.resolve() == exclude_resolved:
                    return candidate
            except Exception:
                pass
        candidate = f"{base}_{idx}{ext}"
        idx += 1


def resolve_meta_filename(base_name, exclude_path=None):
    """根据目标名称生成 uploads 下不冲突的元数据文件名（.json）。"""
    base = sanitize_upload_basename(base_name) or "video"
    candidate = f"{base}.json"
    exclude_resolved = None
    if exclude_path:
        try:
            exclude_resolved = Path(exclude_path).resolve()
        except Exception:
            exclude_resolved = None
    idx = 1
    while True:
        cpath = (UPLOAD_DIR / candidate)
        if not cpath.exists():
            return candidate
        if exclude_resolved is not None:
            try:
                if cpath.resolve() == exclude_resolved:
                    return candidate
            except Exception:
                pass
        candidate = f"{base}_{idx}.json"
        idx += 1


def find_meta_file_by_task_id(task_id):
    """
    根据 task_id 查找元数据文件路径。
    兼容历史固定命名（task_id.json）与新命名（按视频名命名）两种模式。
    """
    direct = UPLOAD_DIR / f"{task_id}.json"
    if direct.exists():
        return direct
    for meta_file in UPLOAD_DIR.glob("*.json"):
        try:
            meta = json.loads(meta_file.read_text())
            if str(meta.get("task_id")) == str(task_id):
                return meta_file
        except Exception:
            continue
    return None


def resolve_output_video_filename(base_name, ext=".mp4", suffix="_follow", exclude_path=None):
    """根据视频名生成 output 下不冲突的输出文件名。"""
    base = sanitize_upload_basename(base_name) or "output"
    ext = (ext or ".mp4").lower()
    core = f"{base}{suffix}" if suffix else base
    candidate = f"{core}{ext}"
    exclude_resolved = None
    if exclude_path:
        try:
            exclude_resolved = Path(exclude_path).resolve()
        except Exception:
            exclude_resolved = None
    idx = 1
    while True:
        cpath = OUTPUT_DIR / candidate
        if not cpath.exists():
            return candidate
        if exclude_resolved is not None:
            try:
                if cpath.resolve() == exclude_resolved:
                    return candidate
            except Exception:
                pass
        candidate = f"{core}_{idx}{ext}"
        idx += 1


def resolve_output_run_filename(base_name, exclude_path=None):
    """根据视频名生成 output 下不冲突的 run json 文件名。"""
    base = sanitize_upload_basename(base_name) or "output"
    candidate = f"{base}_run.json"
    exclude_resolved = None
    if exclude_path:
        try:
            exclude_resolved = Path(exclude_path).resolve()
        except Exception:
            exclude_resolved = None
    idx = 1
    while True:
        cpath = OUTPUT_DIR / candidate
        if not cpath.exists():
            return candidate
        if exclude_resolved is not None:
            try:
                if cpath.resolve() == exclude_resolved:
                    return candidate
            except Exception:
                pass
        candidate = f"{base}_run_{idx}.json"
        idx += 1


def _same_file(path_a, path_b):
    try:
        return Path(path_a).resolve() == Path(path_b).resolve()
    except Exception:
        return False


def _rename_outputs_for_input(old_input_path, new_input_path, new_base, upload_name):
    """
    重命名与该上传视频关联的输出文件：
    - *_run.json
    - output_video 指向的 mp4
    同步更新 run.json 中 input/output 路径与名称字段。
    """
    old_input = Path(old_input_path).resolve()
    new_input = Path(new_input_path).resolve()
    renamed = []

    for run_file in sorted(OUTPUT_DIR.glob("*_run.json")):
        try:
            run_meta = json.loads(run_file.read_text())
        except Exception:
            continue

        input_video = str(run_meta.get("input_video", "")).strip()
        if not input_video:
            continue

        matched = False
        try:
            matched = Path(input_video).resolve() == old_input
        except Exception:
            matched = False
        if not matched and Path(input_video).name == old_input.name:
            matched = True
        if not matched:
            continue

        old_run_path = run_file.resolve()
        output_video = str(run_meta.get("output_video", "")).strip()
        output_path = None
        if output_video:
            try:
                output_path = Path(output_video).resolve()
            except Exception:
                output_path = None
        if output_path is None or not output_path.exists():
            guess_video = OUTPUT_DIR / (run_file.stem.replace("_run", "") + ".mp4")
            if guess_video.exists():
                output_path = guess_video.resolve()

        new_output_path = None
        if output_path is not None and output_path.exists():
            out_name = resolve_output_video_filename(
                new_base,
                ext=output_path.suffix.lower() or ".mp4",
                suffix="_follow",
                exclude_path=output_path,
            )
            new_output_path = (OUTPUT_DIR / out_name).resolve()
            if new_output_path != output_path:
                output_path.rename(new_output_path)
        run_meta["input_video"] = str(new_input)
        if isinstance(run_meta.get("video_meta"), dict):
            run_meta["video_meta"]["original_name"] = upload_name
        if new_output_path is not None:
            run_meta["output_video"] = str(new_output_path)
            run_meta["output_name"] = new_output_path.name

        new_run_name = resolve_output_run_filename(new_base, exclude_path=old_run_path)
        new_run_path = (OUTPUT_DIR / new_run_name).resolve()
        if new_run_path != old_run_path:
            old_run_path.rename(new_run_path)
        new_run_path.write_text(json.dumps(run_meta, ensure_ascii=False, indent=2))

        renamed.append({
            "run": new_run_path.name,
            "video": new_output_path.name if new_output_path else None,
        })

    return renamed


def _rename_upload_assets(meta_task_id, new_name):
    """
    按 task_id 重命名上传资产与关联输出：
    - uploads 视频文件
    - uploads 元数据 json 文件名与内容
    - output 下关联的视频与 run.json
    """
    meta_file = find_meta_file_by_task_id(meta_task_id)
    if meta_file is None or not meta_file.exists():
        return None, "找不到该上传记录"

    try:
        meta = json.loads(meta_file.read_text())
    except Exception:
        return None, "元数据文件损坏，无法读取"

    old_video_path = (UPLOAD_DIR / str(meta.get("video_file", ""))).resolve()
    if not old_video_path.exists():
        return None, "原视频文件不存在"

    base = sanitize_upload_basename(Path(str(new_name)).stem)
    if not base:
        return None, "名称不能为空"

    new_upload_name = resolve_upload_filename(
        base,
        ext=old_video_path.suffix.lower() or ".mp4",
        exclude_path=old_video_path,
    )
    new_video_path = (UPLOAD_DIR / new_upload_name).resolve()
    try:
        if new_video_path != old_video_path:
            old_video_path.rename(new_video_path)
    except Exception as e:
        return None, f"重命名上传视频失败: {e}"

    meta["video_file"] = new_upload_name
    meta["original_name"] = new_upload_name
    meta["renamed_at"] = time.time()

    new_meta_name = resolve_meta_filename(Path(new_upload_name).stem, exclude_path=meta_file)
    new_meta_path = (UPLOAD_DIR / new_meta_name).resolve()
    try:
        if new_meta_path != meta_file.resolve():
            meta_file.rename(new_meta_path)
        new_meta_path.write_text(json.dumps(meta, ensure_ascii=False))
    except Exception as e:
        return None, f"重命名元数据失败: {e}"

    renamed_outputs = _rename_outputs_for_input(
        old_video_path,
        new_video_path,
        Path(new_upload_name).stem,
        new_upload_name,
    )

    # 同步内存中的会话 task（当前页或历史复用页）
    for t in tasks.values():
        if _same_file(t.get("video_path", ""), old_video_path) or str(t.get("upload_meta_task_id")) == str(meta_task_id):
            t["video_path"] = str(new_video_path)
            t["original_name"] = new_upload_name

    result = {
        "task_id": str(meta.get("task_id", meta_task_id)),
        "original_name": new_upload_name,
        "video_file": new_upload_name,
        "meta_file": new_meta_path.name,
        "renamed_outputs": renamed_outputs,
    }
    return result, None


def has_audio_stream(path):
    """检测视频是否包含音频流。返回 True/False，检测失败返回 None。"""
    try:
        r = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=index",
                "-of", "csv=p=0",
                str(path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            return None
        return bool((r.stdout or "").strip())
    except FileNotFoundError:
        return None
    except Exception:
        return None


def _parse_capture_date_text(raw_text):
    """将 ffprobe 的拍摄时间字段解析为 YYYY-MM-DD。"""
    if not raw_text:
        return None
    txt = str(raw_text).strip()
    if not txt:
        return None

    normalized = txt.replace("UTC ", "").strip()
    candidates = [normalized]
    if normalized.endswith("Z"):
        candidates.append(normalized[:-1] + "+00:00")
    if " " in normalized and "T" not in normalized:
        candidates.append(normalized.replace(" ", "T", 1))

    for c in candidates:
        try:
            dt = datetime.fromisoformat(c)
            return dt.date().isoformat()
        except Exception:
            pass

    fmts = [
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
        "%Y:%m:%d %H:%M:%S",
        "%Y:%m:%d",
    ]
    for fmt in fmts:
        try:
            dt = datetime.strptime(normalized, fmt)
            return dt.date().isoformat()
        except Exception:
            continue
    return None


def probe_capture_date(video_path):
    """读取视频拍摄日期（优先 creation_time / quicktime creationdate）。"""
    try:
        r = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries",
                "format_tags=creation_time:format_tags=com.apple.quicktime.creationdate:stream_tags=creation_time:stream_tags=com.apple.quicktime.creationdate",
                "-of", "json",
                str(video_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            return None

        data = json.loads(r.stdout or "{}")
        candidates = []
        fmt_tags = (data.get("format") or {}).get("tags") or {}
        if isinstance(fmt_tags, dict):
            candidates.extend([
                fmt_tags.get("com.apple.quicktime.creationdate"),
                fmt_tags.get("creation_time"),
            ])
        for s in (data.get("streams") or []):
            tags = (s or {}).get("tags") or {}
            if not isinstance(tags, dict):
                continue
            candidates.extend([
                tags.get("com.apple.quicktime.creationdate"),
                tags.get("creation_time"),
            ])
        for val in candidates:
            parsed = _parse_capture_date_text(val)
            if parsed:
                return parsed
        return None
    except FileNotFoundError:
        return None
    except Exception:
        return None


def merge_original_audio(tmp_video_path, src_video_path, out_video_path):
    """
    把原视频音轨并入裁剪后视频。返回 (ok, detail)。
    detail 为成功策略名或失败信息。
    """
    strategies = [
        (
            "copy_video_aac_audio",
            [
                "ffmpeg", "-y",
                "-i", str(tmp_video_path),
                "-i", str(src_video_path),
                "-map", "0:v:0",
                "-map", "1:a:0?",
                "-c:v", "copy",
                "-c:a", "aac",
                "-b:a", "192k",
                "-shortest",
                str(out_video_path),
            ],
        ),
        (
            "reencode_video_aac_audio",
            [
                "ffmpeg", "-y",
                "-i", str(tmp_video_path),
                "-i", str(src_video_path),
                "-map", "0:v:0",
                "-map", "1:a:0?",
                "-c:v", "libx264",
                "-crf", "18",
                "-preset", "fast",
                "-c:a", "aac",
                "-b:a", "192k",
                "-shortest",
                str(out_video_path),
            ],
        ),
    ]

    errors = []
    for name, cmd in strategies:
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            return True, name
        except FileNotFoundError:
            return False, "ffmpeg_not_found"
        except subprocess.CalledProcessError as e:
            stderr_tail = (e.stderr or "").strip()[-240:]
            errors.append(f"{name}: {stderr_tail or 'unknown ffmpeg error'}")
        except Exception as e:
            errors.append(f"{name}: {e}")
    return False, " | ".join(errors)[:800]


# ── 路由 ──────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", has_yolo=HAS_YOLO, device=DEVICE)


@app.route("/api/upload", methods=["POST"])
def upload_video():
    """接收视频文件，保存到 uploads/，返回 task_id 和视频基本信息"""
    if "video" not in request.files:
        return jsonify({"error": "没有收到视频文件"}), 400

    f = request.files["video"]
    task_id = str(uuid.uuid4())[:8]
    source_name = f.filename or "upload.mp4"
    ext = Path(source_name).suffix.lower() or ".mp4"
    custom_name = request.form.get("custom_name", "")
    default_base = Path(source_name).stem or "video"
    custom_base = Path(str(custom_name)).stem if str(custom_name).strip() else ""
    target_base = sanitize_upload_basename(custom_base) or sanitize_upload_basename(default_base) or "video"
    save_filename = resolve_upload_filename(target_base, ext)
    save_path = UPLOAD_DIR / save_filename
    f.save(str(save_path))

    # 读取视频基本信息
    cap = cv2.VideoCapture(str(save_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps
    cap.release()
    capture_date = probe_capture_date(save_path)

    tasks[task_id] = {
        "status": "uploaded",
        "video_path": str(save_path),
        "original_name": save_filename,
        "source_name": source_name,
        "upload_meta_task_id": task_id,
        "fps": fps,
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration": duration,
        "capture_date": capture_date,
        "detections": {},
        "manual_anchors": {},
        "progress": 0,
        "status_msg": "",
        "output_path": None,
        "run_log_path": None,
    }

    # 持久化元数据（服务器重启后仍可读取历史记录）
    meta = {
        "task_id": task_id,
        "original_name": save_filename,
        "source_name": source_name,
        "fps": fps,
        "duration": round(duration, 2),
        "width": width,
        "height": height,
        "total_frames": total_frames,
        "upload_time": time.time(),
        "video_file": save_path.name,
        "capture_date": capture_date,
    }
    (UPLOAD_DIR / f"{task_id}.json").write_text(json.dumps(meta, ensure_ascii=False))

    return jsonify({
        "task_id": task_id,
        "original_name": save_filename,
        "source_name": source_name,
        "fps": fps,
        "duration": round(duration, 2),
        "width": width,
        "height": height,
        "total_frames": total_frames,
        "capture_date": capture_date,
    })


@app.route("/api/uploads", methods=["GET"])
def list_uploads():
    """
    扫描 uploads/ 目录，返回所有历史上传视频的元数据列表（按上传时间倒序）。
    对于没有 .json 元数据的旧视频文件，自动读取视频信息并补全生成元数据。
    """
    VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
    meta_files = list(UPLOAD_DIR.glob("*.json"))
    referenced_video_files = set()
    for meta_file in meta_files:
        try:
            meta = json.loads(meta_file.read_text())
            vf = str(meta.get("video_file", "")).strip()
            if vf:
                referenced_video_files.add(vf)
        except Exception:
            continue

    # ── 补全旧视频：扫描没有配套 .json 的视频文件 ──────────────────
    for video_path in UPLOAD_DIR.iterdir():
        if video_path.suffix.lower() not in VIDEO_EXTS:
            continue
        if video_path.name in referenced_video_files:
            continue
        task_id = video_path.stem          # 文件名去掉扩展名即 task_id
        meta_file = UPLOAD_DIR / f"{task_id}.json"
        if meta_file.exists():
            continue                       # 已有元数据，跳过

        # 读取视频基本信息
        try:
            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            if width == 0 or height == 0:
                continue                   # 无效视频文件

            duration = total_frames / fps
            capture_date = probe_capture_date(video_path)
            meta = {
                "task_id": task_id,
                "original_name": video_path.name,
                "fps": round(fps, 3),
                "duration": round(duration, 2),
                "width": width,
                "height": height,
                "total_frames": total_frames,
                "upload_time": video_path.stat().st_mtime,  # 用文件修改时间
                "video_file": video_path.name,
                "capture_date": capture_date,
            }
            meta_file.write_text(json.dumps(meta, ensure_ascii=False))
        except Exception:
            continue

    # ── 扫描 output，标记哪些上传视频已完成剪辑 ─────────────────────
    done_input_names = set()
    for run_file in OUTPUT_DIR.glob("*_run.json"):
        try:
            run_meta = json.loads(run_file.read_text())
        except Exception:
            continue
        status = str(run_meta.get("status", "")).lower()
        if status and status != "done":
            continue
        output_video = str(run_meta.get("output_video", "")).strip()
        if output_video:
            try:
                out_path = Path(output_video)
                if out_path.exists() and out_path.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi", ".m4v"}:
                    pass
            except Exception:
                continue
        input_video = str(run_meta.get("input_video", "")).strip()
        if input_video:
            done_input_names.add(Path(input_video).name)

    # ── 正式读取所有 .json 并返回 ───────────────────────────────────
    results = []
    seen_video_files = set()
    for meta_file in sorted(UPLOAD_DIR.glob("*.json"),
                            key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            meta = json.loads(meta_file.read_text())
            video_path = UPLOAD_DIR / meta["video_file"]
            if not video_path.exists():
                continue
            if video_path.name in seen_video_files:
                continue
            if not meta.get("capture_date"):
                capture_date = probe_capture_date(video_path)
                if capture_date:
                    meta["capture_date"] = capture_date
                    try:
                        meta_file.write_text(json.dumps(meta, ensure_ascii=False))
                    except Exception:
                        pass
            cap = cv2.VideoCapture(str(video_path))
            ret, frame = cap.read()
            cap.release()
            thumb_b64 = frame_to_jpeg_b64(
                cv2.resize(frame, (160, int(160 * meta["height"] / meta["width"])))
            ) if ret else None
            meta["thumb_b64"] = thumb_b64
            has_output = video_path.name in done_input_names
            if not has_output:
                stem = video_path.stem
                # 兼容极旧版本：仅有 follow 视频但缺失 run.json
                has_output = any(OUTPUT_DIR.glob(f"{stem}_follow*.mp4"))
            meta["has_output"] = bool(has_output)
            results.append(meta)
            seen_video_files.add(video_path.name)
        except Exception:
            continue
    return jsonify({"uploads": results})


@app.route("/api/select_upload", methods=["POST"])
def select_upload():
    """从历史上传中选择一个视频，创建新 task 并返回 task_id"""
    data = request.json
    original_task_id = data.get("task_id")

    meta_file = find_meta_file_by_task_id(original_task_id)
    if meta_file is None or not meta_file.exists():
        return jsonify({"error": "找不到该上传记录"}), 404

    meta = json.loads(meta_file.read_text())
    video_path = UPLOAD_DIR / meta["video_file"]
    if not video_path.exists():
        return jsonify({"error": "视频文件已不存在"}), 404
    capture_date = meta.get("capture_date")
    if not capture_date:
        capture_date = probe_capture_date(video_path)
        if capture_date:
            meta["capture_date"] = capture_date
            try:
                meta_file.write_text(json.dumps(meta, ensure_ascii=False))
            except Exception:
                pass

    # 为本次会话创建新 task（复用同一个视频文件，不重复复制）
    new_task_id = str(uuid.uuid4())[:8]
    tasks[new_task_id] = {
        "status": "uploaded",
        "video_path": str(video_path),
        "original_name": meta.get("original_name", video_path.name),
        "upload_meta_task_id": original_task_id,
        "fps": meta["fps"],
        "total_frames": meta["total_frames"],
        "width": meta["width"],
        "height": meta["height"],
        "duration": meta["duration"],
        "capture_date": capture_date,
        "detections": {},
        "manual_anchors": {},
        "progress": 0,
        "status_msg": "",
        "output_path": None,
        "run_log_path": None,
    }

    return jsonify({
        "task_id": new_task_id,
        "fps": meta["fps"],
        "duration": meta["duration"],
        "width": meta["width"],
        "height": meta["height"],
        "total_frames": meta["total_frames"],
        "original_name": meta.get("original_name", video_path.name),
        "capture_date": capture_date,
    })


@app.route("/api/rename_upload", methods=["POST"])
def rename_upload():
    """按当前会话 task_id 重命名上传视频与关联输出。"""
    data = request.json or {}
    task_id = data.get("task_id")
    new_name = data.get("new_name", "")

    task = tasks.get(task_id)
    if not task:
        return jsonify({"error": "无效 task_id"}), 404
    meta_task_id = task.get("upload_meta_task_id", task_id)
    result, err = _rename_upload_assets(meta_task_id, new_name)
    if err:
        return jsonify({"error": err}), 400

    # 当前会话 task_id 返回给前端，便于 UI 继续使用当前 task
    return jsonify({
        "ok": True,
        "task_id": task_id,
        "original_name": result["original_name"],
        "video_file": result["video_file"],
        "meta_file": result["meta_file"],
        "renamed_output_count": len(result.get("renamed_outputs", [])),
    })


@app.route("/api/rename_history_upload", methods=["POST"])
def rename_history_upload():
    """在历史上传列表中重命名：同时更新 uploads 与关联 output 文件。"""
    data = request.json or {}
    meta_task_id = data.get("task_id")
    new_name = data.get("new_name", "")
    if not meta_task_id:
        return jsonify({"error": "缺少 task_id"}), 400

    result, err = _rename_upload_assets(meta_task_id, new_name)
    if err:
        return jsonify({"error": err}), 400

    return jsonify({
        "ok": True,
        "task_id": result["task_id"],
        "original_name": result["original_name"],
        "video_file": result["video_file"],
        "meta_file": result["meta_file"],
        "renamed_output_count": len(result.get("renamed_outputs", [])),
    })


@app.route("/api/delete_upload", methods=["POST"])
def delete_upload():
    """删除一条历史上传记录（视频文件 + 元数据）"""
    data = request.json
    task_id = data.get("task_id")
    meta_file = find_meta_file_by_task_id(task_id)
    if meta_file is None or not meta_file.exists():
        return jsonify({"error": "记录不存在"}), 404
    meta = json.loads(meta_file.read_text())
    video_path = UPLOAD_DIR / meta["video_file"]
    try:
        video_path.unlink(missing_ok=True)
        meta_file.unlink(missing_ok=True)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    return jsonify({"ok": True})


@app.route("/api/get_frame", methods=["POST"])
def get_frame():
    """
    返回指定时间点的视频帧（用于参考框选界面）。
    限制最大宽度 800px，返回实际显示尺寸供前端做坐标换算。
    """
    data = request.json
    task_id = data["task_id"]
    time_sec = float(data.get("time_sec", 0))

    task = tasks.get(task_id)
    if not task:
        return jsonify({"error": "无效 task_id"}), 404

    cap = cv2.VideoCapture(task["video_path"])
    cap.set(cv2.CAP_PROP_POS_MSEC, time_sec * 1000)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return jsonify({"error": "读帧失败"}), 500

    h, w = frame.shape[:2]
    max_display_w = 800
    if w > max_display_w:
        scale = max_display_w / w
        frame = cv2.resize(frame, (max_display_w, int(h * scale)))

    dh, dw = frame.shape[:2]
    return jsonify({
        "img_b64": frame_to_jpeg_b64(frame),
        "display_w": dw,
        "display_h": dh,
        "video_w": task["width"],
        "video_h": task["height"],
    })


@app.route("/api/set_reference", methods=["POST"])
def set_reference():
    """
    接收前端在参考帧上圈选的矩形（display 坐标），
    换算为视频原始坐标后存入 task["reference_roi"]。
    """
    data = request.json
    task_id = data["task_id"]
    if data.get("clear"):
        task = tasks.get(task_id)
        if not task:
            return jsonify({"error": "无效 task_id"}), 404
        task.pop("reference_roi", None)
        task.pop("reference_time", None)
        return jsonify({"ok": True, "cleared": True})

    x1 = float(data.get("x1", 0))
    y1 = float(data.get("y1", 0))
    x2 = float(data.get("x2", 0))
    y2 = float(data.get("y2", 0))
    display_w = float(data.get("display_w", 0))
    display_h = float(data.get("display_h", 0))
    time_sec = float(data.get("time_sec", 0))

    task = tasks.get(task_id)
    if not task:
        return jsonify({"error": "无效 task_id"}), 404

    if display_w <= 1 or display_h <= 1 or abs(x2 - x1) < 2 or abs(y2 - y1) < 2:
        task.pop("reference_roi", None)
        task.pop("reference_time", None)
        return jsonify({"ok": True, "cleared": True})

    # 归一化（确保 x1<x2, y1<y2）
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)

    # 映射到视频坐标
    sx = task["width"] / display_w
    sy = task["height"] / display_h
    vid_x1, vid_y1 = x1 * sx, y1 * sy
    vid_x2, vid_y2 = x2 * sx, y2 * sy

    cx = (vid_x1 + vid_x2) / 2
    cy = (vid_y1 + vid_y2) / 2
    bw = vid_x2 - vid_x1
    bh = vid_y2 - vid_y1

    task["reference_roi"] = (cx, cy, bw, bh)
    task["reference_time"] = time_sec
    return jsonify({"ok": True, "cx": round(cx), "cy": round(cy),
                    "bw": round(bw), "bh": round(bh)})


@app.route("/api/correction_candidates", methods=["POST"])
def correction_candidates():
    """返回某一帧的候选人物框，供前端人工纠偏选择。"""
    data = request.json
    task_id = data.get("task_id")
    frame_idx = int(data.get("frame_idx", 0))
    model_size = data.get("model_size", "medium")

    task = tasks.get(task_id)
    if not task:
        return jsonify({"error": "无效 task_id"}), 404
    if frame_idx < 0 or frame_idx >= task["total_frames"]:
        return jsonify({"error": "frame_idx 越界"}), 400
    if not HAS_YOLO:
        return jsonify({"error": "未安装 ultralytics，无法生成纠偏候选"}), 500

    cap = cv2.VideoCapture(task["video_path"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return jsonify({"error": "读取帧失败"}), 500

    model = get_model(model_size)
    persons = detect_person_candidates(frame, model, conf=0.06, imgsz=1280)
    persons = sorted(persons, key=lambda p: p[4], reverse=True)[:12]

    h, w = frame.shape[:2]
    max_display_w = 960
    if w > max_display_w:
        scale = max_display_w / w
        display = cv2.resize(frame, (max_display_w, int(h * scale)))
    else:
        display = frame
    dh, dw = display.shape[:2]
    sx = dw / w
    sy = dh / h

    candidates = []
    for idx, p in enumerate(persons):
        cx, cy, bw, bh, conf = p
        x1 = max(0.0, cx - bw / 2)
        y1 = max(0.0, cy - bh / 2)
        x2 = min(float(w), cx + bw / 2)
        y2 = min(float(h), cy + bh / 2)
        candidates.append({
            "id": idx + 1,
            "conf": round(float(conf), 4),
            "cx": float(cx), "cy": float(cy),
            "bw": float(bw), "bh": float(bh),
            "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
            "dx1": float(x1 * sx), "dy1": float(y1 * sy),
            "dx2": float(x2 * sx), "dy2": float(y2 * sy),
        })

    current = task.get("detections", {}).get(frame_idx)
    current_info = None
    if current:
        current_info = {
            "cx": float(current[0]), "cy": float(current[1]),
            "bw": float(current[2]), "bh": float(current[3]),
        }

    manual_anchor = task.get("manual_anchors", {}).get(frame_idx)
    return jsonify({
        "task_id": task_id,
        "frame_idx": frame_idx,
        "img_b64": frame_to_jpeg_b64(display),
        "display_w": dw, "display_h": dh,
        "video_w": w, "video_h": h,
        "candidates": candidates,
        "current_detection": current_info,
        "manual_anchor": manual_anchor,
    })


@app.route("/api/set_anchor", methods=["POST"])
def set_anchor():
    """保存/清除人工纠偏锚点。"""
    data = request.json
    task_id = data.get("task_id")
    frame_idx = int(data.get("frame_idx", 0))
    scope = data.get("scope", "to_next")
    if scope not in {"single", "to_next", "all"}:
        scope = "to_next"

    task = tasks.get(task_id)
    if not task:
        return jsonify({"error": "无效 task_id"}), 404
    if frame_idx < 0 or frame_idx >= task["total_frames"]:
        return jsonify({"error": "frame_idx 越界"}), 400

    anchors = task.setdefault("manual_anchors", {})
    if data.get("clear"):
        anchors.pop(frame_idx, None)
        return jsonify({"ok": True, "cleared": True, "frame_idx": frame_idx})

    if all(k in data for k in ("cx", "cy", "bw", "bh")):
        cx = float(data["cx"])
        cy = float(data["cy"])
        bw = max(2.0, float(data["bw"]))
        bh = max(2.0, float(data["bh"]))
    else:
        x1 = float(data.get("x1", 0))
        y1 = float(data.get("y1", 0))
        x2 = float(data.get("x2", 0))
        y2 = float(data.get("y2", 0))
        display_w = float(data.get("display_w", 0))
        display_h = float(data.get("display_h", 0))
        if display_w <= 1 or display_h <= 1:
            return jsonify({"error": "display 尺寸无效"}), 400
        if abs(x2 - x1) < 3 or abs(y2 - y1) < 3:
            return jsonify({"error": "纠偏框太小"}), 400
        sx = task["width"] / display_w
        sy = task["height"] / display_h
        vx1, vy1 = min(x1, x2) * sx, min(y1, y2) * sy
        vx2, vy2 = max(x1, x2) * sx, max(y1, y2) * sy
        cx = (vx1 + vx2) / 2
        cy = (vy1 + vy2) / 2
        bw = max(2.0, vx2 - vx1)
        bh = max(2.0, vy2 - vy1)

    cx = max(0.0, min(float(task["width"]), cx))
    cy = max(0.0, min(float(task["height"]), cy))

    anchor = {
        "cx": cx, "cy": cy,
        "bw": bw, "bh": bh,
        "scope": scope,
        "updated_at": time.time(),
    }
    anchors[frame_idx] = anchor
    task.setdefault("detections", {})[frame_idx] = (cx, cy, bw, bh)

    return jsonify({
        "ok": True,
        "frame_idx": frame_idx,
        "anchor": anchor,
    })


@app.route("/api/analyze", methods=["POST"])
def analyze_keyframes():
    """
    对视频每隔 interval 秒抽取一帧，用 YOLO 检测人物位置。
    结果以 JSON 返回给前端，用于即时预览。
    """
    data = request.json
    task_id = data.get("task_id")
    model_size = data.get("model_size", "medium")
    interval = float(data.get("interval", 5.0))  # 秒
    aspect = data.get("aspect", "9:16")
    zoom = float(data.get("zoom", 0.3))
    zoom_mode = normalize_zoom_mode(data.get("zoom_mode", "weak"))

    task = tasks.get(task_id)
    if not task:
        return jsonify({"error": "无效 task_id"}), 404

    if not HAS_YOLO:
        return jsonify({"error": "未安装 ultralytics，请运行 pip install ultralytics"}), 500

    video_path = task["video_path"]
    fps = task["fps"]
    total_frames = task["total_frames"]
    width = task["width"]
    height = task["height"]

    max_count = int(data.get("max_count", 30))  # 最多返回帧数

    model = get_model(model_size)
    cap = cv2.VideoCapture(video_path)
    task["detections"] = {}

    keyframe_results = []
    step = max(1, int(fps * interval))
    frame_indices = list(range(0, total_frames, step))
    if max_count > 0:
        frame_indices = frame_indices[:max_count]

    THUMB_W = 320
    thumb_h = int(THUMB_W * height / width)
    scale = THUMB_W / width

    # 初始化追踪位置：优先用用户圈选的参考目标
    ref_roi = task.get("reference_roi")          # (cx, cy, bw, bh) 视频坐标
    track_cx = ref_roi[0] if ref_roi else None
    track_cy = ref_roi[1] if ref_roi else None
    track_bw = ref_roi[2] if ref_roi else width * 0.2
    track_bh = ref_roi[3] if ref_roi else height * 0.35
    target_hist = compute_reference_hist(task)
    manual_anchors = task.get("manual_anchors", {})
    frame_diag = (width ** 2 + height ** 2) ** 0.5
    max_jump = frame_diag * 0.2
    out_ratio = aspect_to_ratio(aspect)

    for fi in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ret, frame = cap.read()
        if not ret:
            continue

        active_anchor = resolve_manual_anchor(fi, manual_anchors)
        force_anchor_now = bool(active_anchor and active_anchor["frame_idx"] == fi)
        box_hist = None
        box_score = 0.0

        if force_anchor_now:
            box = (
                float(active_anchor["cx"]),
                float(active_anchor["cy"]),
                float(active_anchor.get("bw", width * 0.2)),
                float(active_anchor.get("bh", height * 0.35)),
            )
            box_hist = extract_color_hist_from_candidate(frame, box)
            box_score = 1.0
        else:
            box, box_hist, box_score = detect_person_in_frame(
                frame,
                model,
                target_cx=track_cx,
                target_cy=track_cy,
                max_jump=max_jump if track_cx is not None else None,
                target_bw=track_bw,
                target_bh=track_bh,
                target_hist=target_hist,
                frame_diag=frame_diag,
            )
            if box is None and active_anchor:
                box = (
                    float(active_anchor["cx"]),
                    float(active_anchor["cy"]),
                    float(active_anchor.get("bw", width * 0.2)),
                    float(active_anchor.get("bh", height * 0.35)),
                )
                box_hist = extract_color_hist_from_candidate(frame, box)
                box_score = 0.9
        time_sec = fi / fps

        entry = {
            "frame_idx": fi,
            "time_sec": round(time_sec, 2),
            "cx": None, "cy": None, "bw": None, "bh": None,
            "manual_anchor": force_anchor_now,
            "anchor_scope": active_anchor.get("scope") if force_anchor_now else None,
            "score": round(float(box_score), 4),
        }

        thumb = cv2.resize(frame, (THUMB_W, thumb_h))

        if box:
            cx, cy, bw, bh = box
            entry.update({"cx": cx, "cy": cy, "bw": bw, "bh": bh})
            task["detections"][fi] = (cx, cy, bw, bh)
            track_cx, track_cy, track_bw, track_bh = cx, cy, bw, bh
            if box_hist is not None and (force_anchor_now or box_score >= 0.45):
                target_hist = blend_hist(target_hist, box_hist, alpha=0.12)

            # 在缩略图上画检测框
            tx1 = max(0, int((cx - bw / 2) * scale))
            ty1 = max(0, int((cy - bh / 2) * scale))
            tx2 = min(THUMB_W, int((cx + bw / 2) * scale))
            ty2 = min(thumb_h, int((cy + bh / 2) * scale))
            if force_anchor_now:
                box_color = (255, 170, 30)
                label = "MANUAL"
            else:
                box_color = (0, 220, 80)
                label = "LOCK"
            cv2.rectangle(thumb, (tx1, ty1), (tx2, ty2), box_color, 2)
            # 左上角小标签
            cv2.rectangle(thumb, (tx1, ty1 - 16), (tx1 + 48, ty1), box_color, -1)
            cv2.putText(thumb, label, (tx1 + 2, ty1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1, cv2.LINE_AA)

            x1, y1, x2, y2 = compute_crop_rect(
                cx, cy, width, height, out_ratio, zoom,
                subject_h=bh, zoom_mode=zoom_mode,
            )
            crop = frame[y1:y2, x1:x2]
            out_h = 320
            out_w = int(out_h * out_ratio[0] / out_ratio[1])
            crop = cv2.resize(crop, (out_w, out_h))
            entry["crop_b64"] = frame_to_jpeg_b64(crop)
        else:
            out_h = 320
            out_w = int(out_h * out_ratio[0] / out_ratio[1])
            fallback = cv2.resize(frame, (out_w, out_h))
            entry["crop_b64"] = frame_to_jpeg_b64(fallback)

        entry["thumb_b64"] = frame_to_jpeg_b64(thumb)
        keyframe_results.append(entry)

    cap.release()
    task["status"] = "analyzed"
    task["keyframe_results"] = [{
        "frame_idx": e["frame_idx"],
        "time_sec": e["time_sec"],
        "cx": e["cx"], "cy": e["cy"], "bw": e["bw"], "bh": e["bh"],
        "manual_anchor": e.get("manual_anchor", False),
        "anchor_scope": e.get("anchor_scope"),
        "score": e.get("score", 0),
    } for e in keyframe_results]
    task["last_analyze_params"] = {
        "model_size": model_size,
        "interval": interval,
        "max_count": max_count,
        "aspect": aspect,
        "zoom": zoom,
        "zoom_mode": zoom_mode,
        "analyzed_at": time.time(),
    }

    return jsonify({
        "task_id": task_id,
        "width": width,
        "height": height,
        "keyframes": keyframe_results,
    })


@app.route("/api/preview_frame", methods=["POST"])
def preview_frame():
    """
    根据前端传来的参数，对指定帧实时生成裁剪预览图。
    不需要重跑 YOLO，直接用已有的检测坐标。
    """
    data = request.json
    task_id = data["task_id"]
    frame_idx = int(data["frame_idx"])
    aspect = data.get("aspect", "9:16")
    zoom = float(data.get("zoom", 0.3))
    zoom_mode = normalize_zoom_mode(data.get("zoom_mode", "weak"))

    task = tasks.get(task_id)
    if not task:
        return jsonify({"error": "无效 task_id"}), 404

    cap = cv2.VideoCapture(task["video_path"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return jsonify({"error": "读取帧失败"}), 500

    h, w = frame.shape[:2]
    det = task["detections"].get(frame_idx)
    ratio = aspect_to_ratio(aspect)

    if det:
        cx, cy, bw, bh = det
        x1, y1, x2, y2 = compute_crop_rect(
            cx, cy, w, h, ratio, zoom, subject_h=bh, zoom_mode=zoom_mode
        )
        cropped = frame[y1:y2, x1:x2]
        # 统一输出尺寸
        out_h = 480
        out_w = int(out_h * ratio[0] / ratio[1])
        cropped = cv2.resize(cropped, (out_w, out_h))
    else:
        # 没检测到人物，返回按比例居中缩放结果
        out_h = 480
        out_w = int(out_h * ratio[0] / ratio[1])
        cropped = cv2.resize(frame, (out_w, out_h))

    return jsonify({"img_b64": frame_to_jpeg_b64(cropped)})


@app.route("/api/process", methods=["POST"])
def process_video():
    """启动全量视频处理（后台线程），立即返回 task_id"""
    data = request.json
    task_id = data["task_id"]
    aspect = data.get("aspect", "9:16")
    zoom = float(data.get("zoom", 0.3))
    zoom_mode = normalize_zoom_mode(data.get("zoom_mode", "weak"))
    smooth = float(data.get("smooth", 40))
    model_size = data.get("model_size", "medium")
    follow_mode = data.get("follow_mode", "balanced")
    lost_mode = data.get("lost_mode", "hold")
    process_mode = data.get("process_mode", "fast")

    task = tasks.get(task_id)
    if not task:
        return jsonify({"error": "无效 task_id"}), 404

    task["status"] = "processing"
    task["progress"] = 0
    task["status_msg"] = "准备处理中..."
    task["run_log_path"] = None

    thread = threading.Thread(
        target=_process_worker,
        args=(task_id, aspect, zoom, zoom_mode, smooth, model_size, follow_mode, lost_mode, process_mode),
        daemon=True,
    )
    thread.start()

    return jsonify({"task_id": task_id, "status": "processing"})


def _process_worker(task_id, aspect, zoom, zoom_mode, smooth, model_size, follow_mode, lost_mode, process_mode):
    """后台线程包装：确保异常不会让进度卡死在 0%"""
    try:
        _process_worker_impl(
            task_id, aspect, zoom, zoom_mode, smooth, model_size, follow_mode, lost_mode, process_mode
        )
    except Exception as e:
        task = tasks.get(task_id)
        if task is not None:
            err_meta = {
                "task_id": task_id,
                "status": "error",
                "error": str(e),
                "time": time.time(),
                "params": {
                    "aspect": aspect, "zoom": zoom, "smooth": smooth,
                    "model_size": model_size, "follow_mode": follow_mode,
                    "lost_mode": lost_mode, "process_mode": process_mode, "zoom_mode": zoom_mode,
                },
                "video_path": task.get("video_path"),
            }
            try:
                run_meta_path = _write_run_meta(task_id, err_meta)
                task["run_log_path"] = str(run_meta_path.resolve())
            except Exception:
                pass
            task["status"] = "error"
            task["status_msg"] = f"处理失败：{str(e)[:180]}"
            task["progress"] = task.get("progress", 0)


def _sparse_detect_anchors(task, model, step_frames, follow_cfg, on_progress=None):
    """按较大间隔抽帧检测，作为快速模式锚点。"""
    video_path = task["video_path"]
    fps = task["fps"]
    total_frames = task["total_frames"]
    width = task["width"]
    height = task["height"]
    frame_diag = (width ** 2 + height ** 2) ** 0.5
    max_jump = frame_diag * follow_cfg["jump_ratio"] * 1.2

    ref_roi = task.get("reference_roi")
    target_cx = ref_roi[0] if ref_roi else None
    target_cy = ref_roi[1] if ref_roi else None
    target_bw = ref_roi[2] if ref_roi else width * 0.2
    target_bh = ref_roi[3] if ref_roi else height * 0.35
    target_hist = compute_reference_hist(task)
    manual_anchors = task.get("manual_anchors", {})

    indices = list(range(0, total_frames, max(1, int(step_frames))))
    if len(indices) > 180:
        sample = np.linspace(0, len(indices) - 1, 180).astype(int).tolist()
        indices = [indices[i] for i in sorted(set(sample))]

    anchors = {}
    cap = cv2.VideoCapture(video_path)
    total = max(1, len(indices))
    for idx, fi in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ret, frame = cap.read()
        if not ret:
            if on_progress:
                on_progress(idx + 1, total)
            continue

        active_anchor = resolve_manual_anchor(fi, manual_anchors)
        if active_anchor:
            box = (
                float(active_anchor["cx"]),
                float(active_anchor["cy"]),
                max(2.0, float(active_anchor.get("bw", target_bw))),
                max(2.0, float(active_anchor.get("bh", target_bh))),
            )
            box_hist = extract_color_hist_from_candidate(frame, box)
            score = 1.0
        else:
            box, box_hist, score = detect_person_in_frame(
                frame, model,
                conf=0.1, imgsz=1280,
                target_cx=target_cx, target_cy=target_cy,
                max_jump=max_jump if target_cx is not None else None,
                target_bw=target_bw, target_bh=target_bh,
                target_hist=target_hist, frame_diag=frame_diag,
            )
        if box is None:
            if on_progress:
                on_progress(idx + 1, total)
            continue
        anchors[int(fi)] = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        target_cx, target_cy, target_bw, target_bh = box
        if box_hist is not None and score >= 0.4:
            target_hist = blend_hist(target_hist, box_hist, alpha=0.12)
        if on_progress:
            on_progress(idx + 1, total)
    cap.release()
    if on_progress:
        on_progress(total, total)
    return anchors


def _write_run_meta(task_id, run_meta, run_filename=None):
    run_name = run_filename or f"{task_id}_run.json"
    run_path = OUTPUT_DIR / run_name
    run_path.write_text(json.dumps(run_meta, ensure_ascii=False, indent=2))
    return run_path


def _process_worker_impl(task_id, aspect, zoom, zoom_mode, smooth, model_size, follow_mode, lost_mode, process_mode):
    """全量处理视频的后台线程"""
    task = tasks[task_id]
    video_path = task["video_path"]
    fps = task["fps"]
    width = task["width"]
    height = task["height"]
    total_frames = task["total_frames"]

    follow_mode = follow_mode if follow_mode in {"stable", "balanced", "tight"} else "balanced"
    lost_mode = lost_mode if lost_mode in {"hold", "center"} else "hold"
    process_mode = process_mode if process_mode in {"fast", "quality"} else "fast"
    zoom_mode = normalize_zoom_mode(zoom_mode)
    if process_mode == "fast":
        stage_weights = {"detect": 0.14, "smooth": 0.04, "render": 0.74, "audio": 0.08}
    else:
        stage_weights = {"detect": 0.52, "smooth": 0.06, "render": 0.34, "audio": 0.08}
    stage_prefix = {}
    acc = 0.0
    for key in ("detect", "smooth", "render", "audio"):
        stage_prefix[key] = acc
        acc += stage_weights[key]
    last_progress = int(task.get("progress", 0))

    def set_stage_progress(stage, frac, msg=None):
        nonlocal last_progress
        frac = max(0.0, min(1.0, float(frac)))
        pct = int(round((stage_prefix[stage] + stage_weights[stage] * frac) * 100))
        if stage != "audio":
            pct = min(99, pct)
        if pct < last_progress:
            pct = last_progress
        task["progress"] = pct
        if msg is not None:
            task["status_msg"] = msg
        last_progress = pct
    follow_cfg = {
        "stable": {"sigma_mul": 1.35, "jump_ratio": 0.14, "miss_seconds": 2.5},
        "balanced": {"sigma_mul": 1.0, "jump_ratio": 0.2, "miss_seconds": 2.0},
        "tight": {"sigma_mul": 0.7, "jump_ratio": 0.28, "miss_seconds": 1.4},
    }[follow_mode]
    started_at = time.time()
    run_meta = {
        "task_id": task_id,
        "started_at": started_at,
        "input_video": str(Path(video_path).resolve()),
        "video_meta": {
            "fps": fps,
            "width": width,
            "height": height,
            "total_frames": total_frames,
            "duration_sec": round(total_frames / max(fps, 1), 3),
            "original_name": task.get("original_name"),
        },
        "params": {
            "aspect": aspect,
            "zoom": zoom,
            "zoom_mode": zoom_mode,
            "smooth": smooth,
            "model_size": model_size,
            "follow_mode": follow_mode,
            "lost_mode": lost_mode,
            "process_mode": process_mode,
        },
        "reference_roi": task.get("reference_roi"),
        "reference_time": task.get("reference_time"),
        "manual_anchors": task.get("manual_anchors", {}),
        "analyze_params": task.get("last_analyze_params"),
        "keyframes": task.get("keyframe_results", []),
    }

    ratio = aspect_to_ratio(aspect)
    # 计算输出分辨率（保持合理高度）
    out_h = height
    out_w = int(out_h * ratio[0] / ratio[1])
    if out_w > width:
        out_w = width
        out_h = int(out_w * ratio[1] / ratio[0])
    # 确保偶数
    out_w = out_w - (out_w % 2)
    out_h = out_h - (out_h % 2)

    input_base = sanitize_upload_basename(Path(task.get("original_name", Path(video_path).name)).stem) or "output"
    out_final_name = resolve_output_video_filename(input_base, ext=".mp4", suffix="_follow")
    out_path_tmp = OUTPUT_DIR / f"{task_id}_tmp.mp4"
    out_path_final = OUTPUT_DIR / out_final_name

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path_tmp), fourcc, fps, (out_w, out_h))

    model = get_model(model_size) if HAS_YOLO else None
    cap = cv2.VideoCapture(video_path)

    # ── 第一遍：检测/跟踪人物位置 ───────────────────────────────────
    set_stage_progress("detect", 0.0, "检测并追踪人物位置...")
    all_detections = {}  # frame_idx -> (cx, cy, bw, bh)
    manual_anchors = task.get("manual_anchors", {})
    frame_diag = (width ** 2 + height ** 2) ** 0.5
    max_jump = frame_diag * follow_cfg["jump_ratio"]
    detection_source = "none"

    if model and process_mode == "fast":
        # 快速模式：仅关键帧锚点 + 插值
        set_stage_progress("detect", 0.08, "准备关键帧锚点...")
        seeded = {int(k): tuple(v) for k, v in task.get("detections", {}).items()}
        for k, anchor in manual_anchors.items():
            seeded[int(k)] = (
                float(anchor["cx"]),
                float(anchor["cy"]),
                float(anchor.get("bw", width * 0.2)),
                float(anchor.get("bh", height * 0.35)),
            )

        if len(seeded) < 2:
            set_stage_progress("detect", 0.15, "关键帧偏少，补充抽帧检测中...")
            sparse = _sparse_detect_anchors(
                task,
                model,
                step_frames=max(1, int(fps * 2.0)),
                follow_cfg=follow_cfg,
                on_progress=lambda done, total: set_stage_progress(
                    "detect", 0.15 + 0.8 * (done / max(1, total))
                ),
            )
            seeded.update(sparse)

        if not seeded:
            seeded[0] = (width / 2, height / 2, width * 0.2, height * 0.35)
        all_detections = seeded
        detection_source = "keyframe_interpolation"
        set_stage_progress("detect", 1.0)

    elif model:
        # ── 初始化追踪目标位置 ─────────────────────────────────────
        ref_roi = task.get("reference_roi")   # (cx, cy, bw, bh) 视频坐标
        # target_cx/cy：当前帧期望人物位置（用于多人歧义消解）
        target_cx = ref_roi[0] if ref_roi else None
        target_cy = ref_roi[1] if ref_roi else None
        target_bw = ref_roi[2] if ref_roi else width * 0.2
        target_bh = ref_roi[3] if ref_roi else height * 0.35
        target_hist = compute_reference_hist(task)

        recent = deque(maxlen=16)
        miss_streak = 0
        MAX_MISS_EXTRAPOLATE = max(1, int(fps * follow_cfg["miss_seconds"]))
        use_tracker = True
        detection_source = "per_frame_tracking"

        fi = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            active_anchor = resolve_manual_anchor(fi, manual_anchors)
            force_anchor_now = bool(active_anchor and active_anchor["frame_idx"] == fi)
            best_hist = None
            best_score = 0.0

            if force_anchor_now:
                best_box = (
                    float(active_anchor["cx"]),
                    float(active_anchor["cy"]),
                    max(2.0, float(active_anchor.get("bw", target_bw))),
                    max(2.0, float(active_anchor.get("bh", target_bh))),
                )
                best_hist = extract_color_hist_from_candidate(frame, best_box)
                best_score = 1.0
            else:
                candidates = []
                if use_tracker:
                    try:
                        results = model.track(
                            frame, classes=[0], persist=True,
                            verbose=False, device=DEVICE,
                            conf=0.1, imgsz=1280,
                        )
                        # 收集本帧所有候选检测
                        for r in results:
                            if r.boxes is None:
                                continue
                            for box in r.boxes:
                                x1, y1, x2, y2 = box.xyxy[0].tolist()
                                c = float(box.conf[0])
                                candidates.append((
                                    (x1 + x2) / 2,
                                    (y1 + y2) / 2,
                                    max(2.0, x2 - x1),
                                    max(2.0, y2 - y1),
                                    c,
                                ))
                    except Exception:
                        # 常见于 lap 安装失败：自动降级为逐帧检测，避免任务卡死
                        use_tracker = False
                        task["status_msg"] = "跟踪器不可用，已切换逐帧检测模式..."
                        detection_source = "per_frame_detection"

                if not use_tracker:
                    candidates = detect_person_candidates(frame, model, conf=0.1, imgsz=1280)

                best_box, best_hist, best_score = choose_best_candidate(
                    candidates,
                    target_cx=target_cx,
                    target_cy=target_cy,
                    max_jump=max_jump if target_cx is not None else None,
                    frame=frame,
                    target_bw=target_bw,
                    target_bh=target_bh,
                    target_hist=target_hist,
                    frame_diag=frame_diag,
                )

                # 追踪失败 → CLAHE 单帧检测兜底
                if best_box is None:
                    best_box, best_hist, best_score = detect_person_in_frame(
                        frame, model,
                        conf=0.08, imgsz=1280,
                        target_cx=target_cx, target_cy=target_cy,
                        max_jump=max_jump * 1.2 if target_cx is not None else None,
                        target_bw=target_bw, target_bh=target_bh,
                        target_hist=target_hist, frame_diag=frame_diag,
                    )
                if best_box is None and active_anchor:
                    # 有纠偏锚点作用域时，优先使用锚点中心兜底
                    best_box = (
                        float(active_anchor["cx"]),
                        float(active_anchor["cy"]),
                        max(2.0, float(active_anchor.get("bw", target_bw))),
                        max(2.0, float(active_anchor.get("bh", target_bh))),
                    )
                    best_hist = extract_color_hist_from_candidate(frame, best_box)
                    best_score = 0.9

            if best_box:
                all_detections[fi] = best_box
                recent.append((fi, best_box[0], best_box[1], best_box[2], best_box[3]))
                target_cx, target_cy = best_box[0], best_box[1]
                target_bw, target_bh = best_box[2], best_box[3]
                if best_hist is not None and best_score >= 0.42:
                    target_hist = blend_hist(target_hist, best_hist, alpha=0.1)
                miss_streak = 0
            else:
                miss_streak += 1
                # 速度预测：用近期检测的平均速度外推
                if len(recent) >= 2 and miss_streak <= MAX_MISS_EXTRAPOLATE:
                    dt = recent[-1][0] - recent[0][0]
                    if dt > 0:
                        vx = (recent[-1][1] - recent[0][1]) / dt
                        vy = (recent[-1][2] - recent[0][2]) / dt
                        # 速度衰减：越来越不确定就越向上一帧位置收敛
                        decay = max(0.0, 1.0 - miss_streak / MAX_MISS_EXTRAPOLATE)
                        pred_cx = recent[-1][1] + vx * miss_streak * decay
                        pred_cy = recent[-1][2] + vy * miss_streak * decay
                        # clamp 到画面内
                        pred_cx = max(0, min(width, pred_cx))
                        pred_cy = max(0, min(height, pred_cy))
                        all_detections[fi] = (pred_cx, pred_cy, recent[-1][3], recent[-1][4])
                elif recent:
                    # 超过外推限制：保持最后位置或回中
                    if lost_mode == "center":
                        all_detections[fi] = (width / 2, height / 2, recent[-1][3], recent[-1][4])
                    else:
                        all_detections[fi] = (recent[-1][1], recent[-1][2], recent[-1][3], recent[-1][4])
                else:
                    all_detections[fi] = (width / 2, height / 2, width * 0.2, height * 0.35)

            fi += 1
            if fi % 25 == 0:
                set_stage_progress("detect", fi / max(1, total_frames))

    cap.release()
    set_stage_progress("detect", 1.0)
    run_meta["detection_source"] = detection_source

    # ── 平滑摄像机路径 ─────────────────────────────────────────────
    set_stage_progress("smooth", 0.0, "平滑摄像机路径...")
    sorted_frames = sorted(all_detections.keys())
    if not sorted_frames:
        # 没有检测到任何人物，使用画面中心
        cx_list = [width / 2] * total_frames
        cy_list = [height / 2] * total_frames
        bh_list = [height * 0.35] * total_frames
    else:
        # 对缺失帧做线性插值
        indices = np.arange(total_frames)
        cx_interp = np.interp(indices, sorted_frames, [all_detections[fi][0] for fi in sorted_frames])
        cy_interp = np.interp(indices, sorted_frames, [all_detections[fi][1] for fi in sorted_frames])
        bh_interp = np.interp(indices, sorted_frames, [all_detections[fi][3] for fi in sorted_frames])

        # 高斯平滑
        sigma = max(1, smooth * fps / 30 * follow_cfg["sigma_mul"])
        if HAS_SCIPY:
            from scipy.ndimage import gaussian_filter1d
            cx_list = gaussian_filter1d(cx_interp, sigma=sigma)
            cy_list = gaussian_filter1d(cy_interp, sigma=sigma)
            bh_list = gaussian_filter1d(bh_interp, sigma=max(1, sigma * 0.65))
        else:
            cx_list = cx_interp
            cy_list = cy_interp
            bh_list = bh_interp
        bh_list = np.clip(bh_list, height * 0.12, height * 0.95)
    set_stage_progress("smooth", 1.0)
    run_meta["anchor_frame_count"] = len(sorted_frames)
    run_meta["smoothing_sigma"] = float(max(1, smooth * fps / 30 * follow_cfg["sigma_mul"]))

    # ── 第二遍：按平滑路径裁剪写出 ────────────────────────────────
    set_stage_progress("render", 0.0, "生成输出视频...")
    cap2 = cv2.VideoCapture(video_path)
    fi = 0
    while True:
        ret, frame = cap2.read()
        if not ret:
            break

        cx = cx_list[fi] if fi < len(cx_list) else width / 2
        cy = cy_list[fi] if fi < len(cy_list) else height / 2
        subject_h = bh_list[fi] if fi < len(bh_list) else height * 0.35
        x1, y1, x2, y2 = compute_crop_rect(
            cx, cy, width, height, ratio, zoom, subject_h=subject_h, zoom_mode=zoom_mode
        )
        cropped = frame[y1:y2, x1:x2]
        resized = cv2.resize(cropped, (out_w, out_h))
        writer.write(resized)

        fi += 1
        if fi % 25 == 0:
            set_stage_progress("render", fi / max(1, total_frames))

    cap2.release()
    writer.release()
    set_stage_progress("render", 1.0)

    # ── 用 ffmpeg 混入原始音频（强制保音，不再静默降级）───────────
    set_stage_progress("audio", 0.1, "合并原始音频...")
    src_has_audio = has_audio_stream(video_path)
    merged_ok, merge_detail = merge_original_audio(out_path_tmp, video_path, out_path_final)
    if merged_ok:
        out_path_tmp.unlink(missing_ok=True)
        out_has_audio = has_audio_stream(out_path_final)
        run_meta["audio_merge"] = {
            "source_has_audio": src_has_audio,
            "output_has_audio": out_has_audio,
            "strategy": merge_detail,
        }
        if src_has_audio is True and out_has_audio is not True:
            raise RuntimeError("原视频有音轨，但输出视频未检测到音轨。")
    else:
        run_meta["audio_merge"] = {
            "source_has_audio": src_has_audio,
            "output_has_audio": False,
            "strategy": "failed",
            "detail": merge_detail,
        }
        if src_has_audio is False:
            # 原视频本身无音轨，允许输出无声视频
            out_path_tmp.rename(out_path_final)
        else:
            # 原视频有音轨（或无法确认）时，不允许静默输出无声结果
            raise RuntimeError(f"音频合并失败：{merge_detail}")
    set_stage_progress("audio", 1.0)

    task["status"] = "done"
    task["progress"] = 100
    task["output_path"] = str(out_path_final.resolve())
    task["output_name"] = out_path_final.name
    run_meta["output_video"] = task["output_path"]
    run_meta["output_name"] = out_path_final.name
    run_meta["output_resolution"] = {"width": out_w, "height": out_h}
    run_meta["finished_at"] = time.time()
    run_meta["elapsed_sec"] = round(run_meta["finished_at"] - started_at, 3)
    run_meta["status"] = "done"
    run_name = resolve_output_run_filename(input_base)
    run_meta_path = _write_run_meta(task_id, run_meta, run_filename=run_name)
    task["run_log_path"] = str(run_meta_path.resolve())
    task["status_msg"] = "处理完成！"


@app.route("/api/progress/<task_id>")
def get_progress(task_id):
    """Server-Sent Events 推送处理进度"""
    def generate():
        while True:
            task = tasks.get(task_id, {})
            data = {
                "status": task.get("status", "unknown"),
                "progress": task.get("progress", 0),
                "status_msg": task.get("status_msg", ""),
                "output_path": task.get("output_path"),
                "run_log_path": task.get("run_log_path"),
            }
            yield f"data: {json.dumps(data)}\n\n"
            if task.get("status") in ("done", "error"):
                break
            time.sleep(0.8)

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/api/download/<task_id>")
def download_result(task_id):
    """下载处理完成的视频"""
    task = tasks.get(task_id)
    if not task or not task.get("output_path"):
        return jsonify({"error": "视频尚未处理完成"}), 404
    out_path = task["output_path"]
    if not Path(out_path).exists():
        return jsonify({"error": "输出文件不存在"}), 404
    download_name = Path(out_path).name
    return send_file(out_path, as_attachment=True,
                     download_name=download_name)


@app.route("/api/view/<task_id>")
def view_result(task_id):
    """浏览器直接预览处理完成视频（不下载）。"""
    task = tasks.get(task_id)
    if not task or not task.get("output_path"):
        return jsonify({"error": "视频尚未处理完成"}), 404
    out_path = Path(task["output_path"])
    if not out_path.exists():
        return jsonify({"error": "输出文件不存在"}), 404
    return send_file(str(out_path), as_attachment=False)


@app.route("/api/open_output", methods=["POST"])
def open_output():
    """在本机打开输出文件或所在目录。"""
    data = request.json or {}
    path_str = data.get("path")
    open_type = data.get("type", "file")   # file | folder
    if not path_str:
        return jsonify({"error": "缺少 path"}), 400

    target = Path(path_str).resolve()
    output_root = OUTPUT_DIR.resolve()
    try:
        target.relative_to(output_root)
    except Exception:
        return jsonify({"error": "仅允许打开 output 目录下文件"}), 403

    if open_type == "folder":
        target = target.parent
    if not target.exists():
        return jsonify({"error": "目标不存在"}), 404

    if sys.platform.startswith("darwin"):
        cmd = ["open", str(target)]
    elif sys.platform.startswith("win"):
        cmd = ["explorer", str(target)]
    else:
        cmd = ["xdg-open", str(target)]

    try:
        subprocess.Popen(cmd)
        return jsonify({"ok": True, "opened": str(target)})
    except Exception as e:
        return jsonify({"error": f"打开失败: {e}"}), 500


@app.route("/api/status")
def system_status():
    """返回系统环境信息"""
    return jsonify({
        "has_yolo": HAS_YOLO,
        "has_scipy": HAS_SCIPY,
        "has_torch": HAS_TORCH,
        "device": DEVICE,
    })


# ── 启动 ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import webbrowser
    print("\n🧗 攀岩视频智能跟随剪辑 启动中...")
    print(f"   加速设备: {DEVICE}")
    print(f"   YOLO 可用: {HAS_YOLO}")
    print("   打开浏览器: http://localhost:5001\n")
    webbrowser.open("http://localhost:5001")
    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)
