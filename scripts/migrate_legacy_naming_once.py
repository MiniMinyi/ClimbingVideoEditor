#!/usr/bin/env python3
"""
启动时一次性迁移旧命名：
1) uploads: 元数据 json 文件名与视频文件名保持一致（<video_stem>.json）
2) output: 输出视频统一为 <input_stem>_follow.mp4
3) output: run 文件统一为 <input_stem>_run.json，并同步 output_video/output_name

脚本通过 marker 文件保证只执行一次。
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "output"
MARKER = OUTPUT_DIR / ".legacy_naming_migration_v1.done"


def sanitize_upload_basename(name: str) -> str:
    raw = str(name or "").strip()
    if not raw:
        return ""
    cleaned = re.sub(r"[\\/:*?\"<>|]+", "_", raw)
    cleaned = cleaned.replace("\x00", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned[:80].strip()


def unique_name(root: Path, candidate: str, exclude: Path | None = None) -> str:
    exclude_resolved = exclude.resolve() if exclude else None
    path = root / candidate
    if not path.exists():
        return candidate
    if exclude_resolved and path.resolve() == exclude_resolved:
        return candidate

    stem = path.stem
    suffix = path.suffix
    idx = 1
    while True:
        cand = f"{stem}_{idx}{suffix}"
        cpath = root / cand
        if not cpath.exists():
            return cand
        if exclude_resolved and cpath.resolve() == exclude_resolved:
            return cand
        idx += 1


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def migrate_upload_meta_names() -> int:
    changed = 0
    if not UPLOAD_DIR.exists():
        return changed

    for meta_file in sorted(UPLOAD_DIR.glob("*.json")):
        meta = read_json(meta_file)
        if not isinstance(meta, dict):
            continue

        video_file = str(meta.get("video_file", "")).strip()
        if not video_file:
            continue
        video_path = UPLOAD_DIR / video_file
        if not video_path.exists():
            continue

        # 同步内容字段
        if meta.get("original_name") != video_file:
            meta["original_name"] = video_file
            changed += 1

        target_name = unique_name(
            UPLOAD_DIR,
            f"{sanitize_upload_basename(video_path.stem) or 'video'}.json",
            exclude=meta_file,
        )
        target_path = (UPLOAD_DIR / target_name).resolve()

        if target_path != meta_file.resolve():
            meta_file.rename(target_path)
            meta_file = target_path
            changed += 1

        meta_file.write_text(json.dumps(meta, ensure_ascii=False))

    return changed


def _guess_output_video_path(run_file: Path, run_meta: dict) -> Path | None:
    output_video = str(run_meta.get("output_video", "")).strip()
    if output_video:
        op = Path(output_video)
        if not op.is_absolute():
            op = OUTPUT_DIR / op
        if op.exists():
            return op.resolve()

    # 兜底猜测旧命名
    base = run_file.stem
    if base.endswith("_run"):
        prefix = base[:-4]
        guess1 = OUTPUT_DIR / f"{prefix}.mp4"
        guess2 = OUTPUT_DIR / f"{prefix}_result.mp4"
        if guess1.exists():
            return guess1.resolve()
        if guess2.exists():
            return guess2.resolve()
    return None


def migrate_output_names() -> int:
    changed = 0
    if not OUTPUT_DIR.exists():
        return changed

    for run_file in sorted(OUTPUT_DIR.glob("*_run*.json")):
        run_meta = read_json(run_file)
        if not isinstance(run_meta, dict):
            continue

        input_video = str(run_meta.get("input_video", "")).strip()
        if not input_video:
            continue
        input_name = Path(input_video).name
        input_stem = sanitize_upload_basename(Path(input_name).stem) or "output"

        output_path = _guess_output_video_path(run_file, run_meta)
        new_output_path = None
        if output_path and output_path.exists():
            ext = output_path.suffix.lower() or ".mp4"
            desired = unique_name(
                OUTPUT_DIR,
                f"{input_stem}_follow{ext}",
                exclude=output_path,
            )
            target_video = (OUTPUT_DIR / desired).resolve()
            if target_video != output_path.resolve():
                output_path.rename(target_video)
                changed += 1
            new_output_path = target_video

        desired_run = unique_name(
            OUTPUT_DIR,
            f"{input_stem}_run.json",
            exclude=run_file,
        )
        target_run = (OUTPUT_DIR / desired_run).resolve()
        if target_run != run_file.resolve():
            run_file.rename(target_run)
            run_file = target_run
            changed += 1

        run_meta["input_video"] = str((BASE_DIR / "uploads" / input_name).resolve())
        if isinstance(run_meta.get("video_meta"), dict):
            run_meta["video_meta"]["original_name"] = input_name
        if new_output_path:
            run_meta["output_video"] = str(new_output_path.resolve())
            run_meta["output_name"] = new_output_path.name

        run_file.write_text(json.dumps(run_meta, ensure_ascii=False, indent=2))

    return changed


def main() -> int:
    if MARKER.exists():
        print(f"[migrate] 已执行过，跳过。marker={MARKER.name}")
        return 0

    upload_changed = migrate_upload_meta_names()
    output_changed = migrate_output_names()
    summary = {
        "version": 1,
        "ran_at": time.time(),
        "upload_changed": upload_changed,
        "output_changed": output_changed,
    }
    MARKER.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[migrate] 完成。uploads变更={upload_changed}, output变更={output_changed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
