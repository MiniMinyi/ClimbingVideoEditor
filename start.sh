#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# 攀岩视频智能跟随剪辑 — 一键启动脚本
# 使用方法：在终端运行  bash start.sh
# ─────────────────────────────────────────────────────────────

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo ""
echo "🧗 攀岩视频智能跟随剪辑"
echo "────────────────────────────────────"

# ── 检查 Python ──
if ! command -v python3 &>/dev/null; then
  echo "❌ 未找到 python3，请先安装 Python 3.10+"
  exit 1
fi

PYTHON=$(command -v python3)
echo "✅ Python: $($PYTHON --version)"

# ── 检查/安装依赖 ──
echo ""
echo "📦 检查依赖..."

install_if_missing() {
  local pkg=$1
  local import_name=${2:-$1}
  if ! $PYTHON -c "import $import_name" 2>/dev/null; then
    echo "  安装 $pkg..."
    pip3 install "$pkg" -i https://pypi.tuna.tsinghua.edu.cn/simple
  else
    echo "  ✅ $import_name"
  fi
}

install_if_missing flask
install_if_missing opencv-python-headless cv2
install_if_missing numpy
install_if_missing scipy
install_if_missing ultralytics
install_if_missing torch

# ── 一次性命名迁移 ──
echo ""
echo "🧹 检查历史命名迁移..."
if ! $PYTHON scripts/migrate_legacy_naming_once.py; then
  echo "⚠️ 命名迁移执行失败，已跳过（可稍后手动运行脚本）"
fi

# ── 检查 ffmpeg（用于保留原视频音轨） ──
if ! command -v ffmpeg &>/dev/null || ! command -v ffprobe &>/dev/null; then
  echo ""
  echo "⚠️ 未检测到 ffmpeg/ffprobe，当前版本将无法保留原音轨。"
  echo "   macOS 可执行: brew install ffmpeg"
  echo ""
fi

echo ""
echo "🚀 启动服务器 → http://localhost:5001"
echo "   按 Ctrl+C 停止"
echo "────────────────────────────────────"
echo ""

$PYTHON smart_follow.py
