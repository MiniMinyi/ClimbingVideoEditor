# Module Map

## Scope
仓库级导航索引，帮助快速定位代码入口与改动路径。

## Core Directories
- `templates/`：页面模板（智能跟随页、主页、多功能页）
- `static/`：前端脚本（核心交互逻辑）
- `scripts/`：一次性/辅助脚本
- `uploads/`：原始上传素材与元数据（运行期目录）
- `output/`：处理输出、run 日志、网页预览转码缓存（运行期目录）
- `temp/`：多功能剪辑阶段性渲染输出（运行期目录）
- `docs/`：说明图片与文档资产

## Main Entry
- Backend: `smart_follow.py`
- Start command: `bash start.sh`

## Routing Snapshot
- `/`：主页（功能入口）
- `/smart-follow`：智能跟随剪辑
- `/multi-tool`：多功能剪辑工具（骨架页）

## Notes
- 新增相对完整功能后，需同步更新 `README.md` 与 `reference.md`。
- 完成功能后需执行 `bash start.sh`（先停止旧进程）。
