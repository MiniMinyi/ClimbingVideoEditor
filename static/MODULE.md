# static Module

## Responsibility
维护前端交互逻辑、状态管理与 API 调用。

## Key Files
- `app.js`：单文件前端主逻辑（上传、历史、分析、处理、弹窗、对比控制）
- `multi_tool.js`：多功能剪辑页面逻辑（视频选择、马赛克编辑、渲染到 temp）

## Typical Changes
- 新增按钮事件与交互状态
- 对接后端 API（fetch/SSE）
- 维护弹窗、播放器同步、历史列表渲染

## API Dependencies
- `/api/upload`
- `/api/uploads`
- `/api/completed_clips`
- `/api/video_preview_file`
- `/api/multi/render_mosaic`
- `/api/multi/temp_file`
- `/api/multi/timeline_scan`
- 以及处理链路相关接口

## Caution
- 同步交互（如双播放器）需避免事件递归触发。
- 任何 DOM id 变更需同步模板。
