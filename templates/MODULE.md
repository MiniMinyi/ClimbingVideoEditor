# templates Module

## Responsibility
维护 Flask 页面模板与页面结构。

## Key Files
- `home.html`：主页（两个功能入口）
- `smart_follow.html`：智能跟随主界面
- `multi_tool.html`：多功能剪辑页面（当前含视频选择 + 马赛克阶段一）
- `index.html`：历史模板（当前主路由已迁移）

## Typical Changes
- 新增/调整页面布局
- 增加弹窗结构、按钮、导航链接
- 维持与项目统一暗色风格

## Coupling
- 与 `static/app.js`、`static/multi_tool.js` 的 DOM id 强耦合
- 路由由 `smart_follow.py` 负责渲染

## Caution
- 修改 id/class 前先确认 JS 中是否被引用。
