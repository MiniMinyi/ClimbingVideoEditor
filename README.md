# ClimbingVideoEditor

固定机位拍攀岩时，人物在高点会变小、偏边、难复盘。  
**ClimbingVideoEditor** 用本地视觉检测 + 智能裁剪，把难度攀视频自动做成“跟随人物”的成片。

## Why This Project

- 痛点：固定机位必须拍全线路，导致人物在关键动作时太小
- 方案：检测每一帧攀登者位置，动态生成裁剪窗口
- 结果：主体更突出、动作更清晰、复盘效率更高

## Demo / Screenshots

> 以下截图建议放在仓库中，GitHub 会直接渲染。

### 同一时间点对比（固定机位 vs 智能跟随）

![案例A对比](docs/images/compare_case_a.png)
![案例B对比](docs/images/compare_case_b.jpeg)

### 工作流界面

![上传与命名](docs/images/workflow_upload_naming.png)
![设置追踪目标](docs/images/workflow_set_target.png)
![参数设置面板](docs/images/workflow_params.png)
![实时预览与纠偏](docs/images/workflow_preview_correction.png)

## Features

- 多页面入口
- 新增主页（Landing）统一入口：`/`
- 两个功能页同窗口切换：`/smart-follow`、`/multi-tool`
- 两个功能页均支持返回主页与互相跳转

- 上传与命名
- 支持拖拽/点击上传：`mp4/mov/avi/mkv/m4v`
- 规则命名：`YYYYMMDD_gym_grade_color`
- 岩馆/难度/颜色支持可扩展

- 历史管理
- 按拍摄日期分组浏览历史视频
- 支持历史重命名与删除
- 已处理视频自动标记完成状态
- 历史区新增可折叠「已完成剪辑」tab（读取 `output/`）
- 已完成卡片展示剪辑参数：人物跟随缩放比例、摄像机平滑程度
- 「历史上传 / 已完成剪辑」为独立卡片，可分别折叠
- 点击「已完成剪辑」卡片可弹出双播放器窗口，并排对比原视频与成片
- 对比弹窗会为成片提供浏览器兼容预览流（必要时自动转码并缓存）
- 对比弹窗底部提供联动控制条：统一播放/暂停、统一进度、静音/有声切换

- 智能跟随
- 参考帧框选目标（ROI）
- 关键帧分析 + 实时预览
- 人工纠偏（候选框/手动画框 + 作用范围）

- 多功能剪辑（阶段一）
- 视频选择：已智能剪辑视频、已上传视频、其他已上传视频、新视频上传
- 已上传视频支持重命名
- 马赛克流程：画框（多区域）-> 选择强度 -> 确认开始/结束 -> 多段管理
- 自动推荐路人马赛克：识别“经过镜头前”的路人并推荐范围与时长，支持一键确认
- 自动推荐支持灵敏度三档（保守/标准/激进），并显示各档预计扫描耗时
- 自动推荐支持调试模式：接口追加 `debug=1` 可返回逐步统计日志（用于排查漏检/误检）
- 马赛克片段支持编辑与删除
- 马赛克默认大小调整为“大”
- 仅展示“识别到明显正脸”的时间轴缩略图，支持快速跳转
- 圈选完成后在框旁弹出悬浮操作：确认、取消、修改
- 预览视频支持倍速播放
- 渲染输出：先写入 `temp/`（开发阶段临时目录）
- 渲染完成后支持“一键打开输出文件所在位置”

- 导出与质量
- 两种处理模式：`fast`、`quality`
- 保留原视频音轨（依赖 `ffmpeg/ffprobe`）
- 输出文件：`output/*_follow.mp4`、`output/*_run.json`

## Tech Stack

- Backend: Flask (`smart_follow.py`)
- Detection: YOLOv8 (`ultralytics`)
- Video: OpenCV + ffmpeg
- Frontend: HTML/CSS/JS (`templates/*.html`, `static/app.js`, `static/multi_tool.js`)
- Progress: SSE (`/api/progress/<task_id>`)

## Quick Start

### 1) Requirements

- Python 3.10+
- ffmpeg / ffprobe（推荐，音轨保留与拍摄日期探测会用到）

macOS:

```bash
brew install ffmpeg
```

### 2) One-Command Start

```bash
bash start.sh
```

访问：

```text
http://localhost:5001
```

### 3) Manual Start (Optional)

```bash
pip3 install -r requirements.txt
python3 smart_follow.py
```

## Typical Workflow

1. 上传视频或选择历史视频
2. 设置并确认命名
3. 在参考帧框选追踪目标
4. 执行关键帧分析并预览
5. 必要时做人工纠偏
6. 启动全量处理并下载成片

## Project Structure

```text
ClimbingVideoEditor/
├── smart_follow.py
├── start.sh
├── requirements.txt
├── MODULE.md
├── templates/
│   ├── MODULE.md
│   ├── home.html
│   ├── smart_follow.html
│   └── multi_tool.html
├── static/
│   ├── MODULE.md
│   ├── app.js
│   └── multi_tool.js
├── scripts/
│   ├── MODULE.md
│   └── migrate_legacy_naming_once.py
├── uploads/      # 本地素材（建议不入库）
│   └── MODULE.md
├── output/       # 本地输出（建议不入库）
│   └── MODULE.md
├── temp/         # 多功能剪辑阶段性输出（建议不入库）
│   └── MODULE.md
└── docs/
    ├── MODULE.md
    └── images/
```

## Module Docs

- 每个核心目录均维护 `MODULE.md`，用于快速定位：
- 目录职责
- 关键文件
- 常见改动入口
- 注意事项

## Privacy Notice

- 本项目默认在本地运行，不依赖云端处理视频内容
- 原始素材可能包含拍摄时间/地理位置元数据（如手机 MOV）
- 建议将 `uploads/`、`output/` 保持在 `.gitignore` 中

## Roadmap

- 批量任务队列
- 历史折叠状态持久化
- 更稳健的 `has_output` 关联索引
- 更多导出比例与模板

## Latest UI Notes (2026-03-15)

- 多功能剪辑页的马赛克区升级为「左侧窄播放器 + 右侧工具栏」布局。
- 工具栏集中承载：`添加马赛克`、`确认开始`、`确认结束`、`完成生成`，并按流程状态自动禁用/启用。
- 拖框松开后，`确认 / 取消 / 修改` 会在右侧工具栏出现，处理完成后自动隐藏。
- 工具栏新增马赛克大小选择（小/中/大）和“已添加片段数”实时显示。

## Acknowledgements

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [OpenCV](https://opencv.org/)
- [Flask](https://flask.palletsprojects.com/)
