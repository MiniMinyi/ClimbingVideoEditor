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

- 上传与命名
- 支持拖拽/点击上传：`mp4/mov/avi/mkv/m4v`
- 规则命名：`YYYYMMDD_gym_grade_color`
- 岩馆/难度/颜色支持可扩展

- 历史管理
- 按拍摄日期分组浏览历史视频
- 支持历史重命名与删除
- 已处理视频自动标记完成状态

- 智能跟随
- 参考帧框选目标（ROI）
- 关键帧分析 + 实时预览
- 人工纠偏（候选框/手动画框 + 作用范围）

- 导出与质量
- 两种处理模式：`fast`、`quality`
- 保留原视频音轨（依赖 `ffmpeg/ffprobe`）
- 输出文件：`output/*_follow.mp4`、`output/*_run.json`

## Tech Stack

- Backend: Flask (`smart_follow.py`)
- Detection: YOLOv8 (`ultralytics`)
- Video: OpenCV + ffmpeg
- Frontend: HTML/CSS/JS (`templates/index.html`, `static/app.js`)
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
├── templates/
├── static/
├── uploads/      # 本地素材（建议不入库）
├── output/       # 本地输出（建议不入库）
├── docs/images/  # README 用图（建议入库）
└── scripts/
```

## Privacy Notice

- 本项目默认在本地运行，不依赖云端处理视频内容
- 原始素材可能包含拍摄时间/地理位置元数据（如手机 MOV）
- 建议将 `uploads/`、`output/` 保持在 `.gitignore` 中

## Roadmap

- 批量任务队列
- 历史折叠状态持久化
- 更稳健的 `has_output` 关联索引
- 更多导出比例与模板

## Acknowledgements

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [OpenCV](https://opencv.org/)
- [Flask](https://flask.palletsprojects.com/)
