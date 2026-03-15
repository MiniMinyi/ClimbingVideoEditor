# ClimbingVideoEditor — 项目现状总结（2026-03）

## 1. 项目定位

本项目是一个本地运行的攀岩视频智能剪辑工具，目标是把固定机位拍摄的难度攀岩视频，自动生成“跟随人物”的成片。

当前已实现从上传、命名、分析预览、人工纠偏、全量处理、音频保留、结果下载到历史管理的一整套流程。

---

## 2. 技术架构

- 后端：Flask（`smart_follow.py`）
- 视觉检测：YOLOv8（ultralytics）
- 视频处理：OpenCV（裁剪与写帧）+ ffmpeg（音频合并）
- 前端：原生 HTML/CSS/JS（`templates/index.html` + `static/app.js`）
- 进度通道：SSE（`/api/progress/<task_id>`）

---

## 3. 目录结构

```text
ClimbingVideoEditor/
├── smart_follow.py
├── requirements.txt
├── start.sh
├── templates/
│   └── index.html
├── static/
│   └── app.js
├── uploads/            # 上传视频 + 元数据 json
├── output/             # 成片 + run.json
└── scripts/            # 辅助脚本（如旧命名迁移）
```

---

## 4. 核心能力（当前版本）

### 4.1 上传与命名

- 支持拖拽/点击上传（mp4/mov/avi/mkv/m4v）。
- 支持上传前后重命名（含“确认名称/修改”锁定机制）。
- 命名生成器支持点选：
  - 日期
  - 岩馆（可新增）
  - 难度（可新增）
  - 颜色（可新增）
- 规则：`YYYYMMDD_gym_grade_color`
  - 难度中的 `.` 自动转 `p`（如 `5.10a -> 5p10a`）。
- 新增岩馆时可选填中文名，保存后可复用。
- 岩馆中英文映射持久化：
  - `infinite -> 无界攀岩`
  - `shenzhen_lightening -> 深圳闪电`
  - `shenzhen_banana -> 深圳香蕉`
- 拍摄日期自动探测（`ffprobe`），上传后会自动回填命名器日期。

### 4.2 历史上传

- 启动后自动扫描 `uploads/`。
- 旧文件可自动补元数据。
- 支持历史重命名（同步改 uploads + output 关联文件）。
- 支持历史删除。
- 历史区当前 UI：
  - 按拍摄日期分组（缺失归入“未知日期”组）。
  - 每行展示两个日期分组（两列）。
  - 分组可折叠。
  - 卡片显示 gym/grade 标签（有中文则优先中文）。
  - 右下角红色“最新上传”标签（仅 1 个）。
  - 左下角绿色圆形对钩（已有成片时显示）。

### 4.3 目标跟随分析与纠偏

- 支持参考帧框选目标人物（ROI）。
- 支持关键帧分析与实时裁剪预览。
- 支持纠偏弹窗：
  - 选择候选框或手动画框
  - 可选作用范围（单帧/到下个纠偏点/到结尾）
- 纠偏后可刷新关键帧预览。

### 4.4 全量处理与成片输出

- 支持两种处理模式：
  - `fast`：关键帧检测 + 插值
  - `quality`：逐帧跟踪
- 跟随策略支持参数化：
  - 输出比例、缩放、缩放策略、平滑、跟随模式、丢失策略、模型尺寸
- 完整进度（百分比 + 剩余时间）通过 SSE 更新。
- 保留原视频音频：
  - 先复制视频 + AAC 音频
  - 失败时回退重编码策略
- 结果输出到 `output/`：
  - `*_follow.mp4`
  - `*_run.json`

---

## 5. 关键接口（当前）

- `POST /api/upload`：上传并创建 task，返回视频信息与 `capture_date`
- `GET /api/uploads`：历史列表（含 `thumb_b64`、`capture_date`、`has_output`）
- `POST /api/select_upload`：选择历史视频创建新会话 task
- `POST /api/rename_upload`：当前会话重命名
- `POST /api/rename_history_upload`：历史项重命名（联动 output）
- `POST /api/delete_upload`：删除上传记录
- `POST /api/get_frame`：获取指定时间帧
- `POST /api/set_reference`：设置参考目标 ROI
- `POST /api/analyze`：关键帧检测与预览数据
- `POST /api/correction_candidates`：获取纠偏候选
- `POST /api/set_anchor`：保存/清除纠偏锚点
- `POST /api/preview_frame`：单帧裁剪预览
- `POST /api/process`：启动全量处理
- `GET /api/progress/<task_id>`：SSE 进度流
- `GET /api/download/<task_id>`：下载成片
- `GET /api/view/<task_id>`：直接查看成片
- `GET /api/status`：状态检查

---

## 6. 关键数据与状态

### 6.1 uploads 元数据（简化）

```json
{
  "task_id": "xxxx",
  "video_file": "xxx.mov",
  "original_name": "xxx.mov",
  "fps": 30.0,
  "duration": 120.5,
  "width": 1080,
  "height": 1920,
  "upload_time": 1710000000.0,
  "capture_date": "2026-03-01"
}
```

### 6.2 前端本地存储（主要）

- `last_process_config_v1`：上次处理参数（下次启动自动恢复）
- `naming_custom_gyms`：自定义岩馆英文 key
- `naming_gym_labels`：岩馆中文映射
- `naming_custom_grades`：自定义难度
- `naming_custom_colors`：自定义颜色

---

## 7. 运行与依赖说明

### 7.1 启动

```bash
bash start.sh
```

### 7.2 关键依赖

- `ultralytics`（YOLO）
- `opencv-python`
- `scipy`（可选，用于更平滑）
- `ffmpeg` / `ffprobe`（音频合并 + 拍摄日期探测）

### 7.3 常见问题

- 缺少 `ffmpeg`：会导致“音频合并失败”。
- 缺少 `ffprobe`：拍摄日期无法自动探测（功能降级但不阻塞处理）。
- `lap` 安装异常：跟踪器可能降级到逐帧检测。

---

## 8. 最近迭代重点（摘要）

- 引入颜色特征参与目标判定，降低多人相邻误识别。
- 增加关键帧纠偏完整工作流。
- 输出文件/参数文件命名和重命名联动完善。
- 历史上传支持统一重命名（uploads + output）。
- 历史上传 UI 进化为按拍摄日期分组的卡片系统，并支持“最新上传”和“已完成”视觉标记。
- 岩馆中英文映射体系上线，可持续扩展。

---

## 9. 下一步建议

- 在历史卡片中显示“拍摄日期 + 上传日期”双时间 tooltip，减少语义歧义。
- 为 `has_output` 增加更精确的关联索引（目前主要依赖 run.json input_video 名称匹配）。
- 为历史分组折叠状态增加持久化。
- 增加批量处理与任务队列管理。
