# ClimbingVideoEditor — 项目现状总结（2026-03）

## 1. 项目定位

本项目是一个本地运行的攀岩视频智能剪辑工具，目标是把固定机位拍摄的难度攀岩视频，自动生成“跟随人物”的成片。

当前已实现从上传、命名、分析预览、人工纠偏、全量处理、音频保留、结果下载到历史管理的一整套流程。

---

## 2. 技术架构

- 后端：Flask（`smart_follow.py`）
- 视觉检测：YOLOv8（ultralytics）
- 视频处理：OpenCV（裁剪与写帧）+ ffmpeg（音频合并）
- 前端：原生 HTML/CSS/JS（`templates/*.html` + `static/app.js` + `static/multi_tool.js`）
- 进度通道：SSE（`/api/progress/<task_id>`）

---

## 3. 目录结构

```text
ClimbingVideoEditor/
├── smart_follow.py
├── requirements.txt
├── start.sh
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
├── uploads/            # 上传视频 + 元数据 json
│   └── MODULE.md
├── output/             # 成片 + run.json
│   └── MODULE.md
├── temp/               # 多功能剪辑阶段性输出
│   └── MODULE.md
├── scripts/            # 辅助脚本（如旧命名迁移）
│   ├── MODULE.md
│   └── migrate_legacy_naming_once.py
└── docs/
    ├── MODULE.md
    └── images/
```

- 每个核心目录提供 `MODULE.md`（职责、关键文件、改动入口、注意事项）。

---

## 4. 核心能力（当前版本）

### 4.0 页面入口与导航

- 新增主页（Landing）：`/`
- 智能跟随页面：`/smart-follow`
- 多功能剪辑页面（当前为骨架布局）：`/multi-tool`
- 两个功能页均提供：
  - 返回主页按钮
  - 直达另一功能页按钮

### 4.05 多功能剪辑（阶段一）

- 视频选择：
  - 已智能剪辑视频（读取 `output/`）
  - 已上传视频（读取 `uploads/`）
  - 其他已上传视频（上传列表分段展示）
  - 新视频上传（复用上传接口）
- 已上传视频支持重命名。
- 马赛克工作流：
  - 播放器时间轴定位
  - 时间轴仅展示“检测到明显正脸”的缩略图（用于快速定位路人脸）
  - 可画多个区域
  - 单次圈选后在框旁弹出悬浮按钮：确认 / 取消 / 修改
  - 可选马赛克大小（小/中/大示意）
  - 片段开始/结束确认
  - 单视频支持多段马赛克
  - 已添加片段可编辑与删除
  - 预览播放器支持倍速
  - 先“完成所有马赛克生成”，再触发渲染
- 渲染输出：
  - 当前阶段输出到 `temp/`
  - 后续将接入加速剪辑、字幕配音后再定义最终合成输出策略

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
  - 新增可折叠「已完成剪辑」tab：
    - 与「历史上传」拆分为独立区域（非内嵌）
    - 两个区域均支持顶层折叠
    - 数据源为 `output/*_run.json` + 对应成片
    - 按拍摄日期分组展示
    - 卡片增加剪辑参数行：跟随缩放比例 + 摄像机平滑程度
    - 点击卡片弹出并排双播放器（原视频 vs 已完成剪辑）
    - 弹窗底部联动控制条可统一控制：播放/暂停、播放进度、静音/有声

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
- `GET /api/completed_clips`：已完成剪辑列表（含 `thumb_b64`、`capture_date`、`zoom`、`smooth`）
- `GET /api/video_file?scope=upload|output&name=...`：按文件名读取视频（用于对比播放器）
- `GET /api/video_preview_file?scope=upload|output&name=...`：对比弹窗播放源（output 自动转 H.264 缓存，避免 mp4v 黑屏）
- `POST /api/multi/render_mosaic`：多功能剪辑阶段一马赛克渲染（输出到 `temp/`）
- `GET /api/multi/temp_file?name=...`：读取 `temp/` 渲染结果
- `POST /api/multi/open_temp_location`：在系统文件管理器中定位 `temp/` 输出文件
- `GET /api/multi/timeline_scan?scope=...&name=...`：返回时间轴缩略图与正脸标识点
- `GET /api/multi/auto_suggest_passers?scope=...&name=...&sensitivity=conservative|standard|aggressive&debug=1`：自动推荐路人经过片段（马赛克范围+时长），返回三档预计耗时；`debug=1` 时额外返回逐步统计日志（排查识别失败）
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
- 多功能剪辑（马赛克）交互重构为「左侧播放器 + 右侧工具栏」：
  - 主流程按钮图标化并带 hover 提示（添加、确认开始、确认结束、完成生成）。
  - 按钮基于状态自动启用/禁用（例如：无圈选不可确认开始，未确认开始不可确认结束）。
  - 拖框后在工具栏出现确认/取消/修改，处理后自动隐藏。
  - 工具栏集成马赛克大小选择与已添加片段数统计。
- 增加“自动推荐路人马赛克”：
  - 针对固定机位视频，基于前景运动轨迹识别“经过镜头前”的路人。
  - 自动给出推荐马赛克区域与起止时长，支持“一键确认推荐”加入片段。
  - 支持灵敏度三档（保守/标准/激进），并显示每档预计耗时。
  - 马赛克默认大小改为“大”。

---

## 9. 下一步建议

- 在历史卡片中显示“拍摄日期 + 上传日期”双时间 tooltip，减少语义歧义。
- 为 `has_output` 增加更精确的关联索引（目前主要依赖 run.json input_video 名称匹配）。
- 为历史分组折叠状态增加持久化。
- 增加批量处理与任务队列管理。
