# scripts Module

## Responsibility
存放辅助工具脚本（迁移、维护、一次性修复）。

## Key Files
- `migrate_legacy_naming_once.py`：历史命名迁移（一次性执行）

## Typical Changes
- 数据迁移脚本
- 批处理修复脚本

## Caution
- 脚本通常直接修改本地文件，执行前确认目录范围。
- 推荐保持幂等（可重复执行）。
