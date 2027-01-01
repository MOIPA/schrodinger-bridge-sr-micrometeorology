# Phase 10 主线 MYJ 2020-07 WRF 时间连续性只读审计输出

- 分支：`experiment/phase10-time-continuity`
- 基线：`c0ce71c`
- 报告：`docs/phase10/time_continuity_report.md`
- 结论：d01/d02 各 744 整点、d04 逐时选择帧 744（10 min 全帧 4464），缺 0、重 0、
  额外 0。6 个整点有时钟回拨且同步 `SIMULATION_START_DATE` 改写；均按“无法判断
  （起报改变或续算）”记录，未宣称为重启。`START_DATE` 共变 11 次，不能单独用作判据。

## 文件

| 文件 | 行数 | 内容 |
|---|---:|---|
| `time_continuity_hourly.csv` | 744 | 逐小时：各域 Times/ITIMESTEP/XTIME/日期字段、事件标志、segment、test_fold |
| `time_continuity_transitions.csv` | 36 | 3 域 × 12 个有事件整点的前/后值、信号集合、分类 |
| `time_continuity_domains.csv` | 3 | 每域文件数、覆盖、缺重、重启相关属性/文件证据 |
| `time_continuity_segments.csv` | 7 | 由 `SIMULATION_START_DATE` 改变划分的时间连续段 |
| `time_continuity_test_folds.csv` | 4 | 第三轮 test 折的起止、边界与覆盖分段 |
| `time_continuity_summary.json` | — | 汇总、计数、16 条 checks、分段与折表 |

这些是脱敏的时间元数据聚合表，不含原始场、服务器路径、日志或凭据。时间字段按
UTC 原样使用；`ITIMESTEP` 是各嵌套域自身步长，不能跨域作数值等值比较。

复现：设置 `WRF_ROOT`（含 d01/d02/d04 wrfout 的主线归档根目录）、`SPLIT_ROOT`
（含 `fold{1..4}/static/split.json` 或 `fold{1..4}/split.json`）和 `TC_OUT`（一个不存在
的输出目录），然后执行 `bash commands.sh`。脚本只打开时间元数据与第三轮
`split.json`，不读场或分数。
