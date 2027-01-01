# Phase 10 深圳 MYJ 2020-07 WRF 嵌套、反馈与物理配置只读审计输出

- 分支：`experiment/phase10-nesting-metadata`
- 基线：`fef3e08`
- 报告：`docs/phase10/nesting_metadata_report.md`
- 结论：主线 837 个文件、28 个“域 × 段”组的文件覆盖齐全，非日期配置按域按段唯一；
  d01–d04 的嵌套链、DX、父子起点和格点网格内部一致。B2 的 25 个 paired d04 与 25 个
  LES 文件时次齐全；LES START_DATE 有 00:00→14:00 的头字段变化，不能据此判断重启。
  没有主线 MYJ 的 namelist，两个 B2 候选只能算不完整的旁证。`FEEDBACK=1` 只是开关值，
  没有实际回传、因果或信息泄漏结论。

## 文件

| 文件 | 数据行 | 内容 |
|---|---:|---|
| `nesting_metadata_file_headers.csv` | 887 | 每个文件一行的头属性与派生的域/时段 |
| `nesting_metadata_field_summary.csv` | 930 | 30 组 × 31 字段：出现数、唯一值、唯一性 |
| `nesting_metadata_coverage.csv` | 30 | 主线 28 个域段组 + B2 2 个来源的文件层覆盖 |
| `nesting_metadata_domain_segment_config.csv` | 30 | 每域段去重后的公共配置（30 组） |
| `nesting_metadata_b2_dates.csv` | 50 | B2 25 时次 × 2 来源的时间属性 |
| `nesting_metadata_b2_field_summary.csv` | 62 | B2 2 来源 × 31 字段的唯一性摘要 |
| `nesting_metadata_namelist_comparison.csv` | 115 | 候选 namelist 与头字段的逐行比较（含 status） |
| `nesting_metadata_summary.json` | — | counts、22 项 checks、B2 摘要、4 个 anomalies、限制 |

这些是脱敏元数据聚合表，不含原始场、预测、分数、服务器路径、日志或凭据。覆盖按
第 32 轮七段定义推导，d01–d03 是每日文件（24 记录）、d04 是逐时文件；这是文件层核对，
不重做逐时 Times 审计。

复现：设 `MAIN_ROOT`（主线四域 wrfout 根目录）、`AUX_ROOT`（含 `les_20200730` 的
`les_20200730` 目录）、`TC_DIR`（第 32 轮 time_continuity 输出目录）和 `NEST_OUT`
（不存在的新输出目录），必要时设 `NAMELIST_DIR`（候选 namelist 所在目录，默认
`AUX_ROOT`），然后从仓库根运行 `bash commands.sh`。
