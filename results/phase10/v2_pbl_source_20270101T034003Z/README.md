# Phase 10 v2 `weather_hourly` PBLH/HFX 源链核查输出

- 分支：`experiment/phase10-v2-pbl-source`，基线 `9f84fef`。
- 报告：`docs/phase10/v2_pbl_source_report.md`。
- 结论：12 个 UTC 时次 × d01/d02 共 24 行的 `PBLH`、`HFX` 归档值与独立从
  WRF → `c_*` → 四点权重 → 11 880 个有效格点取 `nanmedian` 的复算一致。有效
  格点均为 11 880，缺测 0。这里复算的是归档实际用的中位数口径，**不是算术平均**。
- 本轮只读 12 个时次、13 个变量的头/可用性；不外推全月。

## 文件

| 文件 | 行数 | 内容 |
|---|---:|---|
| `v2_pbl_source_recompute_12h.csv` | 24 | 源→中间件→归档的时次、记录号、原值、复算值、各种差、有效数、均值−中位差 |
| `v2_pbl_source_regrid_footprint.csv` | 2 | d01/d02 四点权重的源格点足迹、入权计数、权重和范围 |
| `v2_pbl_source_selected_hours.csv` | 12 | 选择的 12 个 UTC 时次及其 fold |
| `v2_pbl_source_variable_availability_summary.csv` | 26 | 域×13 变量：时次数、值数、掩码/非有限/默认填充、单位、头标志 |
| `v2_pbl_source_variable_availability_by_time.csv` | 312 | 上述 13 变量的逐时明细 |
| `v2_pbl_source_checks.json` | — | 38 个 checks；footprint detail |
| `manifest.json` | — | 文件 SHA-256 与大小（repo 根，覆盖全部本轮交付） |

这些是脱敏聚合统计，不含原始场、服务器路径、日志、预测分数或凭据。单位沿用
WRF 头（PBLH `m`、HFX `W m-2`），未跨单位换算。

## 定义与限制

- `coverage=1`、`n=11880` 来自几何掩码 `regrid_valid_mass>0.5`，不等于“源场无缺测”。
- 13 变量在本批 12 时次中自动掩码/非有限/默认 float32 填充值计数均为 0；无显式
  `_FillValue`/`missing_value`/`valid_range`/`scale_factor`/`add_offset`。
- `weather_hourly`、重网格权重和区域中位统计为项目自建（非导师提供）。
- 未读预测分数，未做时间连续性复核或全月覆盖审计；显式引用先前交付。
- 复现：在仓库根设置 `WRF_ROOT`、`ARCHIVE_DIR`、`FOLD_TABLE`、`COARSE_D01`、
  `COARSE_D02`、`STATIC_D01`、`STATIC_D02` 和一个不存在的 `V2_PBL_OUT`，执行
  `bash commands.sh`。输出目录会拒绝覆盖。
