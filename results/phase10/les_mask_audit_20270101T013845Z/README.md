# Phase 10 B2 只读掩码审计输出

- 分支：`experiment/phase10-les-mask-audit`
- 基线：`b73be14`
- 输出目录：`results/phase10/les_mask_audit_20270101T013845Z/`
- 结论：本轮可验证范围内未发现掩码/填充值污染。详见
  `docs/phase10/les_reference_mask_audit_report.md`。

## 文件

| 文件 | 行数/内容 |
|---|---:|
| `mask_audit_summary.json` | 汇总口径与总数 |
| `mask_audit_slices.csv` | 1000 行：源×时次×变量×切片 |
| `mask_audit_variables.csv` | 36 行：三源变量目录（含 2 个缺变量） |
| `mask_audit_times.csv` | 75 行：25 时×3 源 |
| `mask_audit_cached_fields.csv` | 300 行：25 时×6 字段×2 截面 |
| `mask_audit_cached_aux.csv` | 150 行：fine 4 字段 + coarse 2 字段 |
| `mask_audit_cached_masks.csv` | 550 行：25 时×11 分层×2 截面 |

这些是脱敏聚合统计，不包含原始场、服务器路径或私有日志。`slices` 表记录

- `n_total`、`n_auto_masked`、`n_auto_unmasked_nonfinite`、`n_asarray_nonfinite`；
- `n_explicit_fill`、`n_missing_value`、`n_default_fill`、`n_outside_valid_range`；
- `has_scale_offset`、`has_valid_range`，以及原始/解码 min-max。

所有切片 `clean=True`。`mask_audit_cached_masks.csv` 中 `all` 层全 True；其余层
是研究设计与分层子集，不是 QC 缺测掩码。

复现：先设置 `MAIN_WRF_DIR`、`PAIRED_WRF_DIR`、`LES_DIR`、`B_RUN`、`FINE_DIR`、
`COARSE_CACHE`、`AUDIT_OUT`，再执行 `bash commands.sh`。
