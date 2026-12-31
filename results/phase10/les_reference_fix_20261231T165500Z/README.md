# Phase 10 B 项 CPU 勘误结果（25 h）

本目录是 `experiment/phase10-les-reference-fix` 的只读 Python 重算输出：正确 WRF Mercator 四点双线性、同掩码 28×28 参照集、风/切变池化与计数，以及 145 余弦标签、acc_sh/acc_sh_y0 的重查。

- 主报告：`docs/phase10/les_reference_fix_report.md`（本目录的 `REPORT.md` 是同一文本的副本）
- 复现命令：`commands.sh`；哈希：`manifest.json`
- 脚本：`scripts/outline/147_phase10_les_reference_fix.py` 与 `148_phase10_les_reference_identity_shear.py`（仓库根）
- 回归检查：`tests/test_phase10_les_reference_fix.py`（只读本目录）

## 文件

- `les_reference_fix_hourly_level.csv`：1000 行，5 参照×25 h×8 层；逐时逐层风
- `les_reference_fix_hourly_pair.csv`：875 行，5 参照×25 h×7 层对；逐时逐对切变
- `les_reference_fix_common_hourly_level.csv` / `..._common_hourly_pair.csv`：仅 main_common / paired_common / les_agg，三参照同掩码
- `les_reference_fix_full_hourly_level.csv` / `..._full_hourly_pair.csv`：仅 main_full / paired_full，单独保真，不混同域表
- `les_reference_fix_level_summary.csv`（40 行）、`..._pair_summary.csv`（35）、`..._pool_summary_wind.csv`（15）、`..._pool_summary.csv`（切变 15）
- `les_reference_fix_pool_counts.csv`（30）、`..._counts_by_pair.csv`（35）、`..._counts_overall.csv`（5）、`..._coverage.csv`（40）
- `les_reference_fix_geometry_hourly.csv`（75）、`les_reference_fix_geometry_checks.json`、`les_reference_fix_checks.json`、`les_reference_fix_projection_attrs.csv`（三源投影/起报属性与 25 文件起报唯一性）
- `les_reference_fix_old_vs_new_pool.csv`：12 个可对应池化行的旧/新差（旧风值由旧 level_summary 按统一分带重算）
- `les_reference_fix_common_mask_counts.csv`：共同区 28×28 的逐时逐层有效计数
- `identity_reaudit/`：cosine 2,520 项重查（`...cosine_reaudit.csv`）、RMSE 摘要判定、acc_sh/acc_sh_y0 的 hourly/first-frame 表与 checks JSON

没有逐格场、权重、原始日志或私有路径。所有几何/池化均为项目自建，LES 100 m 是模拟参照，不是实测。工程自审见报告 §8。
