# 多站观测验证（阶段 9）产物

只新增，不覆盖 `results/`。预登记见 `docs/预登记_多站观测验证.md`，报告见
`docs/阶段报告/阶段9_多站观测验证.md`，可并稿文本见 `docs/论文/合并草稿_多站.md`。

## 观测数据（项目自行下载的 NOAA ISD 公开数据，非老师提供）

- `data/isd-history.csv`：NOAA ISD 站表；`data/<USAF><WBAN>.csv`：2020 年逐时 PDS。
- 候选 9 站：过滤条件（2020-07-15..07-31 有覆盖、d04 外接矩形外扩 0.1°）与原始 URL
  见 `docs/预登记_多站观测验证.md`；`45034099999.csv` 是 HTTP 404 占位（0 条），审计中按无记录处理。

## 脚本（按顺序）

| 脚本 | 作用 |
|---|---|
| `00_download_isd.sh` | 下载 NOAA ISD 站表与候选站 2020 CSV |
| `01_audit_isd_stations.py` | 站点可得性审计（先于看误差）；生成 `results/station_availability_audit.json/.csv` |
| `02_multistation_obs_eval.py` | 三站同一 143 h 评估（y0/model/d04、逐站/池化/等权、日块 bootstrap） |
| `03_verify_multistation.py` | 从 `per_hour` 重算并核对汇总/bootstrap/7a 复现；生成 `per_station_metrics.csv` |
| `04_reference_metrics.py` | 预登记描述性参考指标（相关、平均风向绝对误差） |

## 结果

- `results/multistation_obs.json`：唯一权威数值。含 `per_hour`（429 行）、逐站、`pooled`、
  `equal_weight`、bootstrap；所有 CI 来自 2000 次日块 bootstrap、seed 0。
- `results/reference_metrics.json`：描述性参考指标，不作判读。
- `results/per_station_metrics.csv`：便于查表的逐站 RMSE/bias/MAE/均值（数字仍以 JSON 为准）。
- `results/station_availability_audit.json`：9 候选站全字段与纳入/排除原因。
- `results/eval.log`：服务器 CPU 评估运行日志。

## 复现（服务器）

```bash
module load python/ml-2026.10
python new/multistation_obs/scripts/02_multistation_obs_eval.py --device cpu \
  --out new/multistation_obs/results/multistation_obs.json
python new/multistation_obs/scripts/03_verify_multistation.py
python new/multistation_obs/scripts/04_reference_metrics.py
```
