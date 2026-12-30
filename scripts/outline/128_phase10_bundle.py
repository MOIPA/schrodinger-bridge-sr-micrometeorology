#!/usr/bin/env python3
"""Assemble Phase 10 top-level deliverables and the QA checks table."""
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/phase10/20261230T070756Z"


def wmean(d, col):
    return float((d[col].to_numpy(float) * d["n"].to_numpy(float)).sum() / d["n"].sum())


def main():
    main = RUN / "B/main"
    # 2304 rows: main seed, two spans, eight levels, 144 h, all region.
    bbs = []
    for tag in ["p3_arch_reg", "p4_27to1_reg"]:
        b = pd.read_csv(main / f"budget_hourly_{tag}.csv")
        b["tag"] = tag
        bbs.append(b)
    b = pd.concat(bbs, ignore_index=True)
    assert len(b) == 2304
    assert not b.duplicated(["utc", "km", "seed", "agl_m", "region"]).any()
    b.to_csv(RUN / "budget_hourly.csv", index=False)
    for name in ["baselines.csv", "profiles.csv", "b1_bias.csv", "b2_hourly.csv",
                 "b2_shear_hourly.csv", "b2_shear_summary.csv", "b3_hourly.csv",
                 "zero_hourly.csv", "zero_summary.csv", "profiles_summary.csv"]:
        shutil.copy2(RUN / "B" / name, RUN / name)

    aw = pd.read_csv(RUN / "A/windows.csv")
    rows = []
    for tag, km, seed in [("p3_arch_reg", 9, 78269), ("p4_27to1_reg", 27, 78269),
                          ("p3_arch_reg_s2", 9, 78270), ("p4_27to1_reg_s2", 27, 78270)]:
        split = "main" if not tag.endswith("_s2") else "main_s2"
        s = json.loads((RUN / "B" / split / f"{tag}_summary.json").read_text())
        ck = json.loads((RUN / "B" / split / f"budget_checks_{tag}.json").read_text())
        bb = pd.read_csv(RUN / "B" / split / f"budget_hourly_{tag}.csv")
        z = bb[(bb.region == "all") & (bb.agl_m > 10)].copy()   # 8 levels, 30--500
        assert len(z) == 144 * 8
        new8_model = math.sqrt(wmean(z, "model_total"))
        new8_y0 = math.sqrt(wmean(z, "base_total"))
        arow = aw[(aw.km == km) & (aw.seed == seed) & (aw.window == "AB") &
                  (aw.agl_m == "30-500")].iloc[0]
        old9 = float(s["main_rmse_vec"])
        maxcl = ck["max_abs_closure"]
        pass_qc = (maxcl["mse"] < 1e-12 and maxcl["speed"] < 1e-12 and
                   maxcl["alignment"] < 1e-12 and
                   abs(new8_model - float(arow.model_uv)) < 1e-4 and
                   abs(new8_y0 - float(arow.interp_uv)) < 1e-4 and
                   int(bb["utc"].nunique()) == 144)
        rows.append(dict(tag=tag, km=km, seed=seed, n_hours=int(bb["utc"].nunique()),
                         n_levels=8, n_points_per_level_hour=11880,
                         n_points_total=int(z.n.sum()),
                         old_9layer_main_rmse=old9,
                         new_8layer_rmse=new8_model,
                         old9_minus_new8_rmse=old9 - new8_model,
                         new8_y0_rmse=new8_y0,
                         rmse_abs_diff_vs_A=abs(new8_model - float(arow.model_uv)),
                         y0_abs_diff_vs_A=abs(new8_y0 - float(arow.interp_uv)),
                         max_abs_closure_mse=maxcl["mse"],
                         max_abs_closure_speed=maxcl["speed"],
                         max_abs_closure_alignment=maxcl["alignment"],
                         qc_status="PASS" if pass_qc else "FAIL"))
    checks = pd.DataFrame(rows)
    checks.to_csv(RUN / "checks.csv", index=False)
    print(checks.to_string(index=False))


if __name__ == "__main__":
    main()
