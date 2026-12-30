#!/usr/bin/env python3
"""Phase 10 B 交付表：baselines.csv、profiles.csv 与对应聚合。

只读本地的 results/phase10/<RUN>/，不读原始场、不训练。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/phase10/20261230T070756Z"
B = RUN / "B"
TAGS = [(9, 78269, "p3_arch_reg"), (9, 78270, "p3_arch_reg_s2"),
        (27, 78269, "p4_27to1_reg"), (27, 78270, "p4_27to1_reg_s2")]
DAYS = [16, 17, 18, 19, 30, 31]
HOURS = [f"2020-07-{d:02d}T{h:02d}:00:00" for d in DAYS for h in range(24)]
WIN = {"AB": slice(0, 144), "A": slice(0, 96), "B": slice(96, 144)}


def wmap():
    m = {}
    for w, sl in WIN.items():
        for h in HOURS[sl]:
            m.setdefault(h, []).append(w)
    # 每天窗口与 AB 同时存在时不用于均值；只用三个总窗口。
    return m


def with_pooled_window(table, keys, sums):
    """Pool the sufficient statistics before converting to RMSE."""
    if set(table.window) != {"A", "B"}:
        raise ValueError("Expected A and B only")
    by_window = table.groupby(keys + ["window"], as_index=False)[sums].sum()
    pooled = by_window.groupby(keys, as_index=False)[sums].sum()
    return pd.concat([by_window, pooled.assign(window="AB")], ignore_index=True)


def main():
    out = []
    b0 = {}
    for km, seed, tag in TAGS:
        p = B / ("main" if seed == 78269 else "main_s2") / f"budget_hourly_{tag}.csv"
        d = pd.read_csv(p)
        assert len(d) == 1152 and (d.region == "all").all()
        b0[(km, seed)] = d
        print(tag, len(d), d.n.unique()[:3])

    # ---- B1 冻结偏差：只用 528 training 小时的域均误差 ----
    b1rows = []
    mus = {}
    for km in (9, 27):
        tag = "p3_arch_reg" if km == 9 else "p4_27to1_reg"
        tr = pd.read_csv(RUN / "B1/train" / f"budget_hourly_{tag}.csv")
        assert len(tr) == 4224 and (tr.region == "all").all()
        g = tr.groupby("agl_m")
        mu = g.apply(lambda x: pd.Series({
            "n_hours": x.utc.nunique(),
            "n": x.n.sum(),
            "mu_u": (x.base_mean_err_u * x.n).sum() / x.n.sum(),
            "mu_v": (x.base_mean_err_v * x.n).sum() / x.n.sum(),
        }), include_groups=False).reset_index()
        mu.insert(0, "km", km)
        mus[km] = mu.set_index("agl_m")
        b1rows.append(mu)
    b1 = pd.concat(b1rows)
    b1.to_csv(B / "b1_bias.csv", index=False)
    print("b1 bias\n", b1.round(4).to_string())

    for km, seed, tag in TAGS:
        d = b0[(km, seed)].copy()
        mu = mus[km].reindex(d.agl_m)
        b1_total = (d.base_total - d.base_uniform +
                    (d.base_mean_err_u - mu.mu_u.to_numpy()) ** 2 +
                    (d.base_mean_err_v - mu.mu_v.to_numpy()) ** 2)
        d["b1_total"] = b1_total
        b0[(km, seed)] = d

    # ---- B2 hourly join (same for both seeds) ----
    b2all = pd.read_csv(B / "b2_hourly.csv")
    b2all["window"] = np.where(b2all.utc.isin(HOURS[:96]), "A", "B")
    long = pd.concat([b2all, b2all.assign(window="AB")], ignore_index=True)

    # ---- B3 + perhour 10 m ----
    b3 = pd.read_csv(B / "b3_hourly.csv")
    b3["window"] = np.where(b3.utc.isin(HOURS[:96]), "A", "B")
    b3long = pd.concat([b3, b3.assign(window="AB")], ignore_index=True)

    rows = []
    for km, seed, tag in TAGS:
        d = b0[(km, seed)]
        d = pd.concat([
            d.assign(window="AB"),
            d[d.utc.isin(HOURS[:96])].assign(window="A"),
            d[d.utc.isin(HOURS[96:])].assign(window="B"),
        ], ignore_index=True)
        # 先聚合 model/B0/B1 的八层
        for w in ("A", "B", "AB"):
            q = d[d.window == w]
            n = int(q.n.sum())
            mmse = float((q.model_total * q.n).sum() / n)
            for ref, col in (("B0", "base_total"), ("B1", "b1_total")):
                mse = float((q[col] * q.n).sum() / n)
                rows.append(dict(window=w, km=km, seed=seed, height_range="30-500",
                                 mask="all_8lev_valid", reference=ref, n=n,
                                 baseline_rmse=float(np.sqrt(mse)),
                                 model_rmse=float(np.sqrt(mmse)),
                                 paired_diff_rmse=float(np.sqrt(mmse) - np.sqrt(mse)),
                                 D=float(mse - mmse),
                                 G=100 * (1 - np.sqrt(mmse) / np.sqrt(mse))))
            # B2 从逐小时表取同一窗口
            q2 = long[(long.km == km) & (long.window == w)]
            assert len(q2) == (96 if w == "A" else 48 if w == "B" else 144) * 8
            mse2 = float(q2.sse_uv.sum() / q2.n.sum())
            n2 = int(q2.n.sum())
            assert n2 == n
            rows.append(dict(window=w, km=km, seed=seed, height_range="30-500",
                             mask="all_8lev_valid", reference="B2", n=n2,
                             baseline_rmse=float(np.sqrt(mse2)),
                             model_rmse=float(np.sqrt(mmse)),
                             paired_diff_rmse=float(np.sqrt(mmse) - np.sqrt(mse2)),
                             D=float(mse2 - mmse),
                             G=100 * (1 - np.sqrt(mmse) / np.sqrt(mse2))))

        # 10 m：B0 与 B3 单列
        ph = np.load(B / ("main" if seed == 78269 else "main_s2") /
                     f"{tag}_perhour.npz")
        a, y = ph["acc_agl"], ph["acc_y0"]
        assert a.shape == (144, 11, 11, 6)
        for w, sl in WIN.items():
            nm = int(a[sl, 0, 0, 0].sum())
            mse_model = float(a[sl, 0, 0, 1].sum() / nm)
            mse_b0 = float(y[sl, 0, 0, 1].sum() / nm)
            sm = float(np.sqrt(mse_model)); sb = float(np.sqrt(mse_b0))
            for ref, sse in (("B0", mse_b0), ("B3", None)):
                if ref == "B3":
                    q3 = b3long[(b3long.km == km) & (b3long.window == w)]
                    sse = float(q3.sse_uv.sum() / q3.n.sum())
                rows.append(dict(window=w, km=km, seed=seed, height_range="10",
                                 mask="all_10m_valid", reference=ref, n=nm,
                                 baseline_rmse=float(np.sqrt(sse)),
                                 model_rmse=sm,
                                 paired_diff_rmse=float(sm - np.sqrt(sse)),
                                 D=float(sse - mse_model),
                                 G=100 * (1 - sm / np.sqrt(sse))))

    tab = pd.DataFrame(rows)
    tab.to_csv(B / "baselines.csv", index=False)
    print("baselines", tab.shape, tab.reference.value_counts().to_dict())

    # ---- 拼接 profiles.csv 与聚合 ----
    ps = []
    for km, seed, tag in TAGS:
        p = B / ("main" if seed == 78269 else "main_s2") / f"profiles_{tag}.csv"
        q = pd.read_csv(p)
        q["tag"] = tag
        ps.append(q)
    prof = pd.concat(ps, ignore_index=True)
    prof["window"] = np.where(prof.utc.isin(HOURS[:96]), "A",
                              np.where(prof.utc.isin(HOURS[96:]), "B", "X"))
    assert (prof.window != "X").all()
    prof.to_csv(B / "profiles.csv", index=False)
    summarize(prof, B, B)
    print("wrote", B / "baselines.csv")


def summarize(prof, source, out):
    # AB 仅汇总一次，逐时表保留 A/B。
    g = with_pooled_window(prof, ["km", "seed", "variable", "reference", "level_or_pair"], ["n", "sse"])
    g["rmse"] = np.sqrt(g.sse / g.n)
    g.to_csv(out / "profiles_summary.csv", index=False)
    print("profiles", prof.shape, "summary", g.shape)

    # zero baseline 汇总
    zh = pd.read_csv(source / "zero_hourly.csv")
    zh["window"] = np.where(zh.utc.isin(HOURS[:96]), "A",
                            np.where(zh.utc.isin(HOURS[96:]), "B", "X"))
    z = with_pooled_window(zh, ["km", "agl_m"], ["n", "sse_uv_zero", "sse_w_zero"])
    z["rmse_uv_zero"] = np.sqrt(z.sse_uv_zero / z.n)
    z["rmse_w_zero"] = np.sqrt(z.sse_w_zero / z.n)
    z.to_csv(out / "zero_summary.csv", index=False)

    # B2 切变聚合（B0/模型矢量切变从 NPZ 取，profiles 中 shear 只比较模长）
    sh = pd.read_csv(source / "b2_shear_hourly.csv")
    sh["window"] = np.where(sh.utc.isin(HOURS[:96]), "A",
                            np.where(sh.utc.isin(HOURS[96:]), "B", "X"))
    s = with_pooled_window(sh, ["km", "layer_pair"], ["n", "sse_shear"])
    s["rmse_shear"] = np.sqrt(s.sse_shear / s.n)
    s.to_csv(out / "b2_shear_summary.csv", index=False)


if __name__ == "__main__":
    main()
