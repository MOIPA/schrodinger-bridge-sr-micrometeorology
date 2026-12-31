"""Recompute fold diagnostics from the published budgets and layer accumulators."""

from pathlib import Path
import pandas as pd, numpy as np

R = Path("results/phase10/round3_20261231T115816Z")
D = Path("results/phase10/round2_20261230T095638Z/d1")
h = pd.read_csv(D / "fold_hours.csv", parse_dates=["utc"])
delta = []
gains = []
xs = []
arr = []
tm = []
for f in range(1, 5):
    p = R / f"fold{f}/test"
    z = np.load(next(p.glob("*perhour.npz")))
    t = pd.to_datetime(z["hours"])
    tm.extend(t)
    a = h[(h.source == "d02_myj") & (h.fold == f)]
    assert list(t) == list(a[a.role == "test"].utc)
    print(
        "gap",
        np.abs(
            a[a.role == "train"].utc.to_numpy()[:, None]
            - a[a.role.isin(["valid", "test"])].utc.to_numpy()
        ).min()
        / np.timedelta64(1, "h"),
    )
    q = []
    for k in ["acc_y0", "acc_agl", "acc_sh_y0", "acc_sh"]:
        v = z[k][:, 1 : 8 if "sh" in k else 9, 0, :2]
        assert (v[:, :, 0] == 11880).all() and np.isfinite(v).all()
        q.append(v[:, :, 1] / 11880)
    arr.append(q)
    w = pd.read_csv(
        D / f"fold{f}_d02_myj_weather_R.csv", parse_dates=["utc"]
    ).set_index("utc")
    for region, n in [("hourly", 11880), ("interior5", 9790)]:
        b = pd.read_csv(next(p.glob("budget_" + region + "*csv")), parse_dates=["utc"])
        assert (
            (b.n == n).all()
            and len(b) == 1344
            and b.groupby(["utc", "agl_m"]).size().eq(1).all()
        )
        g = b.groupby("utc").mean(numeric_only=True)
        assert g.index.equals(t)
        if region == "hourly":
            for i, k in enumerate(["base_total", "model_total"]):
                np.testing.assert_allclose(g[k], q[i].mean(1), rtol=1e-6)
            dc2 = sum(
                (b["model_mean_err_" + j] - b["base_mean_err_" + j]) ** 2 for j in "uv"
            )
            g["c"] = (b.cost - dc2).groupby(b.utc).mean()
            g["dot"] = (g.base_spatial + g.c - g.model_spatial) / 2
            xs.append(g)
            gains.append(
                100 * (1 - np.sqrt(g.model_total.mean() / g.base_total.mean()))
            )
        d = (g.base_spatial - g.model_spatial).groupby(w.group_fold).mean()
        if region == "hourly":
            delta.append(d.usual - d.high_turn)
            print("valid", w.group_fold.reindex(t).isin(["usual", "high_turn"]).sum())
        print(
            f,
            region,
            100 * (1 - np.sqrt(g.model_total.mean() / g.base_total.mean())),
            d.usual - d.high_turn,
        )
assert pd.DatetimeIndex(tm).equals(pd.date_range("2020-07-04", periods=672, freq="h"))
print(
    "fold mean gain",
    np.mean(gains),
    "C1",
    np.mean(delta),
    "LOFO",
    [float(np.delete(delta, i).mean()) for i in range(4)],
)
x = pd.concat(xs)
B, M, S, T = [np.concatenate(v) for v in zip(*arr)]
days = x.index.day
for name, mask in [
    ("all", days > 0),
    ("22", ~days.isin([16, 17, 18, 19, 30, 31])),
    ("B", days >= 30),
    ("A", days.isin([16, 17, 18, 19])),
]:
    good = (M[mask, :-1] < B[mask, :-1]) & (M[mask, 1:] < B[mask, 1:])
    bad = good & (T[mask] > S[mask])
    print(
        name,
        bad.sum(),
        good.sum(),
        good.size,
        "days",
        len(set(days[mask][bad.any(axis=1)])),
        "Gshear",
        [(1 - np.sqrt(T[mask, j:].mean() / S[mask, j:].mean())) * 100 for j in [0, 3]],
        "Guv",
        100 * (1 - np.sqrt(M[mask].mean() / B[mask].mean())),
    )
m = pd.read_csv(D / "matches_with_ids.csv", parse_dates=["utc", "control"])
m = m[(m.source == "d02_myj") & m.matched]
for a in [
    m[m.scope == "fold"],
    m[(m.scope == "fold") & (m.utc.dt.day < 30) & (m.control.dt.day < 30)],
    m[m.scope == "day"],
]:
    u0 = x.base_spatial - x.model_spatial
    diff = u0.reindex(a.control).values - u0.reindex(a.utc).values
    print(
        "n",
        len(a),
        "controls",
        a.control.nunique(),
        "days",
        a.utc.dt.date.nunique(),
        "delta",
        pd.Series(diff, index=a.utc.dt.date).groupby(level=0).mean().mean(),
    )
    for key in ["control", "utc"]:
        u = (
            x.loc[a[key]]
            .reset_index(drop=True)
            .groupby(a.utc.dt.date.to_numpy())
            .mean()
            .mean()
        )
        print(
            key,
            "base/model spatial",
            u.base_spatial,
            u.model_spatial,
            1 - u.model_spatial / u.base_spatial,
            "cos",
            u["dot"] / np.sqrt(u.base_spatial * u.c),
            "amp",
            np.sqrt(u.c / u.base_spatial),
        )

import json, hashlib

m = json.loads((R / "manifest.json").read_text())
missing = []
for item in m["files"]:
    path = Path(item["path"])
    if not path.exists():
        missing.append(path.name)
    else:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], path
print("manifest", len(m["files"]), "absent", missing)
print("direct check", pd.read_csv(R / "results/shear_directcheck.csv").abs_diff.max())
print(
    "fold shear", [float(100 * (1 - np.sqrt(v[3].mean() / v[2].mean()))) for v in arr]
)

# Local diagnostic frames are optional. Never commit them.
import os

direct = pd.read_csv(R / "results/shear_directcheck.csv")
print(
    "original cosine criterion failures", (direct.abs_diff >= 1e-8).sum(), len(direct)
)
if os.environ.get("LOCAL_RUN"):
    for f in range(1, 5):
        p = Path(os.environ["LOCAL_RUN"]) / f"fold{f}"
        rows = direct[direct.fold == f]
        stamp = pd.Timestamp(rows.utc.iloc[0]).strftime("%Y%m%dT%H%M%S")
        (frame,) = list((p / "directcheck/diag").glob(f"*{stamp}.npz"))
        with np.load(frame) as z:
            v = np.stack(
                [
                    z["mean_" + k][1:9].astype(float)
                    - z["truth_" + k][1:9].astype(float)
                    for k in "uv"
                ]
            )
        e = np.sqrt((v * v).sum(0).mean((1, 2)))
        rho = (v[:, :-1] * v[:, 1:]).sum(0).mean((1, 2)) / (e[1:] * e[:-1])
        print(
            "direct",
            f,
            np.max(abs(rho - rows.rho_inner.values)),
            np.max(abs(rho - rows.rho_acc.values)),
        )

for sh in [S, T]:
    ratio = np.sqrt(sh[:, 0] / sh[:, 1])
    print("low pair ratio", ratio.min(), ratio.max(), np.log(50 / 30) / np.log(70 / 50))

# Exploratory sensitivity analyses. Retain the original seven-pair estimates above.
for label, keep in [
    ("all", days > 0),
    ("22", ~days.isin([16, 17, 18, 19, 30, 31])),
    ("B", days >= 30),
    ("F4 early", (days >= 25) & (days < 30)),
]:
    improved = M[keep] < B[keep]
    both = improved[:, 3:-1] & improved[:, 4:]
    adverse = both & (T[keep, 3:] > S[keep, 3:])
    print(
        label,
        "100-500 hours with any reversal/eligible/total",
        adverse.any(1).sum(),
        both.any(1).sum(),
        len(both),
        "G",
        100 * (1 - np.sqrt(T[keep, 3:].mean() / S[keep, 3:].mean())),
    )
    print("by pair", adverse.sum(0), both.sum(0))
weather = pd.read_csv(
    "results/phase10/20261230T070756Z/weather_hourly.csv", parse_dates=["utc"]
)
daynight = weather[weather.source == "d02_myj"].set_index("utc").daynight
train = pd.read_csv(R / "training_summary.csv")
hashes = [s.split()[0] for s in (R / "checkpoints.sha256").read_text().splitlines()]
assert len(set(hashes)) == 4
adj = []
sens = []
for f in range(1, 5):
    loss = pd.read_csv(R / f"fold{f}/model_loss_history.csv")
    row = train.loc[train.fold == f].iloc[0]
    assert (
        row.checkpoint_sha256 == hashes[f - 1]
        and row.best_epoch == loss.valid.idxmin() + 1
    )
    assert np.isfinite(loss.values).all() and np.isclose(
        row.best_loss, loss.valid.min()
    )
    for src in ("d01", "d02"):
        w = pd.read_csv(
            D / f"fold{f}_{src}_myj_weather_R.csv", parse_dates=["utc"]
        ).set_index("utc")
        valid = w[(w.role == "test") & w.group_fold.isin(["usual", "high_turn"])].copy()
        valid["skill"] = x.base_spatial - x.model_spatial
        assert valid.skill.notna().all()
        if src == "d01":
            v = valid.groupby("group_fold").skill.mean()
            sens.append(v.usual - v.high_turn)
            continue
        med = w.loc[w.role == "train", "V100"].median()
        cells = []
        for _, s in valid.groupby([valid.V100 >= med, daynight.reindex(valid.index)]):
            if s.group_fold.nunique() == 2:
                v = s.groupby("group_fold").skill.mean()
                cells.append((len(s), v.usual - v.high_turn))
        n = sum(k for k, _ in cells)
        adj.append(sum(k * v for k, v in cells) / n)
        print("support", f, n, len(valid), "adjusted", adj[-1])
print("adjusted mean", np.mean(adj), "d01", np.mean(sens))
if os.environ.get("LOCAL_RUN"):
    same = []
    cross = []
    for f in range(1, 5):
        p = Path(os.environ["LOCAL_RUN"]) / f"fold{f}/directcheck"
        rows = direct[direct.fold == f]
        with np.load(next(p.glob("*perhour.npz"))) as z:
            assert len(z["hours"]) == 1 and pd.Timestamp(str(z["hours"][0])) == pd.Timestamp(
                rows.utc.iloc[0]
            )
            with np.load(next((R / f"fold{f}/test").glob("*perhour.npz"))) as ztest:
                np.testing.assert_array_equal(z["acc_y0"][0], ztest["acc_y0"][0])
            a = z["acc_agl"][0, 1:9, 0, :2]
            s = z["acc_sh"][0, 1:8, 0, :2]
            e2 = a[:, 1] / a[:, 0]
            dz = np.diff([30, 50, 70, 100, 150, 200, 300, 500])
            rho = (e2[:-1] + e2[1:] - dz**2 * s[:, 1] / s[:, 0]) / (
                2 * np.sqrt(e2[:-1] * e2[1:])
            )
            same.extend(abs(rows.rho_inner.to_numpy() - rho))
            cross.extend(abs(rows.rho_acc.to_numpy() - rho))
    print(
        "same-pass max/count failing",
        max(same),
        sum(np.array(same) >= 1e-8),
        "between passes max",
        max(cross),
    )
