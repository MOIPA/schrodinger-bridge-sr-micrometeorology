"""July fold feasibility from coarse winds only. Never reads fine targets or scores."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WEATHER = ROOT/"results/phase10/20261230T070756Z/weather_hourly.csv"


def distances(query, reference, k=3):
    """kth smallest daily minimum. Always exclude the query UTC date."""
    x = query[["u100", "v100"]].to_numpy()
    ds = []
    for day, ref in reference.groupby(reference.index.normalize()):
        y = ref[["u100", "v100"]].to_numpy()
        vec = np.linalg.norm(x[:, None, :] - y[None, :, :], axis=-1)
        speed = abs(np.linalg.norm(x, axis=1)[:, None] - np.linalg.norm(y, axis=1))
        pair = np.stack([vec.min(axis=1), speed.min(axis=1)], axis=1)
        pair[query.index.normalize() == day] = np.inf
        ds.append(pair)
    d = np.sort(ds, axis=0)[k-1]
    if not np.isfinite(d).all():
        raise ValueError("Fewer than k eligible training days or invalid coarse winds")
    return pd.DataFrame(d, columns=["vector", "speed"], index=query.index)


def schedule(index, fold):
    day = index.day
    start = 4 + (fold-1)*7
    test = (day >= start) & (day <= start+6)
    valid = (day <= 3) & (day < start-1)
    train = (day > 4) & ((day < start-1) | (day > start+7))
    split = pd.Series(np.select([test, valid, train], ["test", "valid", "train"], "excluded"),
                      index=index, name="role")
    for a, b in [("train", "test"), ("train", "valid"), ("valid", "test")]:
        ia = index[split == a].to_numpy()
        ib = index[split == b].to_numpy()
        assert abs(ia[:, None] - ib).min() > np.timedelta64(24, "h")
    return split


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    w = pd.read_csv(WEATHER, parse_dates=["utc"])
    summary, rows, matches = [], [], []
    for source, g in w.groupby("source"):
        g = g.set_index("utc", verify_integrity=True).sort_index()
        np.testing.assert_array_equal(g.index, pd.date_range("2020-07-01", periods=744, freq="h"))
        np.testing.assert_allclose(np.hypot(g.u100, g.v100), g.V100, rtol=1e-6)
        for fold in range(1, 5):
            role = schedule(g.index, fold)
            train, test = g[role == "train"], g[role == "test"]
            limits = distances(train, train).quantile(.75, interpolation="linear")
            scores = distances(test, train)
            far = scores.gt(limits)
            x = scores.assign(vector_far=far.vector, speed_far=far.speed)
            # Sensitivity only. Select by coarse weather alone, allow control reuse.
            controls = test[~far.vector & ~far.speed]
            for utc, weather in test[far.vector & ~far.speed].iterrows():
                gap = (controls.V100 - weather.V100).abs()
                keep = (gap <= 1) & (controls.daynight == weather.daynight)
                for scope in ("day", "fold"):
                    m = gap[keep & ((controls.index.date == utc.date()) | (scope == "fold"))]
                    matches.append(dict(source=source, fold=fold, scope=scope, utc=utc,
                                        control=m.idxmin() if len(m) else pd.NaT, gap=m.min()))
            rows.append(role.to_frame().join(x).assign(fold=fold, source=source))
            summary.append(dict(source=source, fold=fold, **role.value_counts().to_dict(),
                                vector_q75=limits.vector, speed_q75=limits.speed,
                                vector_far_h=int(far.vector.sum()), speed_far_h=int(far.speed.sum()),
                                vector_only_h=int((far.vector & ~far.speed).sum()),
                                neither_h=int((~far.vector & ~far.speed).sum()),
                                days_both=int((far.vector.groupby(far.index.day).nunique() == 2).sum())))
    table = pd.concat(rows).reset_index()
    for _, g in table[table.role == "test"].groupby("source"):
        assert len(g) == g.utc.nunique() == 672
    table.to_csv(out/"fold_hours.csv", index=False, date_format="%Y-%m-%dT%H:%M:%S")
    pd.DataFrame(matches).to_csv(out/"matches.csv", index=False, date_format="%Y-%m-%dT%H:%M:%S")
    pd.DataFrame(summary).to_csv(out/"fold_summary.csv", index=False)


if __name__ == "__main__":
    main()
