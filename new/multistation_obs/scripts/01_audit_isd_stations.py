"""01_audit_isd_stations.py — 站点可得性审计(只看可得性,不看误差)。

输入: NOAA ISD 2020 逐时文件 + isd-history.csv + WRF d04 静态地理场 statics.npz。
输出: results/station_availability_audit.json / .csv

时间口径: ISD DATE 为 UTC;WRF/主线 test 时间为北京时间(UTC+8),故 +8 h。
审计窗口: 主线 test 6 日 2020-07-16..19、07-30..31 的 144 个小时。
重复报处理(预登记): 每小时先取分钟=0 的 FM-15(常规 METAR),无 FM-15 再取
FM-12(SYNOP);同类型同分钟多条取最后一条。此规则在看到任何误差之前冻结。
"""
import argparse, collections, csv, datetime as dt, json, math, os
import numpy as np

TEST_DAYS = ["2020-07-16", "2020-07-17", "2020-07-18", "2020-07-19",
             "2020-07-30", "2020-07-31"]
TEST_HOURS = [f"{d}T{h:02d}" for d in TEST_DAYS for h in range(24)]


def parse_isd(path):
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("DATE")]


def select_hourly(rows):
    """按预登记规则为每个测试小时选一条常规整点报。返回 {hourkey: row}。"""
    best = {}
    for r in rows:
        try:
            t = dt.datetime.strptime(r["DATE"], "%Y-%m-%dT%H:%M:%S") + dt.timedelta(hours=8)
        except ValueError:
            continue
        key = t.strftime("%Y-%m-%dT%H")
        if key not in TEST_HOURS or t.minute != 0 or r.get("REPORT_TYPE") not in ("FM-15", "FM-12"):
            continue
        # FM-15 优先于 FM-12;同类型取文件中靠后的那条(稳定地覆盖同一整点)
        rank = 0 if r["REPORT_TYPE"] == "FM-15" else 1
        if key not in best or rank <= best[key][0]:
            best[key] = (rank, r)
    return {k: v[1] for k, v in best.items()}


def wind_parts(row):
    parts = (row.get("WND") or "").split(",")
    if len(parts) < 5:
        return None
    d, dq, typ, s10, sq = parts[:5]
    try:
        s = float(s10) / 10.0
    except ValueError:
        return None
    return {"dir": d, "dir_qc": dq, "type": typ, "spd": s, "spd_qc": sq,
            "dir_valid": d != "999", "spd_valid": sq == "1" and s < 89.9}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isd_dir", default="new/multistation_obs/data")
    ap.add_argument("--statics", default="results/outline/statics.npz")
    ap.add_argument("--out", default="new/multistation_obs/results/station_availability_audit.json")
    args = ap.parse_args()

    with np.load(args.statics) as f:
        xlat = np.asarray(f["xlat_fine"], dtype=float)
        xlong = np.asarray(f["xlong_fine"], dtype=float)
        hgt = np.asarray(f["hgt_fine"], dtype=float)
        water = np.asarray(f["water_fine"], dtype=float)
        urban = np.asarray(f["urban_fine"], dtype=float)

    meta = {}
    with open(os.path.join(args.isd_dir, "isd-history.csv"), newline="") as f:
        for r in csv.DictReader(f):
            meta[r["USAF"] + r["WBAN"]] = r

    # 审计框: 比 d04 外接矩形略宽 0.1°,只用于截候选;是否在域内由最近格距离判定。
    la0, la1 = float(xlat.min()) - 0.1, float(xlat.max()) + 0.1
    lo0, lo1 = float(xlong.min()) - 0.1, float(xlong.max()) + 0.1
    stations = []
    for sid, m in meta.items():
        try:
            la, lo = float(m["LAT"]), float(m["LON"])
        except ValueError:
            continue
        if not (la0 <= la <= la1 and lo0 <= lo <= lo1):
            continue
        if m["END"] < "20200715" or m["BEGIN"] > "20200731":
            continue
        stations.append(sid)

    out = {"audit_window_local": {"days": TEST_DAYS, "n_expected_hours": 144,
                                   "hours": TEST_HOURS},
           "source": "NOAA ISD hourly PDS 2020 (project self-downloaded; not provided by supervisor)",
           "candidate_selection": "ISD history BEGIN<=2020-07-31, END>=2020-07-15, "
                                  "within d04 bounding box expanded by 0.1 deg; "
                                  "no error used",
           "duplicate_rule": "minute==0; FM-15 preferred, else FM-12; latest row within same type",
           "qc_rule": "wind speed QC==1 and speed<89.9 m/s for scalar metrics; "
                      "direction != 999 for vector metrics",
           "stations": []}
    csv_rows = []

    for sid in sorted(stations):
        m = meta[sid]
        la, lo = float(m["LAT"]), float(m["LON"])
        d2 = (xlat - la) ** 2 + (xlong - lo) ** 2
        i, j = np.unravel_index(np.argmin(d2), xlat.shape)
        dist = math.hypot((xlat[i, j] - la) * 111.32,
                          (xlong[i, j] - lo) * 111.32 * math.cos(math.radians(la)))
        inside = bool(dist <= 0.75)  # ~half diagonal of 1 km grid + allowance
        path = os.path.join(args.isd_dir, sid + ".csv")
        rec = {"station_id": sid, "usaf": m["USAF"], "wban": m["WBAN"], "icao": m["ICAO"],
               "name": m["STATION NAME"], "country": m["CTRY"],
               "lat": la, "lon": lo, "elevation_m_isd": float(m["ELEV(M)"].replace("+", "")),
               "nearest_cell_ij": [int(i), int(j)],
               "nearest_cell_lat": float(xlat[i, j]), "nearest_cell_lon": float(xlong[i, j]),
               "nearest_cell_dist_km": dist,
               "model_terrain_m": float(hgt[i, j]),
               "water": float(water[i, j]), "urban": float(urban[i, j]),
               "inside_d04": inside, "file_exists": os.path.exists(path)}
        if os.path.exists(path):
            rows = parse_isd(path)
            rec["n_rows_file"] = len(rows)
            sel = select_hourly(rows)
            rec["n_hours_selected"] = len(sel)
            rec["n_expected"] = 144
            rec["hourly_coverage"] = len(sel) / 144.0
            # 可用变量:审计窗口内任一记录非空
            var_cols = ["WND", "TMP", "DEW", "SLP", "VIS", "CIG", "AA1", "AA2", "REM"]
            rec["variables_nonempty_in_window"] = [
                c for c in var_cols
                if any((r.get(c) or "").strip() for r in rows
                       if r.get("DATE", "")[:10] >= "2020-07-10")]
            rec["report_type_counts_at_selected_hours"] = dict(collections.Counter(
                r["REPORT_TYPE"] for r in sel.values()))
            spd_ok = [k for k, r in sel.items()
                      if (w := wind_parts(r)) and w["spd_valid"]]
            vec_ok = [k for k, r in sel.items()
                      if (w := wind_parts(r)) and w["spd_valid"] and w["dir_valid"]]
            rec["n_valid_speed"] = len(spd_ok)
            rec["n_valid_vector"] = len(vec_ok)
            rec["n_missing_no_row"] = 144 - len(sel)
            rec["n_missing_or_bad_speed"] = 144 - len(spd_ok)
            rec["n_missing_direction_given_speed"] = len(spd_ok) - len(vec_ok)
            rec["speed_qc_counts_selected"] = dict(collections.Counter(
                wind_parts(r)["spd_qc"] if wind_parts(r) else "unparseable"
                for r in sel.values()))
            rec["direction_qc_counts_selected"] = dict(collections.Counter(
                wind_parts(r)["dir_qc"] if wind_parts(r) else "unparseable"
                for r in sel.values()))
            rec["wind_type_counts_selected"] = dict(collections.Counter(
                wind_parts(r)["type"] if wind_parts(r) else "unparseable"
                for r in sel.values()))
            rec["n_direction_999"] = sum(
                1 for r in sel.values()
                if (w := wind_parts(r)) and w["spd_valid"] and not w["dir_valid"])
            rec["eligible"] = bool(inside and len(spd_ok) >= 120 and len(vec_ok) >= 1)
        else:
            rec["n_hours_selected"] = 0
            rec["hourly_coverage"] = 0.0
            rec["eligible"] = False
            rec["note"] = ("station file HTTP 404 for 2020 on NOAA ISD PDS; "
                           "history END=20230319 but no 2020 file")
        out["stations"].append(rec)
        csv_rows.append(rec)

    out["n_candidates_audited"] = len(csv_rows)
    out["n_eligible"] = sum(1 for r in csv_rows if r.get("eligible"))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    keys = ["station_id", "icao", "name", "lat", "lon", "elevation_m_isd",
            "nearest_cell_ij", "nearest_cell_dist_km", "model_terrain_m",
            "n_rows_file", "n_hours_selected", "n_valid_speed", "n_valid_vector",
            "n_direction_999", "inside_d04", "eligible"]
    with open(args.out.replace(".json", ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in csv_rows:
            d = {k: r.get(k) for k in keys}
            d["nearest_cell_ij"] = "{}".format(tuple(r.get("nearest_cell_ij", [])))
            w.writerow(d)
    print(json.dumps({k: v for k, v in out.items() if k != "stations"}, ensure_ascii=False, indent=1))
    for r in csv_rows:
        print(r["station_id"], r["name"], "inside", r["inside_d04"],
              "hours", r.get("n_hours_selected"), "spd", r.get("n_valid_speed"),
              "vec", r.get("n_valid_vector"), "eligible", r["eligible"],
              "dist_km %.2f" % r["nearest_cell_dist_km"])


if __name__ == "__main__":
    main()
