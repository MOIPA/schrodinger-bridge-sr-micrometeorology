#!/usr/bin/env python3
"""Merge the read-only WRF inventory JSON and endpoint Times audit into a delisted summary CSV.

The JSON was produced by 142_phase10_inventory.py --headers.  The Times audit
reads only the Times variable of first/last files.  No wind values are read and
no server path is written into the output.
"""
from __future__ import annotations
import argparse, json, csv
from pathlib import Path

COLS = ["case", "folder", "domain", "month", "files", "distinct_starts",
        "first_start", "last_start", "grid_west_east", "grid_south_north",
        "bottom_top", "dx_m", "dy_m", "map_proj", "center_lat", "center_lon",
        "stand_lon", "truelat1", "truelat2", "bl_pbl_physics",
        "simulation_start_first", "simulation_start_last", "missing_fields_first", "missing_fields_last", "header_diff_fields", "time_dim_first",
        "time_dim_last", "name_step_min", "within_file_step_min",
        "first_file_time0", "first_file_time_last", "last_file_time0",
        "last_file_time_last", "span_hours"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inventory", action="append", required=True,
                    help="CASE=PATH to a 142 inventory JSON; may repeat")
    ap.add_argument("--times", required=True, help="JSON from the endpoint Times audit")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    times = json.loads(Path(a.times).read_text())
    rows = []
    for item in a.inventory:
        case, path = item.split("=", 1)
        inv = json.loads(Path(path).read_text())
        for g in inv["groups"]:
            s0, s1 = g["samples"]
            attrs, dims = s0["attrs"], s0["dims"]
            miss0, miss1 = s0["missing"], s1["missing"]
            diffs = [k for k in attrs if attrs[k] != s1["attrs"].get(k)]
            if miss0 != miss1:
                diffs.append("missing_fields")
            key = f'{g["folder"]}/{g["domain"]}'
            t = times[case][key]
            assert t["n_files"] == g["files"]
            assert t["first"] == g["first"] and t["last"] == g["last"]
            tstep = ";".join(str(x) for x in t["times_step_min"])
            span = (__import__("datetime").datetime.fromisoformat(t["last_times"][1])
                    - __import__("datetime").datetime.fromisoformat(t["first_times"][0])).total_seconds() / 3600
            rows.append(dict(case=case, folder=g["folder"], domain=g["domain"],
                             month=g["month"], files=g["files"],
                             distinct_starts=g["distinct_starts"],
                             first_start=g["first"], last_start=g["last"],
                             grid_west_east=dims["west_east"],
                             grid_south_north=dims["south_north"],
                             bottom_top=dims["bottom_top"], dx_m=attrs["DX"],
                             dy_m=attrs["DY"], map_proj=attrs["MAP_PROJ"],
                             center_lat=attrs["CEN_LAT"], center_lon=attrs["CEN_LON"],
                             stand_lon=attrs["STAND_LON"], truelat1=attrs["TRUELAT1"],
                             truelat2=attrs["TRUELAT2"],
                             bl_pbl_physics=attrs["BL_PBL_PHYSICS"],
                             simulation_start_first=attrs["SIMULATION_START_DATE"],
                             simulation_start_last=s1["attrs"]["SIMULATION_START_DATE"],
                             missing_fields_first=";".join(miss0),
                             missing_fields_last=";".join(miss1),
                             header_diff_fields=";".join(diffs),
                             time_dim_first=t["n_time_first"], time_dim_last=t["n_time_last"],
                             name_step_min=t["name_step_min"], within_file_step_min=tstep,
                             first_file_time0=t["first_times"][0],
                             first_file_time_last=t["first_times"][1],
                             last_file_time0=t["last_times"][0],
                             last_file_time_last=t["last_times"][1],
                             span_hours=round(span, 4)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
