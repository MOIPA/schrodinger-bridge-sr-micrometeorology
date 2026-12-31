"""Read only WRF filenames and optional endpoint headers. Output stays local."""
import argparse
from collections import defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys

NAME = re.compile(r"wrfout_(d\d+)_(\d{4}-\d\d-\d\d_\d\d[:_]\d\d[:_]\d\d)(?:\.nc)?$")
FIELDS = "U V W PHB PH HGT XLAT XLONG COSALPHA SINALPHA U10 V10 Times".split()


def header(path):
    from netCDF4 import Dataset
    with Dataset(path, "r") as ds:
        attrs = {key: str(getattr(ds, key, "unknown")) for key in
                 "DX DY MAP_PROJ CEN_LAT CEN_LON STAND_LON TRUELAT1 TRUELAT2 SIMULATION_START_DATE BL_PBL_PHYSICS".split()}
        return dict(attrs=attrs, dims={k: len(v) for k, v in ds.dimensions.items()},
                    missing=[k for k in FIELDS if k not in ds.variables])


def inventory(root, headers=False):
    groups = defaultdict(list)
    issues = []

    def failed(exc):
        issues.append(type(exc).__name__)

    for folder, _, files in os.walk(root, onerror=failed, followlinks=False):
        for name in files:
            if not name.startswith("wrfout_"):
                continue
            match = NAME.fullmatch(name)
            if not match:
                issues.append("unparsed_name")
                continue
            dom, stamp = match.groups()
            try:
                date = datetime.strptime(stamp.replace(":", "_"), "%Y-%m-%d_%H_%M_%S")
            except ValueError:
                issues.append("invalid_date")
                continue
            groups[str(Path(folder).relative_to(root)), dom, stamp[:7]].append(
                (date.isoformat(), Path(folder) / name))
    rows = []
    for (folder, dom, month), entries in sorted(groups.items()):
        entries.sort()
        stamps = {t for t, _ in entries}
        row = dict(folder=folder, domain=dom, month=month, files=len(entries),
                   distinct_starts=len(stamps), first=entries[0][0], last=entries[-1][0])
        if headers:
            row["samples"] = []
            for _, path in dict.fromkeys([entries[0], entries[-1]]):
                try:
                    row["samples"].append(header(path))
                except Exception as exc:
                    failed(exc)
                    row["samples"].append({"error": type(exc).__name__})
        rows.append(row)
    return dict(groups=rows, issues={k: issues.count(k) for k in sorted(set(issues))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--headers", action="store_true")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error("WRF root unavailable")
    result = inventory(args.root, args.headers)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    sys.exit(2 if result["issues"] or not result["groups"] else 0)
