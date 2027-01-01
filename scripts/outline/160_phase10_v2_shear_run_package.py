#!/usr/bin/env python3
"""Build the de-identified manifest for the frozen Round 37 RUN."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/phase10/v2_shear_run_20270101T101755Z"
OUT = RUN / "manifest.json"

EXTRA_FILES = [
    "commands.sh",
    "docs/phase10/v2_shear_run_report.md",
    "docs/phase10/v2_shear_run_freeze.json",
    "scripts/outline/159_phase10_v2_shear_run_report.py",
    "scripts/outline/160_phase10_v2_shear_run_package.py",
]
EXCLUDE_NAMES = {"train.log", "eval.log", "smoke.log", "manifest.json"}
# Split the literals so this checker does not match its own source text.
PRIVATE_TOKENS = (b"/data" + b"/users/", b"/Users" + b"/", b"tangzi" + b"qing")
WITHHELD_CONFIG_PREFIX = "configs/深圳/phase10_v2_shear_run/"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def add(rel: str, where: dict[str, dict]) -> None:
    path = ROOT / rel
    if not path.is_file():
        raise FileNotFoundError(rel)
    where[rel] = {"path": rel, "sha256": sha256(path), "bytes": path.stat().st_size}


def main() -> None:
    by_path: dict[str, dict] = {}

    freeze = json.loads(
        (ROOT / "docs/phase10/v2_shear_run_freeze.json").read_text(encoding="utf-8")
    )
    withheld = []
    for item in freeze["files"]:
        if item["path"].startswith(WITHHELD_CONFIG_PREFIX):
            withheld.append(item["path"])
            continue
        p = ROOT / item["path"]
        if sha256(p) != item["sha256"] or p.stat().st_size != item["bytes"]:
            raise AssertionError(f"frozen file changed: {item['path']}")
        by_path[item["path"]] = {
            "path": item["path"],
            "sha256": item["sha256"],
            "bytes": item["bytes"],
        }

    for rel in EXTRA_FILES:
        add(rel, by_path)

    for p in sorted(RUN.rglob("*")):
        if not p.is_file() or p.name in EXCLUDE_NAMES:
            continue
        add(p.relative_to(ROOT).as_posix(), by_path)

    bad = []
    for rel in sorted(by_path):
        raw = (ROOT / rel).read_bytes()
        if any(token in raw for token in PRIVATE_TOKENS):
            bad.append(rel)
    if bad:
        raise AssertionError("private token found in manifest candidate: " + ", ".join(bad))

    checks = json.loads((RUN / "v2_shear_run_checks.json").read_text(encoding="utf-8"))
    if checks.get("all_pass") is not True or checks.get("n_checks") != 76:
        raise AssertionError("run checks are not all passing")

    manifest = {
        "role": "phase10 round37 frozen v2-shear four-fold run (de-identified manifest)",
        "branch": "experiment/phase10-v2-shear-run",
        "base_commit": "13ee1857587ad3a3f182839f3cc4dddcb26fd818",
        "execution_commit_before_publication_rewrite": "541c5db22e88990ca40096634ea29b340b5b1b5a",
        "publication_rewrite": (
            "The public branch removes only the four server-path-bearing config files "
            "from history; their hashes and the config diff remain."
        ),
        "manifest_created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "n_files": len(by_path),
        "checks": {"n_checks": checks["n_checks"], "all_pass": checks["all_pass"]},
        "withheld_path_bearing_configs": withheld,
        "withheld_note": (
            "The four derived configs contained cluster-local data paths. "
            "Their hashes and the functional config diff remain public; "
            "the path strings do not."
        ),
        "excluded": [
            "fold*/train.log (server-local paths)",
            "fold*/eval.log",
            "smoke.log",
            "manifest.json (self)",
            "raw WRF fields, weights, predictions (never copied into repository)",
        ],
        "files": [by_path[k] for k in sorted(by_path)],
    }
    OUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT), "files", manifest["n_files"])
    print("manifest_sha256", sha256(OUT))


if __name__ == "__main__":
    main()
