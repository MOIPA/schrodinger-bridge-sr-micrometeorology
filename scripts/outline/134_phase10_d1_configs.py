#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 10 round 2 D1: derive four isolated 27 km fold configs from the frozen config.

The base YAML is copied verbatim except for statics_dir / normalize_json / split_manifest.
The output filename carries a new unique stem so the canonical training script writes a
new run dir and cannot resume an old checkpoint.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "configs/深圳/phase4/config_wind_canvas_p4_27to1_reg.yml"
OUT = ROOT / "configs/深圳/phase10_round2"
REMOTE = "/data/users/tangziqing/sbr/phase10_round2/folds"


def main():
    text = BASE.read_text()
    for fold in range(1, 5):
        s = text
        old_static = "statics_dir: /data/users/tangziqing/sbr/prepare_npz_outline_static_d01"
        old_norm = "normalize_json: null"
        old_split = "split_manifest: /data/users/tangziqing/sbr/prepare_npz_outline_static_d01/split.json"
        assert s.count(old_static) == 1 and s.count(old_norm) == 1 and s.count(old_split) == 1
        s = s.replace(old_static, f"statics_dir: {REMOTE}/fold{fold}/static")
        s = s.replace(old_norm, f"normalize_json: {REMOTE}/fold{fold}/static/normalize_config.json")
        s = s.replace(old_split, f"split_manifest: {REMOTE}/fold{fold}/static/split.json")
        header = (
            f"# Phase 10 round 2 D1 fold {fold}: derived from configs/深圳/phase4/"
            "config_wind_canvas_p4_27to1_reg.yml\n"
            f"# unique stem -> data/DL_result/ExperimentSchrodingerBridgeWindCanvas/"
            f"config_wind_canvas_p4_27to1_reg_p10r2_fold{fold}\n"
        )
        d = OUT / f"fold{fold}"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"config_wind_canvas_p4_27to1_reg_p10r2_fold{fold}.yml").write_text(header + s)
        print("wrote", d)


if __name__ == "__main__":
    main()
