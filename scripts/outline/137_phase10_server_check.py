"""D1 server gate. Build all four real loaders without training or scoring holdout data."""
import argparse
import hashlib
import importlib
import json
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RUN = ROOT / "results/phase10/round2_20261230T095638Z"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def verify_paths(dataset, times, coarse):
    stamps = [datetime.fromisoformat(t).strftime("%Y%m%dT%H%M%S") for t in times]
    require([Path(p).name for p in dataset.ps] == [f"f_myj_{t}.npz" for t in stamps],
            "Actual fine dataset differs from ordered MYJ hourly manifest")
    for t in stamps:
        path = coarse / f"c_myj_{t}.npz"
        require(path.is_file(), path)
    return len(stamps)


def check(fold, ev):
    import torch
    from src.dl_data.dataloader import make_dataloaders_and_samplers
    manifest = json.loads((RUN/"manifest.json").read_text())
    hashes = {x["path"]: x["sha256"] for x in manifest["code"] + manifest["files"]}
    tag = f"p4_27to1_reg_p10r2_fold{fold}"
    cfg, ck = map(Path, ev.tag_paths(tag))
    require(not ck.parent.exists(), f"Existing run, no automatic resume: {ck.parent}")
    require(sha(cfg) == hashes[str(cfg)], cfg)
    config = ev.load_dataset_config(str(cfg))
    require(config.train.seed == 78269 and config.train.epochs == 150, tag)
    static = Path(config.data.statics_dir)
    require(Path(config.data.normalize_json) == static/"normalize_config.json", tag)
    require(Path(config.data.split_manifest) == static/"split.json", tag)
    for name in ["split.json", "normalize_config.json"]:
        frozen = RUN/"d1/folds"/f"fold{fold}"/name
        require(sha(static/name) == hashes[str(frozen.relative_to(ROOT))], static/name)
    stat_sha = sha(static/"statics.npz")
    require(stat_sha == manifest["frozen_input_hashes"]["statics_npz_sha256"],
            f"Check static grid provenance before proceeding: {stat_sha}")
    times = json.loads((static/"split.json").read_text())["hours"]
    loaders, _ = make_dataloaders_and_samplers(
        root_dir=str(ROOT), loader_config=config.loader, dataset_config=config.data,
        world_size=None, rank=None, train_valid_test_kinds=["train", "valid"])
    loaders["test"] = ev.build_loader(ev.load_dataset_config(str(cfg)), "test")
    counts = {}
    for kind, loader in loaders.items():
        ds = loader.dataset
        counts[kind] = verify_paths(ds, times[kind], Path(config.data.coarse_dir))
        require(len(ds.target_channel_names()) == 72 and len(ds.input_channel_names()) == 95, kind)
        if kind != "test":
            sample = ds[0]
            for key, channels in [("y",72), ("y0",72), ("x",95)]:
                require(tuple(sample[key].shape) == (channels,96,112), (kind,key,sample[key].shape))
                require(torch.isfinite(sample[key]).all().item(), (kind,key,"not finite"))
    return dict(fold=fold, tag=tag, config_sha=sha(cfg), static_sha=stat_sha, counts=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(Path.cwd()==ROOT, "Start in the repository root")
    ev = importlib.import_module("84_ensemble_eval")
    checks = [check(f, ev) for f in range(1,5)]
    with args.out.open("x") as f:
        json.dump(checks, f, indent=2)
    print("Real loader checks passed for four folds. No training or test scoring.")


if __name__ == "__main__":
    main()
