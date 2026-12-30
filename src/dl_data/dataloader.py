import glob
import typing
from logging import getLogger

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.dl_config.base_config import BaseDataloaderConfig, BaseDatasetConfig
from src.dl_data.block_split import split_paths_by_manifest
from src.dl_data.dataset_2d_residual_tm2m import (
    Dataset2dResidualTemperature2m,
    Dataset2dResidualTemperature2mConfig,
)
from src.dl_data.dataset_2d_tm2m import (
    Dataset2dTemperature2m,
    Dataset2dTemperature2mConfig,
)
from src.dl_data.dataset_3d_wind import Dataset3dWind
from src.dl_data.dataset_wind_canvas import DatasetWindCanvas, DatasetWindCanvasConfig
from src.dl_data.dataset_temporal_canvas import DatasetTemporalCanvas
from src.utils.random_seed_helper import get_torch_generator, seed_worker

logger = getLogger()

# 该节点上 torch 的 pin_memory 线程与多 worker 偶发崩
# ("Pin memory thread exited unexpectedly"),置 DL_PIN_MEMORY=0 关闭;
# 默认开启,已有实验行为不变。
_PIN_MEMORY = __import__("os").environ.get("DL_PIN_MEMORY", "1") == "1"
# 阶段8:每个 epoch 重建 worker 会触发 shm 句柄竞态(epoch 边界处 
# "could not unlink / unable to open shared memory object");
# 置 DL_PERSISTENT_WORKERS=1 让 worker 跨 epoch 常驻,默认关闭不改既有行为。
_PERSISTENT_WORKERS = __import__("os").environ.get("DL_PERSISTENT_WORKERS", "0") == "1"
# 阶段8 排查:/dev/shm 句柄在多 worker 下偶发丢失(详见 stage8 报告 §9)。
# 置 DL_NUMPY_COLLATE=1 时,collate 后把 Tensor 转成 numpy,worker→main 走普通
# pickle 管道,不再依赖 torch 的 shared-memory 文件;optimize_reg 收到 numpy
# batch 时再 from_numpy 还原。数值、顺序、shape 与默认 collate 完全一致。
_NUMPY_COLLATE = __import__("os").environ.get("DL_NUMPY_COLLATE", "0") == "1"


def _to_numpy_collate(batch):
    # 注意:不能用 default_collate 再转 numpy —— worker 里 torch.stack 的返回值
    # 是 share_memory 的 storage(实测 is_shared()==True),仍会生成 /dev/shm
    # 的 /torch_* 文件并触发同一种 unlink 崩溃。这里直接在 numpy 上 stack。
    out = {}
    for key in batch[0].keys():
        vals = [b[key] for b in batch]
        if all(isinstance(v, torch.Tensor) for v in vals):
            out[key] = np.stack([v.numpy() for v in vals], axis=0)
        else:
            from torch.utils.data._utils.collate import default_collate

            out[key] = default_collate(vals)
    return out


def make_dataloaders_and_samplers(
    *,
    root_dir: str,
    loader_config: BaseDataloaderConfig,
    dataset_config: BaseDatasetConfig,
    world_size: typing.Union[int, None],
    rank: typing.Union[int, None],
    train_valid_test_kinds: list[str] = ["train", "valid", "test"],
) -> tuple[dict[str, DataLoader], dict[str, DistributedSampler]]:
    #

    if dataset_config.dataset_name == "Dataset2dTemperature2m":
        logger.info(f"{dataset_config.dataset_name=}")
        dataset_initializer = Dataset2dTemperature2m
        extension = "npz"
        assert isinstance(dataset_config, Dataset2dTemperature2mConfig)
    elif dataset_config.dataset_name == "Dataset2dResidualTemperature2m":
        logger.info(f"{dataset_config.dataset_name=}")
        dataset_initializer = Dataset2dResidualTemperature2m
        extension = "npz"
        assert isinstance(dataset_config, Dataset2dResidualTemperature2mConfig)
    elif dataset_config.dataset_name == "Dataset3dWind":
        logger.info(f"{dataset_config.dataset_name=}")
        dataset_initializer = Dataset3dWind
        extension = "npz"
    elif dataset_config.dataset_name == "DatasetWindCanvas":
        logger.info(f"{dataset_config.dataset_name=} temporal={getattr(dataset_config, 'temporal', False)}")
        dataset_initializer = (DatasetTemporalCanvas
                               if getattr(dataset_config, "temporal", False)
                               else DatasetWindCanvas)
        extension = "npz"
        assert isinstance(dataset_config, DatasetWindCanvasConfig)

    else:
        raise NotImplementedError(
            f"Dataset {dataset_config.dataset_name} is not supported."
        )

    data_dir_path = f"{root_dir}/data/DL_data/{loader_config.dl_data_ver}"
    all_file_paths = _get_file_paths(data_dir_path, extension)
    logger.info(
        f"The total files = {len(all_file_paths)}. A part of them is used for training."
    )

    split_manifest = getattr(dataset_config, "split_manifest", None)
    if split_manifest:
        dict_file_paths, unmatched = split_paths_by_manifest(all_file_paths, split_manifest)
        logger.info(
            f"split by manifest {split_manifest}: "
            f"{ {k: len(v) for k, v in dict_file_paths.items()} }, unmatched={len(unmatched)}"
        )
        assert len(unmatched) == 0, "有文件不在 split.json 时间戳清单中"
    else:
        dict_file_paths = _split_paths_into_train_valid_test(
            all_file_paths, loader_config.train_valid_test_ratios
        )

    day_night_filter = getattr(dataset_config, "day_night_filter", "all")
    dict_file_paths = _filter_paths_by_day_night(
        dict_file_paths,
        day_night_filter,
    )

    return _make_dataloaders_and_samplers(
        dataset_initializer=dataset_initializer,
        dict_file_paths=dict_file_paths,
        dataset_config=dataset_config,
        loader_config=loader_config,
        train_valid_test_kinds=train_valid_test_kinds,
        world_size=world_size,
        rank=rank,
    )


def _filter_paths_by_day_night(
    dict_file_paths: dict[str, list[str]],
    day_night_filter: str,
) -> dict[str, list[str]]:
    """Filter file paths by day/night based on swdown value in each npz file."""
    if day_night_filter == "all":
        return dict_file_paths

    day_threshold = 50.0
    night_threshold = 5.0

    for kind, paths in dict_file_paths.items():
        filtered = []
        for p in paths:
            with np.load(p) as data:
                swdown_mean = data["swdown"].mean()
            if day_night_filter == "day" and swdown_mean > day_threshold:
                filtered.append(p)
            elif day_night_filter == "night" and swdown_mean < night_threshold:
                filtered.append(p)
        logger.info(
            f"{kind}: {len(filtered)}/{len(paths)} samples kept after "
            f"day_night_filter={day_night_filter}"
        )
        dict_file_paths[kind] = filtered
    return dict_file_paths


def _split_paths_into_train_valid_test(
    paths: list[str], train_valid_test_ratios: list[float]
) -> dict[str, list[str]]:
    #
    logger.debug(f"train, valid, test ratios = {train_valid_test_ratios}")

    assert len(train_valid_test_ratios) == 3  # train, valid, test, three ratios
    assert sum(train_valid_test_ratios) == 1.0
    assert all([r > 0 for r in train_valid_test_ratios])

    test_size = train_valid_test_ratios[-1]
    _paths, test_paths = train_test_split(paths, test_size=test_size, shuffle=False)

    valid_size = train_valid_test_ratios[1] / (
        train_valid_test_ratios[0] + train_valid_test_ratios[1]
    )
    train_paths, valid_paths = train_test_split(
        _paths, test_size=valid_size, shuffle=False
    )

    assert set(train_paths).isdisjoint(set(valid_paths))
    assert set(train_paths).isdisjoint(set(test_paths))
    assert set(valid_paths).isdisjoint(set(test_paths))

    logger.debug(
        f"train: {len(train_paths)}, valid: {len(valid_paths)}, test: {len(test_paths)}"
    )

    return {"train": train_paths, "valid": valid_paths, "test": test_paths}


def _get_file_paths(data_dir_path: str, extension: str) -> list[str]:
    #
    if extension is not None:
        return sorted([p for p in glob.glob(f"{data_dir_path}/*.{extension}")])
    else:
        return sorted([p for p in glob.glob(f"{data_dir_path}/*")])


def _make_dataloaders_and_samplers(
    *,
    dict_file_paths: dict[str, list[str]],
    dataset_initializer,
    dataset_config: BaseDatasetConfig,
    loader_config: BaseDataloaderConfig,
    train_valid_test_kinds: list[str],
    world_size: typing.Union[int, None],
    rank: typing.Union[int, None],
    **kwargs,
):
    logger.debug(f"world_size = {world_size}, rank = {rank}")

    if world_size is not None and rank is not None:
        assert isinstance(rank, int)
        assert (
            loader_config.batch_size % world_size == 0
        ), "batch_size % world_size /= 0."

    dict_dataloaders: dict[str, DataLoader] = {}
    dict_samplers: dict[str, DistributedSampler] = {}

    for kind in train_valid_test_kinds:
        logger.debug(f"\n{kind} dataloader and sampler is being made:")
        dataset = dataset_initializer(
            file_paths=dict_file_paths[kind],
            config=dataset_config,
        )

        if world_size is None:
            dict_dataloaders[kind] = DataLoader(
                dataset,
                batch_size=loader_config.batch_size,
                drop_last=(True if kind == "train" else False),
                shuffle=(True if kind == "train" else False),
                pin_memory=_PIN_MEMORY,
                num_workers=loader_config.num_workers,
                persistent_workers=(_PERSISTENT_WORKERS and loader_config.num_workers > 0),
                worker_init_fn=seed_worker,
                generator=get_torch_generator(),
                collate_fn=_to_numpy_collate if _NUMPY_COLLATE else None,
            )
            logger.info(
                f"{kind}: dataset size = {len(dict_dataloaders[kind].dataset)}, batch num = {len(dict_dataloaders[kind])}\n"
            )

        else:
            dict_samplers[kind] = DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                seed=loader_config.seed,
                shuffle=(True if kind == "train" else False),
                drop_last=(True if kind == "train" else False),
            )

            dict_dataloaders[kind] = DataLoader(
                dataset,
                sampler=dict_samplers[kind],
                batch_size=loader_config.batch_size // world_size,
                pin_memory=_PIN_MEMORY,
                num_workers=loader_config.num_workers,
                persistent_workers=(_PERSISTENT_WORKERS and loader_config.num_workers > 0),
                worker_init_fn=seed_worker,
                generator=get_torch_generator(),
                drop_last=(True if kind == "train" else False),
                collate_fn=_to_numpy_collate if _NUMPY_COLLATE else None,
            )

            if rank == 0:
                logger.debug(
                    f"{kind}: dataset size = {len(dict_dataloaders[kind].dataset)}, batch num = {len(dict_dataloaders[kind])}"
                )
    return dict_dataloaders, dict_samplers
