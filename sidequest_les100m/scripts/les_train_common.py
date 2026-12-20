# -*- coding: utf-8 -*-
"""sidequest_les100m 训练/评估公共库(在服务器仓库根目录运行)。

职责:
1. importlib 加载 sidequest 副本数据集 sidequest_les100m/src/dl_data/dataset_wind_canvas.py
   (主线 src.dl_data.dataset_wind_canvas 的复制派生,lesmyj 白名单 + 10 分钟帧);
   主线其余模块(src.dl_model / src.dl_train / src.dl_config)零改动直接 import。
2. 提供 load_les100m_config:与主线 load_config("ExperimentSchrodingerBridgeWindCanvas")
   同构,但 data 段用 sidequest 的 DatasetWindCanvasConfig(lesmyj 可通过 __post_init__);
   model 段同样走主线 resolve_model_config(arch 缺省 unet_ddpm_v01)。
3. 提供 make_dataloaders_les100m:主线 make_dataloaders_and_samplers 的 canvas 分支
   复制派生 —— glob 目标目录直接指向 sidequest prepare_npz_les100m/target
   (不动 data/DL_data/ 下主线符号链接),split 用 sidequest split.json manifest,
   DataLoader 参数( pin_memory / worker / generator / drop_last / shuffle)逐条同主线。
"""
import dataclasses
import importlib.util
import os
import pathlib
import sys

SQ_ROOT = pathlib.Path(__file__).resolve().parent.parent          # sidequest_les100m/
REPO = SQ_ROOT.parent                                              # 仓库根
for _p in (str(REPO), str(SQ_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.dl_config.base_config import BaseDataloaderConfig, YamlConfig  # noqa: E402
from src.dl_config.config_loader import resolve_model_config           # noqa: E402
from src.dl_data.block_split import split_paths_by_manifest            # noqa: E402
from src.dl_model.si_follmer.si_follmer_framework import SIFollmerConfig  # noqa: E402
from src.dl_train.exp_moving_ave import TrainEMAConfig                 # noqa: E402
from src.utils.random_seed_helper import get_torch_generator, seed_worker  # noqa: E402
from torch.utils.data import DataLoader                                # noqa: E402

from les_common import OUT_TARGET                                      # noqa: E402

# ---- sidequest 副本数据集(importlib 载入,内部 from src.* 仍指主线) ----
_DS_PATH = SQ_ROOT / "src" / "dl_data" / "dataset_wind_canvas.py"
_spec = importlib.util.spec_from_file_location("les100m_dataset_wind_canvas", str(_DS_PATH))
LES_DS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LES_DS)
DatasetWindCanvas = LES_DS.DatasetWindCanvas
DatasetWindCanvasConfig = LES_DS.DatasetWindCanvasConfig
build_input_channel_names = LES_DS.build_input_channel_names
build_target_channel_names = LES_DS.build_target_channel_names

from typing import Union  # noqa: E402
from src.dl_model.ddpm.unet_ddpm_v01 import UNetDDPMVer01Config       # noqa: E402
from src.dl_model.swinir_arch import SwinIRCanvasConfig               # noqa: E402
ModelConfig = Union[UNetDDPMVer01Config, SwinIRCanvasConfig]

# 主线 p4_27to1_reg 的 input_groups(逐字,V* 五组;A1 通道对齐断言用)
MAINLINE_P4_INPUT_GROUPS = ['coarse_wind_uv', 'coarse_zagl', 'coarse_logz0',
                            'fine_geom', 'coszen']


@dataclasses.dataclass
class Les100mExperimentConfig(YamlConfig):
    """与主线 ExperimentSchrodingerBridgeWindCanvasConfig 同构,data 段换 sidequest 类。"""
    data: DatasetWindCanvasConfig
    loader: BaseDataloaderConfig
    train: TrainEMAConfig
    model: ModelConfig
    si: SIFollmerConfig


def load_les100m_config(config_path: str) -> Les100mExperimentConfig:
    cfg = Les100mExperimentConfig.load(config_path)
    cfg.model = resolve_model_config(cfg.model)
    return cfg


def make_dataloaders_les100m(config, kinds=("train", "valid")):
    """主线 make_dataloaders_and_samplers 的 canvas 分支副本(非分布式)。

    差异仅两处(报告记录):
    - 数据目录:glob sidequest_les100m/prepare_npz_les100m/target(config.loader.dl_data_ver
      仅作日志,不参与路径;主线在该处用 data/DL_data/<dl_data_ver>);
    - 数据集类:sidequest 副本 DatasetWindCanvas(lesmyj + 10 分钟帧)。
    其余(manifest 切分 / pin_memory 环境变量 / seed_worker / generator /
    shuffle / drop_last)逐条同主线。
    """
    all_file_paths = sorted(str(p) for p in pathlib.Path(OUT_TARGET).glob("*.npz"))
    print("les100m target files = {}".format(len(all_file_paths)))
    dict_file_paths, unmatched = split_paths_by_manifest(
        all_file_paths, config.data.split_manifest)
    print("split by manifest: {} , unmatched={}".format(
        {k: len(v) for k, v in dict_file_paths.items()}, len(unmatched)))
    assert len(unmatched) == 0, "有文件不在 split.json 时间戳清单中"

    _pin = os.environ.get("DL_PIN_MEMORY", "1") == "1"
    dict_loaders = {}
    for kind in kinds:
        dataset = DatasetWindCanvas(file_paths=dict_file_paths[kind], config=config.data)
        dict_loaders[kind] = DataLoader(
            dataset,
            batch_size=config.loader.batch_size,
            drop_last=(kind == "train"),
            shuffle=(kind == "train"),
            pin_memory=_pin,
            num_workers=config.loader.num_workers,
            worker_init_fn=seed_worker,
            generator=get_torch_generator(),
        )
        print("{}: dataset size = {}, batch num = {}".format(
            kind, len(dataset), len(dict_loaders[kind])))
    return dict_loaders
