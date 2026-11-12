# -*- coding: utf-8 -*-
"""阶段 5 T5.1:时间降尺度数据集(逐时两端 → 中间 5 帧 10 分钟)。

设计(与空间降尺度严格同源,便于比较):
  * 细端 npz 与 `DatasetWindCanvas` 完全同一批文件(`prepare_npz_outline_fine`),
    10 分钟一帧、每整点起算;本类只是把"单帧"改成"窗口"。
  * 一个窗口 = 整点 t0 与 t0+60min 两帧作条件,中间 t0+10…+50 五帧作目标;
    τ ∈ {1..5} 是"第几个 10 分钟"。
  * y0 = 两端线性插值(LI),即大纲 T5.2 的基线;模型学的是 LI 之上的修正,
    所以 y0 与 y 同标准化空间、可直接算 gain。
  * 通道定义完全复用 `build_target_channel_names`(72 通道:u/v 23 层 + w 24 + u10/v10),
    标准化用细端 σ —— 与空间任务逐位一致。
  * 划分沿用同一个 `split.json`(按整点时间戳),因此 test 的 144 小时与
    `p4_27to1_reg` / `sq3to1_reg` 是同一批时次。

注意(自建项):本数据集**没有**引入任何新数据,只是把已有 10 分钟帧重新组织成
"窗口";粗端/细端的来源、标准化统计量、划分都与阶段 4 相同。
"""
import copy
import dataclasses
import os
import re
import typing

import numpy as np
import torch
from torch.utils.data import Dataset

from src.dl_data.dataset_wind_canvas import DatasetWindCanvas, _parse_stamp

_STAMP = re.compile(r'_(\d{8}T\d{6})\.npz$')


def _shift_stamp(stamp: str, minutes: int) -> str:
    """'20200713T101000' + 10 分钟 -> '20200713T102000'(只做字符串算术,不解析时区)。"""
    from datetime import datetime, timedelta
    t = datetime.strptime(stamp, "%Y%m%dT%H%M%S") + timedelta(minutes=minutes)
    return t.strftime("%Y%m%dT%H%M%S")


class DatasetTemporalCanvas(DatasetWindCanvas):
    """窗口数据集:__getitem__ 随机取 τ;评估时用 frame(idx, τ) 固定取。"""

    def __init__(self, file_paths, config, **kwargs):
        super().__init__(file_paths, config, **kwargs)
        # super() 已把 self.ps 过滤成整点帧;这里补一张"本方案全部帧"的表
        tag = "_" + self.c.scheme + "_"
        self._all = {}
        for p in file_paths:
            if not (p.endswith(".npz") and tag in os.path.basename(p)):
                continue
            st = _parse_stamp(p)
            if st is not None:
                self._all[st] = p
        # 只保留两端与中间帧都齐的窗口
        self.windows = []
        for p in self.ps:
            st = _parse_stamp(p)
            need = [_shift_stamp(st, 10 * k) for k in range(int(self.c.gap_frames) + 1)]
            if all(s in self._all for s in need):
                self.windows.append(need)
        self.tau_choices = list(range(1, int(self.c.gap_frames)))
        # 评估时可以关掉随机裁剪(整张画布上算 RMSE,避免 144 h × 5 帧的抽样噪声)
        self.eval_no_crop = False

    # ---------------------------------------------------------------- 通道
    def target_channel_names(self):
        return super().target_channel_names()

    def input_channel_names(self):
        base = super().target_channel_names()          # 单帧 72 通道
        return (["t0:" + n for n in base] + ["t1:" + n for n in base]
                + ["tau:frac"])                        # τ/6 常数平面,网络据此区分第几帧

    def __len__(self):
        return len(self.windows)

    # ---------------------------------------------------------------- 组装
    def _frame(self, stamp):
        with np.load(self._all[stamp]) as f:
            fine = {k: f[k] for k in f.keys()}
        return self._targets(fine)                     # (72, H, W)

    def frame(self, idx, tau):
        """固定取某一帧:tau ∈ {1..5};返回 dict(x,y,y0,tau) 已裁剪。"""
        need = self.windows[idx]
        a = self._frame(need[0])
        b = self._frame(need[-1])
        y = self._frame(need[tau])
        w = float(tau) / float(int(self.c.gap_frames))
        y0 = (1.0 - w) * a + w * b
        # τ 必须显式进网络:否则同一个 (t0,t1) 对应 5 个不同目标,网络只能学"平均修正"。
        # 用常数平面 τ/6 ∈ {1/6..5/6},与 SI 框架里 gamma 的取值口径一致。
        tau_plane = torch.full((1,) + tuple(a.shape[1:]), w, dtype=a.dtype)
        x = torch.cat([a, b, tau_plane], dim=0)
        parts = [y, y0, x]
        if self.eval_no_crop:
            cropped = torch.cat(parts, dim=0)
        else:
            cropped = self.crop(torch.cat(parts, dim=0))
        n = y.shape[0]
        out = {'y': cropped[:n], 'y0': cropped[n:2 * n], 'x': cropped[2 * n:],
               'tau': torch.tensor(tau, dtype=torch.long)}
        return {k: (torch.nan_to_num(v, float(self.c.missing_value))
                    if torch.is_tensor(v) and v.is_floating_point() else v)
                for k, v in out.items()}

    def __getitem__(self, idx):
        # 训练时每个 epoch 随机 τ:一个窗口提供 5 个样本,数据量 ×5
        tau = int(np.random.randint(1, int(self.c.gap_frames)))
        return self.frame(idx, tau)
