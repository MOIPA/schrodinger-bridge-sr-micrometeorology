# -*- coding: utf-8 -*-
"""42b_gen_t42_multiscale_configs.py — 生成阶段 4 T4.2「多档联合输入」的两个臂配置。

设计(写死,便于复核):
  基座 = `configs/深圳/phase4/config_wind_canvas_p4_3to1_reg.yml`(V* 来自 3 km 粗端)
  唯一变量 = 追加一个更粗档位的风场通道(46 个:u 23 + v 23)
    p4_multi9_uv  : + d02(9 km)
    p4_multi27_uv : + d01(27 km)
  其它一切(model/si/train/loader)逐键不动 ⇒ 与 `sq3to1_reg`(0.4748)可直接配对比较。

为什么只加风、不加 w/θ/PH:
  - 同尺度 W 消融(4b)在 3→1 上是 −0.0053(显著但很小),27→1 上是 +0.0014(不显著);
    先把"多一个尺度"这条主问题单独问出来,别把通道数的效应混进去;
  - 46 通道 / 档 = 213 总通道,训练成本可控(相对 167 通道增加约 1/4)。

用法:
  python scripts/outline/42b_gen_t42_multiscale_configs.py [--write]
不加 --write 只打印将要写入的内容 diff。
"""
import argparse
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(REPO, "configs/深圳/phase4/config_wind_canvas_p4_3to1_reg.yml")
OUTDIR = os.path.join(REPO, "configs/深圳/phase4")

ARMS = [
    # tag, 额外档位 key, 粗端目录, 静态/重网格目录, 说明
    ("p4_multi9_uv", "d09", "prepare_npz_outline_coarse",
     "prepare_npz_outline_static", "9 km(d02)风场 46 通道"),
    ("p4_multi27_uv", "d01", "prepare_npz_outline_coarse_d01",
     "prepare_npz_outline_static_d01", "27 km(d01)风场 46 通道"),
]
ROOT = "/data/users/tangziqing/sbr"


def build(tag, scale, cdir, sdir, desc):
    src = open(BASE, encoding="utf-8").read()
    # 1) 头注释:说明这是多档联合臂(逐行替换基座头)
    head_end = src.index("data:\n")
    header = """# {tag} — 阶段 4 T4.2 多档联合输入(3 km + {desc} -> 1 km)
# 基座: configs/深圳/phase4/config_wind_canvas_p4_3to1_reg.yml(V* 来自 3 km,167 通道)
# 唯一变量: 追加 {scale} 的风场(u/v 各 23 层,共 46 通道)-> 213 通道
# 多档机制: data.extra_coarse + input_groups 里的 "{scale}:coarse_wind_uv"
#           (见 src/dl_data/dataset_wind_canvas.py:带前缀的组一律排在所有无前缀组之后)
# 比较对象: sq3to1_reg(同 V*、同 3 km 粗端、167 通道,主指标 0.4748)
""".format(tag=tag, desc=desc, scale=scale)
    body = src[head_end:]
    # 2) data 段:在 split_manifest 之后插入 extra_coarse
    old_key = "  split_manifest: {root}/prepare_npz_outline_static_sq3to1/split.json\n".format(root=ROOT)
    assert old_key in body, "基座 split_manifest 行找不到"
    extra = old_key + """  extra_coarse:
    {scale}:
      coarse_dir: {root}/{cdir}
      statics_dir: {root}/{sdir}
      normalize_json: null
""".format(scale=scale, root=ROOT, cdir=cdir, sdir=sdir)
    body = body.replace(old_key, extra, 1)
    # 3) input_groups 末尾追加带前缀的组
    old_groups = "  input_groups:\n  - coarse_wind_uv\n  - coarse_zagl\n  - coarse_logz0\n  - fine_geom\n  - coszen\n"
    assert old_groups in body, "基座 input_groups 段与预期不符"
    body = body.replace(
        old_groups,
        old_groups + "  - {scale}:coarse_wind_uv\n".format(scale=scale), 1)
    # 4) 通道数 167 -> 213
    assert "  in_channel: 167\n" in body
    body = body.replace("  in_channel: 167\n", "  in_channel: 213\n", 1)
    return header + body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    for tag, scale, cdir, sdir, desc in ARMS:
        text = build(tag, scale, cdir, sdir, desc)
        path = os.path.join(OUTDIR, "config_wind_canvas_{}.yml".format(tag))
        if a.write:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            print("[write] {}".format(path))
        else:
            print("== would write {} ({} 行)".format(path, len(text.splitlines())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
