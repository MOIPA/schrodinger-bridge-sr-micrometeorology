#!/usr/bin/env python3
"""把配置里的旧集群绝对路径改写成本机的新根目录。

背景:2026-11 从 NJU HPC(LSF)搬到组内服务器 multiscale(Slurm)后,configs/ 下所有
yml 里的 data.* 路径都还是旧集群的 `/fsb/home/yutingwang/ytw_tangzq/...`,直接跑会在
`split_paths_by_manifest` 里报 FileNotFoundError。这里只做**前缀替换**,不动其它键。

用法:
    python ops/slurm/fix_config_paths.py --root /data/users/tangziqing/sbr [--write]

默认只打印将改动的行(--dry),加 --write 才落盘。

2026-11-10 T4.3 补丁:原来只扫 `configs/`,漏了 `sidequest_scale3x/configs/`
(phase3_arch 下 7 个文件里 5 个仍带旧前缀),导致 sq3to1_w 臂在新服务器上直接
FileNotFoundError。现在默认扫两者,可用 --dirs 指定(逗号分隔,相对当前目录)。
"""
import argparse
import pathlib
import re

OLD = "/fsb/home/yutingwang/ytw_tangzq/schrodinger-bridge-sr-micrometeorology"
DEFAULT_DIRS = "configs,sidequest_scale3x/configs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="新机器上仓库的绝对路径")
    ap.add_argument("--dirs", default=DEFAULT_DIRS,
                    help="要扫的目录(逗号分隔,相对当前目录),默认 %s" % DEFAULT_DIRS)
    ap.add_argument("--glob", default="**/*.yml")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    root = pathlib.Path(args.root).resolve()
    hits = 0
    files = 0
    old_b = OLD.encode()
    new_b = str(root).encode()
    targets = []
    missing = []
    for d in [x.strip() for x in args.dirs.split(",") if x.strip()]:
        dp = pathlib.Path(d)
        if not dp.is_dir():
            missing.append(d)
            continue
        targets.extend(sorted(dp.rglob(args.glob.lstrip("*").lstrip("/")))
                       if args.glob.startswith("**/") else sorted(dp.rglob("*.yml")))
    if missing:
        print("[fix-config-paths] 警告:目录不存在,已跳过 {}".format(", ".join(missing)))
    for p in targets:
        # 按字节处理:部分老配置不是 UTF-8(含 GBK 注释),read_text() 会 UnicodeDecodeError
        raw = p.read_bytes()
        if old_b not in raw:
            continue
        files += 1
        n = raw.count(old_b)
        hits += n
        if not args.write:
            print("{}: {} 处旧路径".format(p, n))
        else:
            p.write_bytes(raw.replace(old_b, new_b))
    print("[fix-config-paths] {} 个文件、{} 行,{}".format(
        files, hits, "已改写" if args.write else "未改写(加 --write 落盘)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
