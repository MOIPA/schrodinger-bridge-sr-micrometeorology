# -*- coding: utf-8 -*-
"""阶段0(导师大纲)T0.6:按 split.json 的时间戳清单做块级划分(替代 shuffle=False 尾部切分)。"""
import json
import os
import re

_STAMP = re.compile(r'_(\d{8})T(\d{2})(\d{2})(\d{2})\.npz$')


def _hour_key(basename):
    """'f_<scheme>_YYYYMMDDTHHMMSS.npz' -> 'YYYY-MM-DDTHH'(与 split.json hours 同口径)。

    注意 group(2) 是小时、group(3) 是分钟:曾误把分钟当小时,导致 :10/:20 帧被
    划进第 10/20 小时、:30/:40/:50 帧全部落空。
    """
    m = _STAMP.search(os.path.basename(basename))
    if not m:
        return None
    return '{}-{}-{}T{}'.format(m.group(1)[:4], m.group(1)[4:6], m.group(1)[6:8], m.group(2))


def split_paths_by_manifest(paths, manifest_path):
    """Partition by UTC hour. Only explicitly embargoed hours may be skipped."""
    with open(manifest_path) as f:
        manifest = json.load(f)
    out = {'train': [], 'valid': [], 'test': []}
    owner = {}
    for kind, hours in manifest['hours'].items():
        if kind not in out:
            raise ValueError(f"Unexpected split: {kind}")
        for stamp in hours:
            key = stamp[:13]
            if key in owner and owner[key] != kind:
                raise ValueError(f"Hour belongs to multiple splits: {key}")
            owner[key] = kind
    excluded = {h[:13] for h in manifest.get('excluded_hours', [])}
    conflict = excluded.intersection(owner)
    if conflict:
        raise ValueError(f"Excluded hour assigned to a split: {min(conflict)}")
    unmatched = []
    for path in paths:
        key = _hour_key(path)
        if key in owner:
            out[owner[key]].append(path)
        elif key not in excluded:
            unmatched.append(path)
    return out, unmatched
