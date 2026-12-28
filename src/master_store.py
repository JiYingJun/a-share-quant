#!/usr/bin/env python3
"""主日线 parquet 分片读写。

GitHub 单文件上限 100MiB，主日线超过该体积后按行均衡拆分为多个文件：
  A股日线_2024-09-24_至今_不复权.parquet     第 1 片
  A股日线_2024-09-24_至今_不复权_2.parquet   第 2 片
  ...
所有读写主日线的脚本统一通过本模块的 read_master / write_master，
调用方仍传入第 1 片路径即可。
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

# 按当前 24 列 snappy 压缩约 64 字节/行，145 万行约 93MB，留出安全余量 <100MiB
CHUNK_ROWS = 1_450_000


def _part_path(base: Path, idx: int) -> Path:
    if idx == 1:
        return base
    return base.with_name(f"{base.stem}_{idx}{base.suffix}")


def list_parts(path: Path) -> list[Path]:
    """返回主日线已有分片（按序号升序）；主路径不存在时返回空列表。"""
    path = Path(path)
    parts: list[Path] = []
    if path.exists():
        parts.append(path)
    i = 2
    while True:
        p = _part_path(path, i)
        if p.exists():
            parts.append(p)
            i += 1
        else:
            break
    return parts


def read_master(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """读取主日线全部分片并拼接为一个 DataFrame。"""
    parts = list_parts(path)
    if not parts:
        raise FileNotFoundError(path)
    frames = [pd.read_parquet(p, columns=columns) for p in parts]
    if len(frames) == 1:
        return frames[0]
    return pd.concat(frames, ignore_index=True)


def write_master(df: pd.DataFrame, path: Path,
                 chunk_rows: int = CHUNK_ROWS) -> list[Path]:
    """按行均衡拆分写入主日线各分片，并清理多余旧分片。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(df)
    n_parts = max(1, math.ceil(n / chunk_rows)) if n else 1
    bounds = np.linspace(0, n, n_parts + 1, dtype=int)
    temps: list[tuple[Path, Path]] = []
    out: list[Path] = []
    for i in range(n_parts):
        lo, hi = int(bounds[i]), int(bounds[i + 1])
        p = _part_path(path, i + 1)
        tmp = p.with_name(p.name + ".tmp")
        df.iloc[lo:hi].to_parquet(tmp, engine="pyarrow", compression="snappy",
                                  index=False)
        temps.append((tmp, p))
        out.append(p)
    for tmp, p in temps:
        tmp.replace(p)
    i = n_parts + 1
    while True:
        p = _part_path(path, i)
        if p.exists():
            p.unlink()
            i += 1
        else:
            break
    return out


def backup_master(path: Path, backup_dir: Path, prefix: str) -> list[Path]:
    """把所有分片备份到 backup_dir，文件名为 <prefix>.parquet、<prefix>_2.parquet…"""
    path = Path(path)
    backup_dir = Path(backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)
    for old in backup_dir.glob(f"{prefix}*.parquet"):
        old.unlink()
    outs: list[Path] = []
    for i, src in enumerate(list_parts(path), 1):
        dst = backup_dir / (f"{prefix}.parquet" if i == 1
                            else f"{prefix}_{i}.parquet")
        shutil.copy2(src, dst)
        outs.append(dst)
    return outs
