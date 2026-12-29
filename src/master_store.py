#!/usr/bin/env python3
"""主日线 parquet 按月分区读写。

按自然月份分区存储，每个交易日只落在一个文件里：
  data/master/2024-09.parquet
  data/master/2024-10.parquet
  ...
  data/master/_manifest.json

设计要点：
  - 日常追加只影响当月分区（约 3~8MiB），历史月份字节不动，git 增量小；
  - write_master 逐月与现有分区比对，内容未变则跳过写盘（差异写入）；
  - 派生列按全历史计算，因此跨月 rolling/streak 不会因分区而失真；
  - read_master 同时兼容旧的行数分片（A股日线...parquet、_2、_3…），
    调用方仍可传入单个 .parquet 路径。
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MASTER_DIR = PROJECT_ROOT / "data" / "master"
LEGACY_MASTER_PARQUET = PROJECT_ROOT / "A股日线_2024-09-24_至今_不复权.parquet"
MANIFEST_NAME = "_manifest.json"

# 旧行数分片模式（仅当调用方显式传入 .parquet 文件时沿用）
CHUNK_ROWS = 1_450_000


def _part_path(base: Path, idx: int) -> Path:
    if idx == 1:
        return base
    return base.with_name(f"{base.stem}_{idx}{base.suffix}")


def resolve_master(path: Path) -> Path:
    """兼容旧入口：若传入的旧主文件路径已迁移到分区目录，则自动指向分区目录。"""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        if path.exists():
            return path
        if path.resolve() == LEGACY_MASTER_PARQUET.resolve() and DEFAULT_MASTER_DIR.is_dir():
            return DEFAULT_MASTER_DIR
        return path
    return path


def list_parts(path: Path) -> list[Path]:
    """返回主日线已有分区/分片（按时间或序号升序）；不存在时返回空列表。"""
    path = resolve_master(path)
    if path.is_dir():
        return sorted(path.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9].parquet"))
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


def read_master(path: Path, columns: list[str] | None = None,
                start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """读取主日线并拼接；目录按月分区时按 start/end 跳过无关月份文件。

    start/end 为 YYYY-MM-DD 日期字符串，按月份包含边界裁剪分区列表。
    """
    resolved = resolve_master(path)
    parts = list_parts(resolved)
    if resolved.is_dir() and (start or end):
        lo = str(pd.Timestamp(start).to_period("M")) if start else None
        hi = str(pd.Timestamp(end).to_period("M")) if end else None
        parts = [p for p in parts
                 if (lo is None or p.stem >= lo) and (hi is None or p.stem <= hi)]
    if not parts:
        if start or end:
            return pd.DataFrame(columns=columns or [])
        raise FileNotFoundError(path)
    frames = [pd.read_parquet(p, columns=columns) for p in parts]
    if len(frames) == 1:
        return frames[0]
    return pd.concat(frames, ignore_index=True)


def _normalize_compare(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame | None:
    """把读取到的分区规范到与待写 DataFrame 相同的列序与时基，便于逐值比对。"""
    if set(df.columns) != set(cols):
        return None
    out = df[cols].reset_index(drop=True)
    for c in cols:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = pd.to_datetime(out[c]).astype("datetime64[ns]")
    return out


def _frame_equal(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    if list(left.columns) != list(right.columns) or len(left) != len(right):
        return False
    try:
        pd.testing.assert_frame_equal(
            left.reset_index(drop=True), right.reset_index(drop=True),
            check_dtype=False, check_index_type=False, check_column_type=False,
            check_exact=True, check_categorical=False,
        )
        return True
    except AssertionError:
        return False


def _write_atomic(df: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    df.to_parquet(tmp, engine="pyarrow", compression="snappy", index=False)
    tmp.replace(target)


def _backup_files(files: list[Path], backup_dir: Path, prefix: str) -> Path:
    """只备份本次会被覆盖的分区到 <backup_dir>/<prefix>/。"""
    dst_dir = backup_dir / prefix
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in files:
        shutil.copy2(src, dst_dir / src.name)
    return dst_dir


def _write_partitioned(df: pd.DataFrame, directory: Path,
                       backup_dir: Path | None, backup_prefix: str | None) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    cols = list(df.columns)
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["_ym"] = out["date"].dt.strftime("%Y-%m")

    groups = {ym: g.drop(columns=["_ym"]).sort_values(["date", "code"]).reset_index(drop=True)
              for ym, g in out.groupby("_ym", sort=True)}
    for g in groups.values():
        for c in cols:
            if pd.api.types.is_datetime64_any_dtype(g[c]):
                g[c] = pd.to_datetime(g[c]).astype("datetime64[ns]")

    targets = {ym: directory / f"{ym}.parquet" for ym in groups}
    to_write: list[tuple[Path, pd.DataFrame]] = []
    for ym, target in targets.items():
        part = groups[ym]
        if target.exists():
            old = _normalize_compare(pd.read_parquet(target), cols)
            if old is not None and _frame_equal(old, part):
                continue
        to_write.append((target, part))

    if backup_dir is not None and backup_prefix:
        _backup_files([t for t, _ in to_write if t.exists()], backup_dir, backup_prefix)
    written: list[Path] = []
    for target, part in to_write:
        _write_atomic(part, target)
        written.append(target)

    # 清理不再存在的月份分区与残留临时文件
    for old in directory.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9].parquet"):
        if old not in targets.values():
            old.unlink()
    for tmp in directory.glob("*.tmp"):
        tmp.unlink()

    manifest = {
        "rows": int(len(out)),
        "date_min": out["date"].min().strftime("%Y-%m-%d") if len(out) else None,
        "date_max": out["date"].max().strftime("%Y-%m-%d") if len(out) else None,
        "columns": cols,
        "parts": [{"file": p.name, "rows": int(len(groups[ym])),
                   "date_min": groups[ym]["date"].min().strftime("%Y-%m-%d"),
                   "date_max": groups[ym]["date"].max().strftime("%Y-%m-%d")}
                  for ym, p in targets.items()],
    }
    manifest_path = directory / MANIFEST_NAME
    old_manifest = None
    if manifest_path.exists():
        try:
            old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old_manifest = None
    if old_manifest != manifest:
        tmp = manifest_path.with_name(manifest_path.name + ".tmp")
        tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(manifest_path)
    return written


def _write_legacy(df: pd.DataFrame, path: Path, chunk_rows: int,
                  backup_dir: Path | None, backup_prefix: str | None) -> list[Path]:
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
    if backup_dir is not None and backup_prefix:
        _backup_files([p for _, p in temps if p.exists()], backup_dir, backup_prefix)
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


def write_master(df: pd.DataFrame, path: Path,
                 chunk_rows: int = CHUNK_ROWS,
                 backup_dir: Path | None = None,
                 backup_prefix: str | None = None) -> list[Path]:
    """写入主日线；目录路径按月分区差异写入，.parquet 路径沿用旧分片模式。

    返回本次实际写入的文件列表（内容未变的分区会被跳过）。
    若指定 backup_dir/backup_prefix，仅备份本次被覆盖的文件到 <backup_dir>/<prefix>/。
    """
    path = resolve_master(path)
    if path.suffix.lower() == ".parquet":
        return _write_legacy(df, path, chunk_rows, backup_dir, backup_prefix)
    return _write_partitioned(df, path, backup_dir, backup_prefix)


def backup_master(path: Path, backup_dir: Path, prefix: str,
                  parts: list[Path] | None = None) -> Path:
    """备份主日线分区到 <backup_dir>/<prefix>/；parts 不传则备份全部分区。"""
    files = parts if parts is not None else list_parts(path)
    return _backup_files(files, backup_dir, prefix)
