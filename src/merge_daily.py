#!/usr/bin/env python3
"""合并外部 A 股日线到主文件，查缺补漏并补齐派生列。

口径（用户确认）：
  1. 保留两文件全部列（并集）；重叠 (date, code) 以外部文件覆盖；
  2. 本地独有日期缺失的外部派生列现查补算：limit_ratio/high_pct/low_pct、
     ever_limit_up/ever_limit_down/close_limit_up、连板数、vol_ma5、vol_tag、candle、形态；
  3. 同步刷新 a_share_daily_by_date/ 中对应按日缓存，避免后续 download_daily.py 覆盖丢失；
  4. 合并前备份原主文件到 data/backup/。
"""
from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .build_index import PROJECT_ROOT, add_limit_ratio, limit_prices
    from .master_store import read_master, write_master, DEFAULT_MASTER_DIR
except ImportError:
    from build_index import PROJECT_ROOT, add_limit_ratio, limit_prices
    from master_store import read_master, write_master, DEFAULT_MASTER_DIR

DEFAULT_EXTERNAL = Path(
    "/home/kylin/文档/xwechat_files/wxid_3653456527911_adff/msg/file/2026-12/"
    "A股日线_with_flags(2).parquet"
)
DEFAULT_MASTER = DEFAULT_MASTER_DIR
DEFAULT_BY_DATE_DIR = PROJECT_ROOT / "data" / "daily_by_date"
DEFAULT_BACKUP_DIR = PROJECT_ROOT / "data" / "backup"
PRICE_TOL = 0.005
ST_CHANGE_DATE = pd.Timestamp("2026-07-06")

EXT_ONLY_COLS = [
    "ever_limit_up", "ever_limit_down", "close_limit_up",
    "连板数", "candle", "vol_ma5", "vol_tag", "形态",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="合并外部日线并补齐派生列")
    p.add_argument("--external", type=Path, default=DEFAULT_EXTERNAL)
    p.add_argument("--master", type=Path, default=DEFAULT_MASTER)
    p.add_argument("--by-date-dir", type=Path, default=DEFAULT_BY_DATE_DIR)
    p.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP_DIR)
    p.add_argument("--no-by-date", action="store_true", help="不刷新按日缓存")
    return p.parse_args()


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["code"].astype(str)
    for c in ("open", "high", "low", "close", "preclose", "volume", "amount",
              "turn", "pctChg", "high_pct", "low_pct", "limit_ratio", "vol_ma5"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("tradestatus", "isST"):
        if c in df.columns:
            df[c] = df[c].astype(str)
    return df


def fix_suspended(df: pd.DataFrame) -> pd.DataFrame:
    """停牌日规整：OHLC/前收取停牌前最后有效收盘价，派生形态统一标记为「停牌」。"""
    out = df.sort_values(["code", "date"]).reset_index(drop=True).copy()
    tr = out["tradestatus"].astype(str).str.strip().isin(["1", "1.0"])
    sus = ~tr
    if not sus.any():
        return df
    prev_valid = out["close"].where(tr).groupby(out["code"], sort=False).ffill()
    fallback = out["preclose"] if "preclose" in out.columns else out["close"]
    for c in ("open", "high", "low", "close"):
        out.loc[sus, c] = prev_valid[sus].fillna(fallback[sus]).fillna(out.loc[sus, c])
    if "preclose" in out.columns:
        out.loc[sus, "preclose"] = out.loc[sus, "close"]
    for c in ("high_pct", "low_pct"):
        if c in out.columns:
            out.loc[sus, c] = 0.0
    for c in ("vol_tag", "candle", "形态"):
        if c in out.columns:
            out.loc[sus, c] = "停牌"
    return out.sort_values(["date", "code"]).reset_index(drop=True)


def compute_derived(df: pd.DataFrame) -> pd.DataFrame:
    """按外部文件同口径计算全部派生列（价格容差与本项目涨跌停判定一致）。"""
    out = df.sort_values(["code", "date"]).reset_index(drop=True)
    ratio = add_limit_ratio(out, ST_CHANGE_DATE)
    out["limit_ratio"] = ratio
    pre = out["preclose"]
    out["high_pct"] = (out["high"] / pre - 1) * 100
    out["low_pct"] = (out["low"] / pre - 1) * 100

    up, down = limit_prices(pre, ratio)
    tr = out["tradestatus"].astype(str).str.strip().isin(["1", "1.0"])
    clu = (out["close"] >= up - PRICE_TOL) & tr
    cld = (out["close"] <= down + PRICE_TOL) & tr
    out["close_limit_up"] = clu
    out["ever_limit_up"] = (out["high"] >= up - PRICE_TOL) & tr
    out["ever_limit_down"] = (out["low"] <= down + PRICE_TOL) & tr

    def streak(s: pd.Series) -> pd.Series:
        s = s.astype(bool)
        return s.groupby((~s).cumsum()).cumsum().where(s, 0).astype(int)

    out["连板数"] = out.groupby("code", sort=False)["close_limit_up"].transform(streak)
    out["vol_ma5"] = out.groupby("code", sort=False)["volume"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=5).mean())

    vr = out["volume"] / out["vol_ma5"]
    out["vol_tag"] = np.select([vr <= 0.8, vr >= 1.2], ["缩量", "放量"], default="均量")
    op, cl = out["open"], out["close"]
    candle = np.select(
        [(cl > op) & (cl < pre), (cl < op) & (cl > pre), cl > op, cl < op],
        ["假阳", "假阴", "阳", "阴"], default="平")
    out["candle"] = candle
    out["形态"] = out["vol_tag"].astype(str) + out["candle"].astype(str)
    return fix_suspended(out)


def main() -> None:
    args = parse_args()
    ext = normalize(pd.read_parquet(args.external))
    loc = normalize(read_master(args.master))
    print(f"外部：{len(ext):,} 行，{ext['date'].nunique()} 天，{ext['code'].nunique()} 只，{len(ext.columns)} 列")
    print(f"本地：{len(loc):,} 行，{loc['date'].nunique()} 天，{loc['code'].nunique()} 只，{len(loc.columns)} 列")

    cols = list(loc.columns) + [c for c in ext.columns if c not in loc.columns]
    loc = loc[[c for c in cols if c in loc.columns]]
    ext = ext[[c for c in cols if c in ext.columns]]

    loc_keys = set(zip(loc["date"], loc["code"]))
    ext_keys = set(zip(ext["date"], ext["code"]))
    overlap = len(loc_keys & ext_keys)
    print(f"重叠 (date,code)：{overlap:,} 条（外部覆盖）")

    merged = pd.concat([loc, ext], ignore_index=True)
    merged = merged.drop_duplicates(subset=["date", "code"], keep="last")
    merged = merged.sort_values(["date", "code"]).reset_index(drop=True)

    # 本地独有行缺少外部派生列，按同口径现查补算
    need_fill = merged["形态"].isna()
    fill_idx = np.flatnonzero(need_fill.to_numpy())
    print(f"需补齐派生列的行：{len(fill_idx):,}")
    if len(fill_idx):
        calc = compute_derived(merged)
        calc = (calc.set_index(["date", "code"])
                    .reindex(merged.set_index(["date", "code"]).index)
                    .reset_index(drop=True))
        for c in cols:
            if c in calc.columns and (c in EXT_ONLY_COLS or c in ("limit_ratio", "high_pct", "low_pct")):
                merged.loc[fill_idx, c] = calc.loc[fill_idx, c].to_numpy()
    merged["连板数"] = merged["连板数"].astype(int)
    merged = fix_suspended(merged)

    # 仅备份本次将被覆盖的分区，然后差异写入主日线
    args.backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"master_pre_merge_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    written = write_master(merged, args.master,
                           backup_dir=args.backup_dir, backup_prefix=stamp)
    print(f"备份：{args.backup_dir / stamp}（仅 {len(written)} 个变动分区）")
    print(f"主文件：{args.master} → {len(merged):,} 行，{merged['date'].nunique()} 个交易日，"
          f"{merged['code'].nunique()} 只标的，{len(merged.columns)} 列，"
          f"{merged['date'].min().date()} ~ {merged['date'].max().date()}")

    if not args.no_by_date:
        by_dir: Path = args.by_date_dir.resolve()
        by_dir.mkdir(parents=True, exist_ok=True)
        ext_norm = ext.copy()
        ext_norm["date"] = ext_norm["date"].dt.strftime("%Y-%m-%d")
        written = 0
        for d, g in ext_norm.groupby("date"):
            g[[c for c in cols if c in g.columns]].to_parquet(
                by_dir / f"daily_{d.replace('-', '')}.parquet",
                engine="pyarrow", compression="snappy", index=False)
            written += 1
        print(f"刷新按日缓存：{written} 个交易日 → {by_dir}")


if __name__ == "__main__":
    main()
