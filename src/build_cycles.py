#!/usr/bin/env python3
"""构建涨停周期池 track_pool_v2。

在原脚本基础上补全了被省略的数据读取与指标计算，并做如下修正：
  1. 路径基于项目根目录，输入可通过 --input 指定；
  2. 补全 preClose / open / high / low 的兼容处理与 hit 所需标记；
  3. 修复相邻入池段的周期重叠：新周期起点不早于上一周期结束点之后；
  4. 汇总结果即使为空也会写出带列名的 parquet；
  5. 增加 --clean 用于清理旧的 by_cycle 产物，避免残留文件混入；
  6. 增加必要列校验和清晰的运行统计。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .build_index import PROJECT_ROOT, add_limit_ratio, load_daily, locate_input
except ImportError:  # 直接以脚本方式运行：python src/build_cycles.py
    from build_index import PROJECT_ROOT, add_limit_ratio, load_daily, locate_input

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "track_pool_v2"

SUMMARY_COLUMNS = [
    "code", "cycle_id", "start_date", "confirm_date", "end_date",
    "duration", "days_before_confirm", "max_roll_hit",
    "final_cum_pct_from_start", "final_cum_pct_from_confirm", "file",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建涨停周期池 track_pool_v2")
    parser.add_argument("--input", type=Path, default=None,
                        help="主日线 parquet；不指定则按默认候选路径查找")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT,
                        help="输出根目录（默认 <项目根>/track_pool_v2）")
    parser.add_argument("--window", type=int, default=10, help="滚动窗口（交易日）")
    parser.add_argument("--threshold", type=int, default=3, help="入池所需 hit 次数")
    parser.add_argument("--tol", type=float, default=0.01, help="涨跌幅容差（百分点）")
    parser.add_argument("--st-change-date", type=str, default="2026-07-06",
                        help="ST 涨跌幅限制由 5%% 调整为 10%% 的起始日期")
    parser.add_argument("--clean", action="store_true",
                        help="运行前清空 by_cycle 目录下的旧 parquet")
    return parser.parse_args()


def add_flag_columns(df: pd.DataFrame, tol: float, st_change_date: pd.Timestamp) -> pd.DataFrame:
    """补全原脚本中省略的指标计算。"""
    df = df.copy()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    pct = pd.to_numeric(df["pctChg"], errors="coerce")
    df["limit_ratio"] = add_limit_ratio(df, st_change_date)

    if "preClose" in df.columns:
        preclose = pd.to_numeric(df["preClose"], errors="coerce")
    elif "preclose" in df.columns:
        preclose = pd.to_numeric(df["preclose"], errors="coerce")
    else:
        preclose = (df["close"] / (1 + pct / 100.0)).replace([np.inf, -np.inf], np.nan)
    df["preClose"] = preclose

    if all(c in df.columns for c in ("open", "high", "low")):
        opn = pd.to_numeric(df["open"], errors="coerce")
        high = pd.to_numeric(df["high"], errors="coerce")
        low = pd.to_numeric(df["low"], errors="coerce")
        df["high_pct"] = (high / preclose - 1) * 100
        df["low_pct"] = (low / preclose - 1) * 100
    else:
        print("警告：缺少 open/high/low 列，盘中触及涨跌停与一字板标记退化为按收盘价判断。")
        opn = high = low = df["close"]
        df["high_pct"] = pct
        df["low_pct"] = pct

    trading = df["tradestatus"] == "1"

    # 涨跌停价按分四舍五入后比较，容差与 kline_color / kline_desc 的半分钱一致。
    # 百分比容差会漏判边界（如 preClose=27.83 跌停价 25.05，low=25.05 却 low_pct=-9.989%）。
    up_price = (preclose * (1 + df["limit_ratio"])).round(2)
    down_price = (preclose * (1 - df["limit_ratio"])).round(2)
    price_tol = 0.005

    df["ever_limit_up"] = (high >= up_price - price_tol) & trading
    df["ever_limit_down"] = (low <= down_price + price_tol) & trading
    df["close_limit_up"] = (df["close"] >= up_price - price_tol) & trading
    df["close_limit_down"] = (df["close"] <= down_price + price_tol) & trading

    same_ohlc = (opn == high) & (high == low) & (low == df["close"])
    df["one_word_up"] = same_ohlc & (df["close"] >= up_price - price_tol) & trading
    df["one_word_down"] = same_ohlc & (df["close"] <= down_price + price_tol) & trading

    df["hit"] = (df["ever_limit_up"] | df["ever_limit_down"]) & trading
    return df


def build(args: argparse.Namespace) -> None:
    daily_path = locate_input(args.input)
    print(f"读取主日线：{daily_path}")

    df = load_daily(daily_path)
    df = df[df["code"].str.startswith(("sh.6", "sz.0", "sz.3"))].copy()
    df = add_flag_columns(df, args.tol, pd.Timestamp(args.st_change_date))
    df = df.sort_values(["code", "date"]).reset_index(drop=True)

    df["roll_hit"] = df.groupby("code")["hit"].transform(
        lambda s: s.rolling(args.window, min_periods=args.window).sum()
    )
    df["in_pool"] = (df["roll_hit"] >= args.threshold).fillna(False)

    output_root: Path = args.output_root.resolve()
    by_cycle_dir = output_root / "by_cycle"
    by_cycle_dir.mkdir(parents=True, exist_ok=True)
    if args.clean:
        removed = 0
        for old in by_cycle_dir.glob("*.parquet"):
            old.unlink()
            removed += 1
        print(f"已清理旧周期文件：{removed} 个")

    print("构建周期...")
    all_summaries = []

    for code, g in df.groupby("code", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        if n < args.window:
            continue

        hits = g["hit"].to_numpy(dtype=bool)
        in_pool = g["in_pool"].fillna(False).to_numpy(dtype=bool)

        prev_in_pool = np.concatenate([[False], in_pool[:-1]])
        confirm_idxs = np.flatnonzero(in_pool & ~prev_in_pool)
        if len(confirm_idxs) == 0:
            continue

        prev_end_idx = -1
        for cid, confirm_idx in enumerate(confirm_idxs, start=1):
            win_start = max(0, confirm_idx - (args.window - 1))
            win_hits = hits[win_start:confirm_idx + 1]
            hit_pos = np.flatnonzero(win_hits)
            if len(hit_pos) == 0:
                continue

            # 修正：新周期不得与上一周期重叠
            start_idx = max(win_start + hit_pos[0], prev_end_idx + 1)
            if start_idx > confirm_idx:
                continue

            end_idx = n - 1
            for j in range(confirm_idx + 1, n):
                if not in_pool[j]:
                    end_idx = j
                    break

            cycle_df = g.iloc[start_idx:end_idx + 1].copy().reset_index(drop=True)
            start_date = g.iloc[start_idx]["date"]
            confirm_date = g.iloc[confirm_idx]["date"]
            end_date = g.iloc[end_idx]["date"]

            cycle_df["cycle_id"] = cid
            cycle_df["start_date"] = start_date
            cycle_df["confirm_date"] = confirm_date
            cycle_df["end_date"] = end_date
            cycle_df["days_since_start"] = np.arange(len(cycle_df))
            cycle_df["days_since_confirm"] = cycle_df["days_since_start"] - (confirm_idx - start_idx)

            base_close = g.iloc[start_idx]["close"]
            confirm_close = g.iloc[confirm_idx]["close"]
            if pd.notna(base_close) and base_close > 0:
                cycle_df["cum_pct_from_start"] = (cycle_df["close"] / base_close - 1) * 100
            else:
                cycle_df["cum_pct_from_start"] = np.nan
            if pd.notna(confirm_close) and confirm_close > 0:
                cycle_df["cum_pct_from_confirm"] = (cycle_df["close"] / confirm_close - 1) * 100
            else:
                cycle_df["cum_pct_from_confirm"] = np.nan

            cycle_df["is_start"] = cycle_df["days_since_start"] == 0
            cycle_df["is_confirm"] = cycle_df["days_since_start"] == (confirm_idx - start_idx)
            cycle_df["is_end"] = cycle_df["days_since_start"] == len(cycle_df) - 1

            safe_code = str(code).replace(".", "_").replace("/", "_")
            fp = by_cycle_dir / f"{safe_code}_{cid:03d}.parquet"
            cycle_df.to_parquet(fp, engine="pyarrow", compression="snappy", index=False)

            all_summaries.append({
                "code": code,
                "cycle_id": cid,
                "start_date": start_date,
                "confirm_date": confirm_date,
                "end_date": end_date,
                "duration": len(cycle_df),
                "days_before_confirm": confirm_idx - start_idx,
                "max_roll_hit": cycle_df["roll_hit"].max(),
                "final_cum_pct_from_start": cycle_df["cum_pct_from_start"].iloc[-1],
                "final_cum_pct_from_confirm": cycle_df["cum_pct_from_confirm"].iloc[-1],
                "file": fp.name,
            })
            prev_end_idx = end_idx

    summary_df = pd.DataFrame(all_summaries, columns=SUMMARY_COLUMNS)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(["confirm_date", "code", "cycle_id"]).reset_index(drop=True)
    summary_file = output_root / "cycles_summary.parquet"
    summary_df.to_parquet(summary_file, engine="pyarrow", compression="snappy", index=False)

    print(f"周期汇总：{summary_file}，共 {len(summary_df)} 个周期")
    if not summary_df.empty:
        print(f"涉及股票：{summary_df['code'].nunique()} 只")
        print(f"持续天数：均值 {summary_df['duration'].mean():.1f}，"
              f"最长 {summary_df['duration'].max()}，最短 {summary_df['duration'].min()}")
        print("\n最近 5 个周期：")
        print(summary_df.tail(5).to_string(index=False))


if __name__ == "__main__":
    build(parse_args())
