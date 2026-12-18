#!/usr/bin/env python3
"""逐日涨停跟踪池。

入池规则（满足其一，取连续在池段的首次触发日 T）：
  1. 两连板：T-1 与 T 均收盘涨停；
  2. 5 个交易日窗口内收盘涨停次数 >= 2（窗口含 T 当日）。

价格基准：
  - 累计涨幅基准 = T 日的 preclose（入池前一个交易日收盘价）；
  - 出池基准 B = P 日的 preclose，P 为 T 之前最近的收盘涨停日。

出池规则（"或"关系，取最早触发日 E）：
  1. 从 T 日起，某日收盘价 < B；
  2. 从 T 日起，连续 HOLD_WINDOW 个交易日未出现
     收盘涨停/盘中曾涨停/收盘跌停/盘中曾跌停 任一信号。

跟踪周期 [T, E]（E 为触发出池当日；未触发则到数据末日），逐日记录 OHLC、
当日涨跌幅、相对入池前收的累计涨幅、涨跌停标记、连板数，形态描述列留空占位。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .build_index import PROJECT_ROOT, load_daily, locate_input
    from .build_cycles import add_flag_columns
    from .kline_desc import describe
    from .kline_color import color_of
except ImportError:  # 脚本方式运行：python src/track_pool.py
    from build_index import PROJECT_ROOT, load_daily, locate_input
    from build_cycles import add_flag_columns
    from kline_desc import describe
    from kline_color import color_of

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "tracking_pool"
DEFAULT_POOL_WINDOW = 5
DEFAULT_HOLD_WINDOW = 10

SUMMARY_COLUMNS = [
    "code", "pool_id", "entry_date", "exit_date", "duration",
    "entry_prev_close", "stop_price", "exit_reason",
    "final_cum_pct", "max_cum_pct", "min_cum_pct",
    "limit_up_days", "ever_limit_up_days", "file",
]

TRACK_COLUMNS = [
    "date", "code", "days_since_entry",
    "open", "high", "low", "close", "preClose", "volume", "amount", "turn",
    "pctChg", "cum_pct_from_entry_prev",
    "close_limit_up", "ever_limit_up", "close_limit_down", "ever_limit_down",
    "one_word_up", "one_word_down", "limit_up_streak",
    "volume_ratio", "limit_up_price", "limit_down_price", "board_streak",
    "pattern_desc", "color_code", "is_entry", "is_exit",
    "entry_date", "exit_date", "entry_prev_close", "stop_price",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="逐日涨停跟踪池")
    parser.add_argument("--input", type=Path, default=None,
                        help="主日线 parquet；不指定则按默认候选路径查找")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT,
                        help="输出根目录（默认 <项目根>/tracking_pool）")
    parser.add_argument("--pool-window", type=int, default=DEFAULT_POOL_WINDOW,
                        help="入池回看交易日数（默认 5）")
    parser.add_argument("--pool-threshold", type=int, default=2,
                        help="回看窗口内收盘涨停次数阈值（默认 2）")
    parser.add_argument("--hold-window", type=int, default=DEFAULT_HOLD_WINDOW,
                        help="无涨跌停信号连续天数阈值（默认 10）")
    parser.add_argument("--tol", type=float, default=0.01, help="涨跌幅容差（百分点）")
    parser.add_argument("--st-change-date", type=str, default="2026-07-06",
                        help="ST 涨跌幅限制由 5%% 调整为 10%% 的起始日期")
    parser.add_argument("--clean", action="store_true", help="运行前清空旧的个股跟踪文件")
    return parser.parse_args()


def compute_entry_mask(g: pd.DataFrame, pool_window: int, pool_threshold: int) -> np.ndarray:
    """入池信号：两连板 或 回看窗口内收盘涨停 >= 阈值，取连续段首次触发。"""
    lu = g["close_limit_up"].to_numpy(dtype=bool)
    n = len(lu)

    two_board = np.zeros(n, dtype=bool)
    two_board[1:] = lu[1:] & lu[:-1]

    roll = pd.Series(lu.astype(int)).rolling(pool_window, min_periods=1).sum().to_numpy()
    five_two = roll >= pool_threshold

    raw_entry = two_board | five_two
    prev = np.concatenate([[False], raw_entry[:-1]])
    return raw_entry & ~prev


def find_stop_price(preclose: np.ndarray, close_limit_up: np.ndarray, entry_idx: int) -> float:
    """P = T 之前最近收盘涨停日，返回 P 日 preclose；无则返回 NaN。"""
    prior = np.flatnonzero(close_limit_up[:entry_idx])
    if len(prior) == 0:
        return np.nan
    return float(preclose[prior[-1]])


def find_exit(signal: np.ndarray, close: np.ndarray, entry_idx: int,
              stop_price: float, hold_window: int) -> tuple[int, str]:
    """从 T 日起检查两个出池条件，返回 (出池索引, 原因)。"""
    n = len(close)
    streak = 0
    for j in range(entry_idx, n):
        # 条件1：收盘价跌破出池基准
        if np.isfinite(stop_price) and close[j] < stop_price:
            return j, "跌破出池基准价"
        # 条件2：连续无涨跌停信号
        if signal[j]:
            streak = 0
        else:
            streak += 1
            if streak >= hold_window:
                return j, f"连续{hold_window}日无涨跌停信号"
    return n - 1, "未出池(数据末日)"


def _row_desc(row) -> str:
    """按 kline_desc 规则生成单日形态描述。"""
    board = "首板" if (row.get("board_streak") or 0) <= 1 else f"{int(row['board_streak'])}板"
    return describe(
        open=row["open"], close=row["close"], high=row["high"], low=row["low"],
        prev_close=row["preClose"], limit_up=row["limit_up_price"],
        limit_down=row["limit_down_price"], volume_ratio=row["volume_ratio"],
        streak=int(row.get("board_streak") or 1), board=board,
    ).text


def _row_color(row) -> str:
    """按 kline_color 规则生成单日颜色代号。"""
    return color_of(
        open=row["open"], high=row["high"], low=row["low"], close=row["close"],
        prev_close=row["preClose"], limit_up=row["limit_up_price"],
        limit_down=row["limit_down_price"], tradestatus=row["tradestatus"],
    ).code


def build_track_for_code(code: str, g: pd.DataFrame, args: argparse.Namespace):
    """对单只股票生成所有跟踪周期。"""
    g = g.sort_values("date").reset_index(drop=True)
    n = len(g)
    if n < 2:
        return [], []

    entry_mask = compute_entry_mask(g, args.pool_window, args.pool_threshold)
    entry_idxs = np.flatnonzero(entry_mask)
    if len(entry_idxs) == 0:
        return [], []

    close = g["close"].to_numpy(dtype=float)
    preclose = g["preClose"].to_numpy(dtype=float)
    lu = g["close_limit_up"].to_numpy(dtype=bool)
    signal = (
        g["close_limit_up"].to_numpy(dtype=bool)
        | g["ever_limit_up"].to_numpy(dtype=bool)
        | g["close_limit_down"].to_numpy(dtype=bool)
        | g["ever_limit_down"].to_numpy(dtype=bool)
    )

    track_frames, summaries = [], []
    prev_exit = -1
    for cid, t in enumerate(entry_idxs, start=1):
        if t <= prev_exit:  # 上一周期尚未结束时不重复入池
            continue

        entry_prev_close = float(preclose[t])  # 入池前一天收盘价
        stop_price = find_stop_price(preclose, lu, int(t))
        e, reason = find_exit(signal, close, int(t), stop_price, args.hold_window)
        prev_exit = e

        seg = g.iloc[t:e + 1].copy().reset_index(drop=True)
        cum = (seg["close"] / entry_prev_close - 1) * 100 if np.isfinite(entry_prev_close) and entry_prev_close > 0 else np.nan

        seg["days_since_entry"] = np.arange(len(seg))
        seg["cum_pct_from_entry_prev"] = cum
        seg["limit_up_streak"] = 0
        lu_seg = seg["close_limit_up"].to_numpy(dtype=bool)
        streak = 0
        for i, v in enumerate(lu_seg):
            streak = streak + 1 if v else 0
            seg.iloc[i, seg.columns.get_loc("limit_up_streak")] = streak

        # 逐日形态描述（kline_desc.describe）与标色（kline_color.color_of）
        seg["pattern_desc"] = seg.apply(_row_desc, axis=1)
        seg["color_code"] = seg.apply(_row_color, axis=1)
        seg["is_entry"] = seg["days_since_entry"] == 0
        seg["is_exit"] = seg["days_since_entry"] == len(seg) - 1
        seg["entry_date"] = g.iloc[t]["date"]
        seg["exit_date"] = g.iloc[e]["date"]
        seg["entry_prev_close"] = entry_prev_close
        seg["stop_price"] = stop_price
        seg["code"] = code

        safe_code = str(code).replace(".", "_").replace("/", "_")
        fp_name = f"{safe_code}_{cid:03d}.parquet"
        seg = seg[[c for c in TRACK_COLUMNS if c in seg.columns]]
        track_frames.append((fp_name, seg))

        summaries.append({
            "code": code,
            "pool_id": cid,
            "entry_date": g.iloc[t]["date"],
            "exit_date": g.iloc[e]["date"],
            "duration": len(seg),
            "entry_prev_close": entry_prev_close,
            "stop_price": stop_price,
            "exit_reason": reason,
            "final_cum_pct": cum.iloc[-1] if pd.notna(cum).any() else np.nan,
            "max_cum_pct": cum.max() if pd.notna(cum).any() else np.nan,
            "min_cum_pct": cum.min() if pd.notna(cum).any() else np.nan,
            "limit_up_days": int(lu_seg.sum()),
            "ever_limit_up_days": int(seg["ever_limit_up"].sum()),
            "file": fp_name,
        })
    return track_frames, summaries


def build(args: argparse.Namespace) -> None:
    daily_path = locate_input(args.input)
    print(f"读取主日线：{daily_path}")
    df = load_daily(daily_path)
    df = df[df["code"].str.startswith(("sh.6", "sz.0", "sz.3"))].copy()
    df = add_flag_columns(df, args.tol, pd.Timestamp(args.st_change_date))
    df = df.sort_values(["code", "date"]).reset_index(drop=True)

    # 形态描述所需派生字段：量比(当日量/前5日均量)、涨停价、跌停价、全局连板数
    df["volume_ratio"] = (
        df.groupby("code")["volume"]
          .transform(lambda s: s / s.shift(1).rolling(5, min_periods=1).mean())
    )
    ratio = df["limit_ratio"] if "limit_ratio" in df.columns else 0.10
    df["limit_up_price"] = (df["preClose"] * (1 + ratio)).round(2)
    df["limit_down_price"] = (df["preClose"] * (1 - ratio)).round(2)
    df["board_streak"] = (
        df.groupby("code")["close_limit_up"]
          .transform(lambda s: s.groupby((~s).cumsum()).cumsum())
    )

    output_root: Path = args.output_root.resolve()
    by_code_dir = output_root / "by_code"
    by_code_dir.mkdir(parents=True, exist_ok=True)
    if args.clean:
        removed = 0
        for old in by_code_dir.glob("*.parquet"):
            old.unlink()
            removed += 1
        print(f"已清理旧跟踪文件：{removed} 个")

    print("构建跟踪池...")
    all_summaries = []
    for code, g in df.groupby("code", sort=False):
        frames, summaries = build_track_for_code(code, g, args)
        for fp_name, seg in frames:
            seg.to_parquet(by_code_dir / fp_name, engine="pyarrow", compression="snappy", index=False)
        all_summaries.extend(summaries)

    summary_df = pd.DataFrame(all_summaries, columns=SUMMARY_COLUMNS)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(["entry_date", "code", "pool_id"]).reset_index(drop=True)
    summary_file = output_root / "tracking_summary.parquet"
    summary_df.to_parquet(summary_file, engine="pyarrow", compression="snappy", index=False)

    print(f"跟踪汇总：{summary_file}，共 {len(summary_df)} 个跟踪周期")
    if not summary_df.empty:
        print(f"涉及股票：{summary_df['code'].nunique()} 只")
        print(f"出池原因分布：\n{summary_df['exit_reason'].value_counts().to_string()}")
        print("\n最近 5 个跟踪周期：")
        print(summary_df.tail(5).to_string(index=False))


if __name__ == "__main__":
    build(parse_args())
