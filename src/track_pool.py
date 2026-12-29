#!/usr/bin/env python3
"""逐日跟踪池（5 天 2 次触板口径）。

入池规则：
  将触板日（盘中曾涨停或曾跌停）按"相邻间隔 <= 4 个交易日"链式聚成一簇（即 5 个交易日内
  出现 2 次触板）；一簇内触板次数 >= 2 即入池，跟踪起点 T 取该簇的第一个触板日，
  入池日 P 取该簇第 2 次触板日（仅用于默认排序）。
  同一交易日同时触及涨停与跌停只计 1 次。

出池规则：
  信号集 = 收盘涨停 / 盘中曾涨停 / 收盘跌停 / 盘中曾跌停。
  找到跟踪期内最后一个信号日 S，保留至 S + HOLD_WINDOW（默认 5）个交易日，
  第 S + 6 个交易日起剔出；末日仍无 6 连无信号日则跟踪到数据末日。

价格基准：
  - 累计涨幅基准 = T 日的 preClose（首个触板前一交易日收盘价）。

跟踪周期 [T, E]（E 为最后一个在池交易日；未出池则到数据末日），逐日记录 OHLC、
当日涨跌幅、相对入池前收的累计涨幅、涨跌停标记、连板数、形态描述与七色配色代号。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .build_index import PROJECT_ROOT, limit_prices, load_daily, locate_input
    from .build_cycles import add_flag_columns
    from .kline_desc import describe
    from .kline_color import color_of
except ImportError:  # 脚本方式运行：python src/track_pool.py
    from build_index import PROJECT_ROOT, limit_prices, load_daily, locate_input
    from build_cycles import add_flag_columns
    from kline_desc import describe
    from kline_color import color_of

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "tracking_pool"
DEFAULT_POOL_WINDOW = 5     # 触板链式聚类窗口：5 个交易日内 2 次触板（涨停或跌停）
DEFAULT_POOL_THRESHOLD = 2
DEFAULT_HOLD_WINDOW = 5     # 最后信号后保留 5 个交易日，第 6 日剔出

SUMMARY_COLUMNS = [
    "code", "pool_id", "entry_date", "pool_entry_date", "exit_date", "last_signal_date",
    "duration", "entry_prev_close", "stop_price", "exit_reason",
    "final_cum_pct", "max_cum_pct", "min_cum_pct",
    "limit_up_days", "ever_limit_up_days", "file",
]

TRACK_COLUMNS = [
    "date", "code", "days_since_entry",
    "open", "high", "low", "close", "preClose", "volume", "amount", "turn",
    "pctChg", "cum_pct_from_entry_prev",
    "close_limit_up", "ever_limit_up", "close_limit_down", "ever_limit_down",
    "one_word_up", "one_word_down", "limit_up_streak",
    "volume_ratio", "limit_up_price", "limit_down_price", "board_streak", "board_label",
    "pattern_desc", "color_code", "is_entry", "is_exit",
    "entry_date", "pool_entry_date", "exit_date", "entry_prev_close", "stop_price",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="逐日涨停跟踪池")
    parser.add_argument("--input", type=Path, default=None,
                        help="主日线 parquet；不指定则按默认候选路径查找")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT,
                        help="输出根目录（默认 <项目根>/tracking_pool）")
    parser.add_argument("--pool-window", type=int, default=DEFAULT_POOL_WINDOW,
                        help="触板链式聚类窗口交易日数（默认 5，即 5 天 2 次触板）")
    parser.add_argument("--pool-threshold", type=int, default=DEFAULT_POOL_THRESHOLD,
                        help="聚类内触板次数阈值（默认 2，涨停板或跌停板均计）")
    parser.add_argument("--hold-window", type=int, default=DEFAULT_HOLD_WINDOW,
                        help="最后涨跌停信号后保留的交易日数（默认 5，第 6 日剔出）")
    parser.add_argument("--tol", type=float, default=0.01, help="涨跌幅容差（百分点）")
    parser.add_argument("--st-change-date", type=str, default="2026-07-06",
                        help="ST 涨跌幅限制由 5%% 调整为 10%% 的起始日期")
    parser.add_argument("--clean", action="store_true", help="运行前清空旧的个股跟踪文件")
    return parser.parse_args()


def compute_entry_mask(g: pd.DataFrame, pool_window: int, pool_threshold: int) -> np.ndarray:
    """旧口径入池信号：两连板 或 窗口内涨停 >= 阈值。"""
    lu = g["close_limit_up"].to_numpy(dtype=bool)
    n = len(lu)

    two_board = np.zeros(n, dtype=bool)
    two_board[1:] = lu[1:] & lu[:-1]

    roll = pd.Series(lu.astype(int)).rolling(pool_window, min_periods=1).sum().to_numpy()
    five_two = roll >= pool_threshold

    raw_entry = two_board | five_two
    prev = np.concatenate([[False], raw_entry[:-1]])
    return raw_entry & ~prev


def find_episodes(touch: np.ndarray, signal: np.ndarray,
                  pool_window: int = DEFAULT_POOL_WINDOW,
                  pool_threshold: int = DEFAULT_POOL_THRESHOLD,
                  hold_window: int = DEFAULT_HOLD_WINDOW,
                  active: np.ndarray | None = None) -> list[tuple[int, int, str, int, int]]:
    """按 5 天 2 次触板口径切分跟踪周期。

    返回 [(首个触板日T, 最后在池日E, 出池原因, 最后信号日S, 入池日P), ...]。
    入池：触板日（盘中曾涨停或曾跌停）按相邻间隔 <= pool_window-1（默认 4）链式聚簇，
          簇内触板数 >= pool_threshold（默认 2）即入池；跟踪起点 T 为该簇首个触板日，
          入池日 P 为该簇第 2 次触板日（仅用于默认排序，不改变跟踪起点）。
    出池：找到跟踪期内最后一个涨跌停信号日 S，保留至 S + hold_window 个正常交易日，
          第 S + hold_window + 1 个正常交易日剔出；停牌日（active=False）不计入该保留计数。
    """
    n = len(touch)
    if n < 2:
        return []
    if active is None:
        active = np.ones(n, dtype=bool)
    max_gap = max(1, pool_window - 1)
    episodes: list[tuple[int, int, str, int, int]] = []
    i = 0
    while i < n:
        if not touch[i]:
            i += 1
            continue
        cluster = [i]
        last_touch = i
        while True:
            nxt = None
            for k in range(last_touch + 1, min(last_touch + max_gap + 1, n)):
                if touch[k]:
                    nxt = k
                    break
            if nxt is None:
                break
            cluster.append(nxt)
            last_touch = nxt

        if len(cluster) < pool_threshold:
            i = cluster[-1] + 1
            continue

        entry = cluster[0]
        pool_entry = cluster[min(pool_threshold - 1, len(cluster) - 1)]
        # 首个"连续 hold_window+1 个正常交易日无信号"的日期 e；E = e-1
        # 停牌日不计数也不重置计数，仅顺延保留时间
        e = None
        no_sig = 0
        for k in range(entry, n):
            if signal[k]:
                no_sig = 0
            elif active[k]:
                no_sig += 1
                if no_sig > hold_window:
                    e = k
                    break
        if e is None:
            exit_idx = n - 1
            reason = "未出池(数据末日)"
        else:
            exit_idx = e - 1
            reason = f"最后信号后{hold_window}个交易日(次日剔出)"

        sig_pos = np.flatnonzero(signal[entry:exit_idx + 1])
        last_signal = entry + int(sig_pos[-1]) if len(sig_pos) else entry
        episodes.append((entry, exit_idx, reason, last_signal, pool_entry))
        i = exit_idx + 1
    return episodes


def _row_desc(row) -> str:
    """按 kline_desc 规则生成单日形态描述；板数优先用本周期累计的 board_label。"""
    board = row.get("board_label") or None
    return describe(
        open=row["open"], close=row["close"], high=row["high"], low=row["low"],
        prev_close=row["preClose"], limit_up=row["limit_up_price"],
        limit_down=row["limit_down_price"], volume_ratio=row["volume_ratio"],
        streak=int(row.get("board_streak") or 1), board=board,
        tradestatus=row.get("tradestatus", "1"),
    ).text


def _row_color(row) -> str:
    """按 kline_color 规则生成单日颜色代号。"""
    return color_of(
        open=row["open"], high=row["high"], low=row["low"], close=row["close"],
        prev_close=row["preClose"], limit_up=row["limit_up_price"],
        limit_down=row["limit_down_price"], tradestatus=row["tradestatus"],
    ).code


def build_track_for_code(code: str, g: pd.DataFrame, args: argparse.Namespace,
                         date_ord: dict | None = None):
    """对单只股票生成所有跟踪周期；按全局交易日序号切段，避免跨数据空档误连板。"""
    g = g.sort_values("date").reset_index(drop=True)
    n = len(g)
    if n < 2:
        return [], []

    # 按实际日历间隔切段（超过 15 天视为数据空档，如 2024-10 → 2026-12）
    gaps = g["date"].diff().gt(pd.Timedelta(days=15)).fillna(False).to_numpy()
    segments = np.split(np.arange(n), np.flatnonzero(gaps))

    track_frames, summaries = [], []
    cid = 0
    for idxs in segments:
        if len(idxs) < 2:
            continue
        sub = g.iloc[idxs]
        preclose = sub["preClose"].to_numpy(dtype=float)
        # 触板日：盘中曾涨停或曾跌停（含收盘封板），同一交易日只计 1 次
        touch = (
            sub["ever_limit_up"].to_numpy(dtype=bool)
            | sub["ever_limit_down"].to_numpy(dtype=bool)
        )
        signal = (
            sub["close_limit_up"].to_numpy(dtype=bool)
            | sub["ever_limit_up"].to_numpy(dtype=bool)
            | sub["close_limit_down"].to_numpy(dtype=bool)
            | sub["ever_limit_down"].to_numpy(dtype=bool)
        )
        active = sub["tradestatus"].astype(str).str.strip().isin(["1", "1.0"]).to_numpy(dtype=bool)
        episodes = find_episodes(touch, signal, args.pool_window,
                                 args.pool_threshold, args.hold_window, active=active)
        for t, e, reason, last_signal, pool_entry in episodes:
            cid += 1
            entry_prev_close = float(preclose[t])  # 首个涨停前一交易日收盘价
            stop_price = np.nan                    # 新口径不再使用出池基准价

            seg = sub.iloc[t:e + 1].copy().reset_index(drop=True)
            cum = (seg["close"] / entry_prev_close - 1) * 100 if np.isfinite(entry_prev_close) and entry_prev_close > 0 else np.nan

            seg["days_since_entry"] = np.arange(len(seg))
            seg["cum_pct_from_entry_prev"] = cum
            seg["limit_up_streak"] = 0
            lu_seg = seg["close_limit_up"].to_numpy(dtype=bool)
            streak = 0
            cum_lu = 0
            board_labels = []
            for i, v in enumerate(lu_seg):
                streak = streak + 1 if v else 0
                seg.iloc[i, seg.columns.get_loc("limit_up_streak")] = streak
                if v:
                    cum_lu += 1
                # 本周期首个涨停写「首板」；断板后再次涨停按周期起点累计写「X天Y板」
                board_labels.append(
                    "首板" if i == 0 else (f"{i + 1}天{cum_lu}板" if v else "")
                )
            seg["board_label"] = board_labels

            # 逐日形态描述（kline_desc.describe）与标色（kline_color.color_of）
            seg["pattern_desc"] = seg.apply(_row_desc, axis=1)
            seg["color_code"] = seg.apply(_row_color, axis=1)
            seg["is_entry"] = seg["days_since_entry"] == 0
            seg["is_exit"] = seg["days_since_entry"] == len(seg) - 1
            seg["entry_date"] = sub.iloc[t]["date"]
            seg["pool_entry_date"] = sub.iloc[pool_entry]["date"]
            seg["exit_date"] = sub.iloc[e]["date"]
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
                "entry_date": sub.iloc[t]["date"],
                "pool_entry_date": sub.iloc[pool_entry]["date"],
                "exit_date": sub.iloc[e]["date"],
                "last_signal_date": sub.iloc[last_signal]["date"],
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

    # 全局交易日序号：跨数据空档（如 2024-10 → 2026-12）不视为相邻交易日
    all_dates = sorted(df["date"].unique())
    date_ord = {d: i for i, d in enumerate(all_dates)}
    df["_dord"] = df["date"].map(date_ord)
    df["_seg"] = df.groupby("code")["date"].transform(
        lambda s: s.diff().gt(pd.Timedelta(days=15)).cumsum())

    # 形态描述所需派生字段：量比(当日量/前5日均量)、涨停价、跌停价、段内连板数
    df["volume_ratio"] = (
        df.groupby(["code", "_seg"])["volume"]
          .transform(lambda s: s / s.shift(1).rolling(5, min_periods=1).mean())
    )
    ratio = df["limit_ratio"] if "limit_ratio" in df.columns else 0.10
    df["limit_up_price"], df["limit_down_price"] = limit_prices(df["preClose"], ratio)
    df["board_streak"] = (
        df.groupby(["code", "_seg"])["close_limit_up"]
          .transform(lambda s: s.groupby((~s).cumsum()).cumsum())
    )
    df = df.drop(columns=["_dord", "_seg"])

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
        frames, summaries = build_track_for_code(code, g, args, date_ord)
        for fp_name, seg in frames:
            seg.to_parquet(by_code_dir / fp_name, engine="pyarrow", compression="snappy", index=False)
        all_summaries.extend(summaries)

    summary_df = pd.DataFrame(all_summaries, columns=SUMMARY_COLUMNS)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(["pool_entry_date", "code", "pool_id"]).reset_index(drop=True)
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
