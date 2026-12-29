#!/usr/bin/env python3
"""按交易日批量下载 A 股不复权日线（baostock），支持断点续传与损坏校验。

相对原脚本的修正：
  1. 路径基于项目根目录，参数可通过命令行覆盖；
  2. 交易日列表为空 / 接口报错时给出明确异常，不再 IndexError；
  3. 损坏文件在重下前先删除，避免下载失败后一直残留；
  4. 网络错误按 baostock 错误码 + 关键词识别，登录态失效时自动重登；
  5. 登录/登出包裹 try-finally，异常时也能释放连接；
  6. 迁移旧数据时可修复损坏的日文件，而不是一律跳过；
  7. 失败日期落盘 failed_dates.txt，便于下次核对；
  8. 合并主文件前过滤无效日文件，并输出更完整的统计。
"""
from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd

try:
    from .master_store import write_master, DEFAULT_MASTER_DIR
except ImportError:
    from master_store import write_master, DEFAULT_MASTER_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[1]

START_DATE = "2024-09-24"
OUTPUT_DIR = PROJECT_ROOT / "data" / "daily_by_date"
MASTER_PARQUET = DEFAULT_MASTER_DIR
OLD_BY_STOCK_DIR = PROJECT_ROOT / "data" / "by_stock"

MIN_INTERVAL_SECONDS = 0.5
MAX_RETRIES_PER_DATE = 3
RETRY_SLEEP_SECONDS = 3
MIN_ROWS_PER_DAY = 1000

KEEP_COLS = [
    "date", "code", "open", "high", "low", "close", "preclose",
    "volume", "amount", "turn", "tradestatus", "pctChg", "isST",
    "high_pct", "low_pct", "limit_ratio",
]
NUM_COLS = [
    "open", "high", "low", "close", "preclose", "volume", "amount", "turn", "pctChg",
    "high_pct", "low_pct", "limit_ratio",
]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """计算涨停比例与盘中最高/最低相对前收涨跌幅（供跟踪池/制表直接判定）。"""
    df = df.copy()
    code = df["code"].astype(str)
    ratio = np.full(len(df), 0.10, dtype=float)
    ratio[code.str.startswith("bj.").to_numpy()] = 0.30
    ratio[code.str.startswith(("sz.30", "sh.688")).to_numpy()] = 0.20
    if "isST" in df.columns:
        st = df["isST"].astype(str).eq("1").to_numpy()
        if st.any():
            d = pd.to_datetime(df["date"]).to_numpy()
            ratio[st] = np.where(d[st] >= np.datetime64("2026-07-06"), 0.10, 0.05)
    df["limit_ratio"] = ratio
    pre = pd.to_numeric(df["preclose"], errors="coerce")
    df["high_pct"] = (pd.to_numeric(df["high"], errors="coerce") / pre - 1) * 100
    df["low_pct"] = (pd.to_numeric(df["low"], errors="coerce") / pre - 1) * 100
    return df

BSERR_BLACKLIST_USER = "10001011"
BSERR_RECVSOCK_FAIL = "10002007"
NETWORK_KEYWORDS = ["网络", "接收", "超时", "timeout", "connection", "socket"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按交易日批量下载 A 股不复权日线")
    parser.add_argument("--start-date", default=START_DATE, help="起始日期")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="按日 parquet 输出目录")
    parser.add_argument("--master", type=Path, default=MASTER_PARQUET, help="合并后的主 parquet")
    parser.add_argument("--old-by-stock-dir", type=Path, default=OLD_BY_STOCK_DIR,
                        help="旧版按股票存储目录；不存在则跳过迁移")
    parser.add_argument("--no-migrate", action="store_true", help="跳过旧数据迁移")
    parser.add_argument("--limit", type=int, default=None,
                        help="只处理最近 N 个交易日（用于测试，下载仍需联网）")
    parser.add_argument("--min-interval", type=float, default=MIN_INTERVAL_SECONDS)
    parser.add_argument("--min-rows", type=int, default=MIN_ROWS_PER_DAY)
    parser.add_argument("--max-retries", type=int, default=MAX_RETRIES_PER_DATE)
    return parser.parse_args()


def login_safe() -> None:
    lg = bs.login()
    if lg.error_code == BSERR_BLACKLIST_USER:
        raise RuntimeError(f"IP 已被 Baostock 拉黑，请停止重试。\n{lg.error_msg}")
    if lg.error_code != "0":
        raise RuntimeError(f"登录失败: {lg.error_msg}（错误码 {lg.error_code}）")


def get_trade_dates(start_date: str, end_date: str) -> list[str]:
    rs = bs.query_trade_dates(start_date=start_date, end_date=end_date)
    if rs.error_code != "0":
        raise RuntimeError(f"获取交易日列表失败: {rs.error_msg}（错误码 {rs.error_code}）")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    if not rows:
        raise RuntimeError(f"未获取到 {start_date} 至 {end_date} 的交易日数据")
    df = pd.DataFrame(rows, columns=rs.fields)
    return df[df["is_trading_day"] == "1"]["calendar_date"].tolist()


def daily_file(trade_date: str, output_dir: Path) -> Path:
    return output_dir / f"daily_{trade_date.replace('-', '')}.parquet"


def is_valid_daily_file(fp: Path, min_rows: int) -> bool:
    if not fp.exists():
        return False
    try:
        return len(pd.read_parquet(fp, columns=["code"])) >= min_rows
    except Exception:
        return False


def check_progress(trade_dates: list[str], output_dir: Path, min_rows: int):
    existing, missing, corrupted = [], [], []
    for d in trade_dates:
        fp = daily_file(d, output_dir)
        if not fp.exists():
            missing.append(d)
        elif is_valid_daily_file(fp, min_rows):
            existing.append(d)
        else:
            corrupted.append(d)
            missing.append(d)
    return existing, missing, corrupted


def migrate_from_by_stock(old_dir: Path, output_dir: Path, min_rows: int) -> None:
    if old_dir is None or not old_dir.exists():
        print("未提供旧目录或目录不存在，跳过迁移。")
        return
    stock_files = list(old_dir.glob("*.parquet"))
    if not stock_files:
        print(f"旧目录 {old_dir} 中无 Parquet 文件，跳过迁移。")
        return

    print(f"发现 {len(stock_files)} 个按股票存储的文件，开始迁移...")
    frames = []
    for fp in stock_files:
        try:
            d = pd.read_parquet(fp)
            if not d.empty:
                frames.append(d)
        except Exception:
            continue
    if not frames:
        print("旧文件不可读，跳过迁移。")
        return

    all_df = pd.concat(frames, ignore_index=True)
    if "date" not in all_df.columns:
        print("旧文件缺少 date 列，跳过迁移。")
        return
    all_df["date"] = pd.to_datetime(all_df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    all_df = all_df[all_df["date"].notna()]

    written, repaired = 0, 0
    for d, g in all_df.groupby("date"):
        fp = daily_file(d, output_dir)
        if fp.exists() and is_valid_daily_file(fp, min_rows):
            continue
        if fp.exists():
            repaired += 1
        g = g[[c for c in KEEP_COLS if c in g.columns]]
        for col in NUM_COLS:
            if col in g.columns:
                g[col] = pd.to_numeric(g[col], errors="coerce")
        g.to_parquet(fp, engine="pyarrow", compression="snappy", index=False)
        written += 1

    print(f"迁移完成：生成 {written} 个交易日文件（其中修复损坏 {repaired} 个）。")


def _is_network_error(err: str) -> bool:
    return BSERR_RECVSOCK_FAIL in err or any(k in err.lower() for k in NETWORK_KEYWORDS)


def fetch_one_date(trade_date: str, max_retries: int) -> pd.DataFrame | None:
    """获取指定交易日全市场 A 股日线，失败返回 None。"""
    for attempt in range(1, max_retries + 1):
        try:
            rs = bs.query_daily_history_k_AStock(date=trade_date)
        except Exception as exc:
            err = str(exc)
        else:
            if rs.error_code == "0":
                rows = []
                while rs.next():
                    rows.append(rs.get_row_data())
                if not rows:
                    return None
                df = pd.DataFrame(rows, columns=rs.fields)
                if "code" not in df.columns:
                    return None
                df = df[df["code"].astype(str).str.startswith(("sh.6", "sz.0", "sz.3"))]
                for col in NUM_COLS:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                df = add_derived(df)
                df = df[[c for c in KEEP_COLS if c in df.columns]]
                return df
            err = str(rs.error_msg)
            if "login" in err.lower() or "未登录" in err:
                try:
                    login_safe()
                except Exception:
                    pass

        if attempt < max_retries:
            time.sleep(RETRY_SLEEP_SECONDS * (attempt if _is_network_error(err) else 1))
    return None


def merge_master(output_dir: Path, master_path: Path) -> None:
    print("\n合并主文件...")
    all_files = sorted(output_dir.glob("daily_*.parquet"))
    frames = []
    for fp in all_files:
        try:
            d = pd.read_parquet(fp)
            if not d.empty:
                frames.append(d)
        except Exception:
            continue
    if not frames:
        print("没有可合并的数据。")
        return

    master = pd.concat(frames, ignore_index=True)
    master["date"] = pd.to_datetime(master["date"], errors="coerce")
    master["code"] = master["code"].astype(str)
    master = master.dropna(subset=["date"])
    master = master.drop_duplicates(subset=["code", "date"], keep="last")
    master = master.sort_values(["date", "code"]).reset_index(drop=True)
    write_master(master, master_path)
    print(f"主文件：{master_path}")
    print(f"总行数：{len(master):,}，标的数：{master['code'].nunique()}，"
          f"日期范围：{master['date'].min().date()} 至 {master['date'].max().date()}")


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("登录 Baostock...")
    login_safe()
    try:
        if not args.no_migrate:
            migrate_from_by_stock(args.old_by_stock_dir, output_dir, args.min_rows)

        end_date = date.today().strftime("%Y-%m-%d")
        trade_dates = get_trade_dates(args.start_date, end_date)
        if args.limit is not None:
            trade_dates = trade_dates[-args.limit:]
        if not trade_dates:
            raise RuntimeError("筛选后没有待处理的交易日")
        print(f"交易日数：{len(trade_dates)}（{trade_dates[0]} 至 {trade_dates[-1]}）")

        existing, missing, corrupted = check_progress(trade_dates, output_dir, args.min_rows)
        print("\n断点检测")
        print(f"  有效文件：     {len(existing)} 个交易日")
        print(f"  损坏需重下：   {len(corrupted)} 个交易日" + (f" 示例 {corrupted[:5]}" if corrupted else ""))
        print(f"  缺失需下载：   {len(missing) - len(corrupted)} 个交易日")
        print(f"  本轮待处理：   {len(missing)} 个交易日")

        for d in corrupted:
            daily_file(d, output_dir).unlink(missing_ok=True)

        if not missing:
            print("\n所有交易日均已存在且有效，无需下载。")
        else:
            updated, failed = 0, []
            start_time = time.time()
            total = len(missing)
            for i, trade_date in enumerate(missing, 1):
                time.sleep(args.min_interval)
                df = fetch_one_date(trade_date, args.max_retries)
                if df is not None and not df.empty and len(df) >= args.min_rows:
                    df.to_parquet(daily_file(trade_date, output_dir),
                                  engine="pyarrow", compression="snappy", index=False)
                    updated += 1
                else:
                    failed.append(trade_date)

                if i % 20 == 0 or i == total:
                    elapsed = time.time() - start_time
                    eta = (elapsed / i) * (total - i)
                    print(f"进度 {i}/{total} | 成功 {updated} | 失败 {len(failed)} | "
                          f"已用 {elapsed/60:.1f}min | 预计剩余 {eta/60:.1f}min")

            print(f"\n本轮结束：成功 {updated}，失败 {len(failed)}")
            if failed:
                preview = failed[:10]
                print(f"失败日期（下次运行会自动重试）：{preview}{'...' if len(failed) > 10 else ''}")
                failed_file = output_dir / "failed_dates.txt"
                failed_file.write_text("\n".join(failed) + "\n", encoding="utf-8")

        merge_master(output_dir, args.master.resolve())
    finally:
        try:
            bs.logout()
        except Exception:
            pass


if __name__ == "__main__":
    main()
