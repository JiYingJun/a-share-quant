#!/usr/bin/env python3
"""用「A股全栈数据」技能的数据源按股票拉取日线，输出与项目现有脚本兼容的 parquet。

数据源（技能 §Layer 1，均为不封 IP 的行情源）：
  - mootdx（通达信 TCP 7709）：技能首选，返回 open/close/high/low/vol/amount/datetime；
  - 腾讯财经 HTTP：技能同层行情源，返回不复权日 K，作为 mootdx 不可用时的回退。

与旧 download_daily.py（baostock 按交易日批量）的区别：
  - 改为「按股票」拉取历史日线，再按日期拆分；
  - --source auto 先试 mootdx，连不上自动回退腾讯，适应不同网络环境；
  - 股票代码来自本地已有 parquet / --codes-file / --codes，技能未提供全市场清单接口。

输出结构（沿用项目约定）：
  <output-dir>/by_stock/<code>.parquet   每只股票一份（断点续传）
  <output-dir>/daily_YYYYMMDD.parquet    按交易日拆分
  <master>                                合并后的主文件
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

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
SEED_PARQUET = PROJECT_ROOT / "data" / "raw" / "A股日线_2024-09-24_至今_不复权.parquet"

KEEP_COLS = [
    "date", "code", "open", "high", "low", "close", "preclose",
    "volume", "amount", "turn", "tradestatus", "pctChg", "isST",
    "high_pct", "low_pct", "limit_ratio",
]
NUM_COLS = [
    "open", "high", "low", "close", "preclose", "volume", "amount", "turn", "pctChg",
    "high_pct", "low_pct", "limit_ratio",
]

# 涨停比例规则（与 build_index.add_limit_ratio 一致），下载时即计算好派生列，
# 供跟踪池/周期池直接判定涨停，不必依赖调用方再补数据。
def _limit_ratio_vector(codes: pd.Series, dates: pd.Series, is_st: pd.Series) -> np.ndarray:
    ratio = np.full(len(codes), 0.10, dtype=float)
    c = codes.astype(str)
    ratio[c.str.startswith("bj.").to_numpy()] = 0.30
    ratio[c.str.startswith(("sz.30", "sh.688")).to_numpy()] = 0.20
    st = is_st.astype(str).eq("1").to_numpy()
    if st.any():
        d = pd.to_datetime(dates).to_numpy()
        st_change = np.datetime64("2026-07-06")
        ratio[st] = np.where(d[st] >= st_change, 0.10, 0.05)
    return ratio

TENCENT_KLINE = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
TENCENT_KLINE_ENDPOINTS = [
    "https://web.ifzq.gtimg.cn/appstock/app/kline/kline",
    "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
    "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get",
]
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
      "Referer": "https://gu.qq.com/"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="用技能数据源按股票拉取 A 股日线")
    parser.add_argument("--source", choices=["auto", "mootdx", "tencent"], default="auto",
                        help="数据源：auto 先试 mootdx 再回退腾讯（默认）")
    parser.add_argument("--start-date", default=START_DATE, help="起始日期")
    parser.add_argument("--end-date", default=None, help="结束日期，默认今天")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="按日文件输出目录")
    parser.add_argument("--master", type=Path, default=MASTER_PARQUET, help="合并主文件路径")
    parser.add_argument("--codes-file", type=Path, default=None,
                        help="股票代码清单（每行一个，支持 600519/sh600519/sh.600519）")
    parser.add_argument("--codes", default=None, help="逗号分隔的股票代码，命令行直接指定")
    parser.add_argument("--seed-parquet", type=Path, default=SEED_PARQUET,
                        help="无代码清单时，从此 parquet 提取代码作为股票池")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 只股票（测试用）")
    parser.add_argument("--min-interval", type=float, default=0.2, help="每只股票请求间隔秒数")
    parser.add_argument("--workers", type=int, default=1, help="并发下载线程数（腾讯源不封IP，可调大）")
    parser.add_argument("--offset", type=int, default=800, help="mootdx 拉取的 K 线根数")
    parser.add_argument("--force", action="store_true", help="已存在的个股文件也重新拉取")
    return parser.parse_args()


def to_std_code(code: str) -> str | None:
    """归一化任意代码写法为 sh.600519 / sz.000001 形式。"""
    c = str(code).strip().lower()
    digits = "".join(ch for ch in c if ch.isdigit())
    if len(digits) != 6:
        return None
    if digits.startswith(("6", "9")):
        return f"sh.{digits}"
    if digits.startswith(("0", "3")):
        return f"sz.{digits}"
    return None  # 北交所等暂不处理，与项目沪深 A 股约定一致


def to_tencent_code(std_code: str) -> str:
    return std_code.replace(".", "")


def to_mootdx_symbol(std_code: str) -> str:
    return std_code.split(".")[1]


def get_codes(args: argparse.Namespace) -> list[str]:
    raw: list[str] = []
    if args.codes:
        raw.extend(args.codes.split(","))
    if args.codes_file:
        raw.extend(args.codes_file.read_text(encoding="utf-8").splitlines())
    if not raw and args.seed_parquet and args.seed_parquet.exists():
        d = pd.read_parquet(args.seed_parquet, columns=["code"])
        raw.extend(d["code"].tolist())
    codes = sorted({c for c in (to_std_code(x) for x in raw) if c})
    if args.limit is not None:
        codes = codes[:args.limit]
    return codes


def _finish_schema(df: pd.DataFrame, std_code: str, start: str, end: str | None) -> pd.DataFrame:
    """先基于完整序列算 preclose/pctChg，再按目标日期裁剪并对齐 KEEP_COLS。

    df 应包含目标起始日之前若干天的 K 线，这样首行也能拿到正确前收；
    不能拿实时行情的昨收来补历史首行，否则涨跌幅会严重失真。
    """
    if df.empty:
        return pd.DataFrame(columns=KEEP_COLS)
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df[df["date"].notna()]
    for col in ("open", "high", "low", "close", "volume", "amount"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values("date").reset_index(drop=True)

    df["code"] = std_code
    df["preclose"] = df["close"].shift(1)
    df["pctChg"] = (df["close"] / df["preclose"] - 1) * 100
    df["tradestatus"] = "1"
    for col in ("turn", "amount", "volume"):
        if col not in df.columns:
            df[col] = np.nan
    if "isST" not in df.columns:
        df["isST"] = "0"
    for col in NUM_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 派生列：涨停比例、盘中最高/最低相对前收涨跌幅（供跟踪池直接判定）
    df["limit_ratio"] = _limit_ratio_vector(df["code"], df["date"], df["isST"])
    df["high_pct"] = (df["high"] / df["preclose"] - 1) * 100
    df["low_pct"] = (df["low"] / df["preclose"] - 1) * 100

    df = df[(df["date"] >= pd.Timestamp(start)) &
            (end is None or df["date"] <= pd.Timestamp(end))].reset_index(drop=True)
    return df[[c for c in KEEP_COLS if c in df.columns]]


def fetch_tencent(std_code: str, start: str, end: str | None) -> pd.DataFrame:
    """腾讯不复权日 K（技能 Layer 1 行情源，多接口回退）。

    web.ifzq.gtimg.cn 的 fqkline 接口偶发 WAF 拦截（HTTP 501），
    优先改用同域 kline/kline 接口，失败再依次回退其余接口。
    """
    import requests

    end = end or time.strftime("%Y-%m-%d")
    # 向前多取 15 天，保证目标起始日首行有真实前收可算涨跌幅
    req_start = (pd.Timestamp(start) - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
    param = f"{to_tencent_code(std_code)},day,{req_start},{end},800,"
    last_err: Exception | None = None
    for url in TENCENT_KLINE_ENDPOINTS:
        for attempt in range(2):
            try:
                resp = requests.get(url, params={"param": param},
                                    headers=UA, timeout=15)
                if resp.status_code != 200:
                    last_err = RuntimeError(f"HTTP {resp.status_code}")
                    continue
                try:
                    payload = (resp.json().get("data") or {}).get(
                        to_tencent_code(std_code), {}) or {}
                except ValueError:
                    last_err = RuntimeError("响应不是 JSON")
                    continue
                rows = payload.get("day") or payload.get("qfqday") or []
                if not rows:
                    break
                df = pd.DataFrame([r[:6] for r in rows],
                                  columns=["date", "open", "close", "high", "low", "volume"])
                # 腾讯日K成交量单位按板块不同：科创板(sh.68*)返回股，其余返回手，统一换算为股
                if not std_code.startswith("sh.68"):
                    df["volume"] = pd.to_numeric(df["volume"], errors="coerce") * 100.0
                qt = payload.get("qt", {}).get(to_tencent_code(std_code), [])
                if len(qt) > 1:
                    df["isST"] = "1" if "st" in str(qt[1]).lower() else "0"
                out = _finish_schema(df, std_code, start, end)
                if not out.empty:
                    return out
            except Exception as exc:
                last_err = exc
    if last_err is not None:
        raise last_err
    return pd.DataFrame()


def fetch_mootdx(std_code: str, start: str, end: str | None, offset: int) -> pd.DataFrame:
    """mootdx 日 K（技能首选，TCP 不封 IP）。"""
    from mootdx.quotes import Quotes

    client = Quotes.factory(market="std")
    raw = client.bars(symbol=to_mootdx_symbol(std_code), category=4, offset=offset + 15)
    if raw is None or raw.empty:
        return pd.DataFrame()
    raw = raw.rename(columns={"datetime": "date", "vol": "volume"})
    raw = raw[["date", "open", "high", "low", "close", "volume", "amount"]]
    return _finish_schema(raw, std_code, start, end)


def fetch_one(std_code: str, args: argparse.Namespace) -> tuple[pd.DataFrame | None, str]:
    """按 --source 策略拉取单只股票，返回 (数据, 实际来源)。"""
    errors = []
    sources = (["mootdx", "tencent"] if args.source == "auto" else [args.source])
    for src in sources:
        try:
            if src == "mootdx":
                df = fetch_mootdx(std_code, args.start_date, args.end_date, args.offset)
            else:
                df = fetch_tencent(std_code, args.start_date, args.end_date)
            if df is not None and not df.empty:
                return df, src
            errors.append(f"{src}:空数据")
        except Exception as exc:
            errors.append(f"{src}:{type(exc).__name__}:{str(exc)[:80]}")
    return None, "; ".join(errors)


def stock_file(std_code: str, by_stock_dir: Path) -> Path:
    return by_stock_dir / f"{std_code.replace('.', '_')}.parquet"


def rebuild_daily_and_master(by_stock_dir: Path, output_dir: Path, master: Path) -> None:
    frames = []
    for fp in sorted(by_stock_dir.glob("*.parquet")):
        try:
            d = pd.read_parquet(fp)
            if not d.empty:
                frames.append(d)
        except Exception:
            continue
    if not frames:
        print("没有可合并的个股数据。")
        return

    all_df = pd.concat(frames, ignore_index=True)
    all_df["date"] = pd.to_datetime(all_df["date"], errors="coerce")
    all_df = all_df[all_df["date"].notna()]
    all_df["code"] = all_df["code"].astype(str)
    all_df = all_df.drop_duplicates(subset=["code", "date"], keep="last")

    written = 0
    for d, g in all_df.groupby(all_df["date"].dt.strftime("%Y-%m-%d")):
        fp = output_dir / f"daily_{d.replace('-', '')}.parquet"
        g[[c for c in KEEP_COLS if c in g.columns]].to_parquet(
            fp, engine="pyarrow", compression="snappy", index=False)
        written += 1

    master.parent.mkdir(parents=True, exist_ok=True)
    all_df = all_df.sort_values(["date", "code"]).reset_index(drop=True)
    write_master(all_df[[c for c in KEEP_COLS if c in all_df.columns]], master)
    print(f"合并完成：{written} 个交易日文件，主文件 {master}")
    print(f"总行数 {len(all_df):,}，标的数 {all_df['code'].nunique()}，"
          f"日期 {all_df['date'].min().date()} 至 {all_df['date'].max().date()}")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    by_stock_dir = output_dir / "by_stock"
    by_stock_dir.mkdir(parents=True, exist_ok=True)

    codes = get_codes(args)
    if not codes:
        raise RuntimeError("未获得任何股票代码：请用 --codes / --codes-file 指定，或提供 --seed-parquet")
    print(f"数据源：{args.source}；股票数：{len(codes)}")

    # 待下载列表（跳过已存在且未强制刷新的）
    pending = [c for c in codes if args.force or not stock_file(c, by_stock_dir).exists()]
    print(f"待下载 {len(pending)} 只，并发 {args.workers}")

    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading

    counter = {"ok": 0, "mootdx": 0, "tencent": 0, "done": 0}
    failed: list[tuple[str, str]] = []
    lock = threading.Lock()
    started = time.time()

    def worker(code: str):
        fp = stock_file(code, by_stock_dir)
        try:
            if args.min_interval:
                time.sleep(args.min_interval)
            df, used = fetch_one(code, args)
            if df is not None and not df.empty:
                df.to_parquet(fp, engine="pyarrow", compression="snappy", index=False)
                with lock:
                    counter["ok"] += 1
                    if used == "mootdx":
                        counter["mootdx"] += 1
                    elif used == "tencent":
                        counter["tencent"] += 1
            else:
                with lock:
                    failed.append((code, used))
        except Exception as exc:
            with lock:
                failed.append((code, f"exception:{type(exc).__name__}"))
        with lock:
            counter["done"] += 1
            done = counter["done"]
        if done % 100 == 0 or done == len(pending):
            elapsed = time.time() - started
            print(f"进度 {done}/{len(pending)} | 成功 {counter['ok']}"
                  f"（mootdx {counter['mootdx']} / 腾讯 {counter['tencent']}）"
                  f" | 失败 {len(failed)} | 已用 {elapsed/60:.1f}min", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(worker, c) for c in pending]
        for f in as_completed(futures):
            f.result()

    if failed:
        print(f"失败 {len(failed)} 只，示例：{failed[:5]}")
    rebuild_daily_and_master(by_stock_dir, output_dir, args.master.resolve())


if __name__ == "__main__":
    main()
