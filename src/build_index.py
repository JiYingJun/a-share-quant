#!/usr/bin/env python3
"""构建“最近多板”等权代理指数（883410 代理）。

策略逻辑与原始脚本一致：
  1. 读取 A 股不复权日线 parquet；
  2. 重算收盘涨停标记；
  3. 统计每只股票近 WINDOW 个交易日的涨停次数；
  4. 筛选近 WINDOW 日涨停次数 >= MIN_ZT_COUNT 的样本；
  5. 按交易日聚合样本数、平均价、等权收益，并累乘成基点 1000 的指数；
  6. 输出全量 parquet 与两个 CSV 快照。

相对原脚本的适配：
  - 所有路径基于项目根目录（src 的上一级），不再依赖当前工作目录；
  - 增加命令行参数，便于替换输入数据、输出目录与策略参数；
  - 增加输入列校验和更清晰的错误提示；
  - 涨停比例计算改为向量化，功能等价但更快；
  - isST 列缺失时按“非 ST”处理，不再依赖该列强制存在。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .master_store import read_master, DEFAULT_MASTER_DIR
except ImportError:
    from master_store import read_master, DEFAULT_MASTER_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CANDIDATES = [
    DEFAULT_MASTER_DIR,
    PROJECT_ROOT / "A股日线_2024-09-24_至今_不复权.parquet",
]

REQUIRED_COLUMNS = {"date", "code", "close", "pctChg", "tradestatus"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建 883410 最近多板代理指数")
    parser.add_argument("--input", type=Path, default=None,
                        help="主日线 parquet 路径；不指定则按默认候选列表自动查找")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "data" / "indices",
                        help="输出目录")
    parser.add_argument("--window", type=int, default=10, help="涨停次数回看窗口（交易日）")
    parser.add_argument("--min-zt-count", type=int, default=2, help="入选所需的最少涨停次数")
    parser.add_argument("--tol", type=float, default=0.01, help="涨跌幅容差（百分点）")
    parser.add_argument("--base", type=float, default=1000.0, help="指数基点")
    parser.add_argument("--st-change-date", type=str, default="2026-07-06",
                        help="ST 涨跌幅限制由 5%% 调整为 10%% 的起始日期")
    return parser.parse_args()


def locate_input(explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"指定的主日线文件不存在：{explicit}")
        return explicit.resolve()
    for path in DEFAULT_CANDIDATES:
        if path.exists():
            return path.resolve()
    raise FileNotFoundError(
        "未找到主日线文件。请将 parquet 放到以下任一路径，或用 --input 指定：\n  "
        + "\n  ".join(str(p) for p in DEFAULT_CANDIDATES)
    )


def load_daily(path: Path, start: str | None = None,
               end: str | None = None) -> pd.DataFrame:
    df = read_master(path, start=start, end=end)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"主日线文件缺少必要列：{sorted(missing)}；实际列为 {list(df.columns)}")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["code"].astype(str)
    df["tradestatus"] = df["tradestatus"].astype(str)
    return df


def add_limit_ratio(df: pd.DataFrame, st_change_date: pd.Timestamp) -> pd.Series:
    """向量化计算涨停比例，逻辑与原脚本 get_limit_ratio 一致。"""
    code = df["code"]
    ratio = np.full(len(df), 0.10, dtype=float)

    ratio[code.str.startswith("bj.").to_numpy()] = 0.30
    ratio[code.str.startswith(("sz.30", "sh.688")).to_numpy()] = 0.20

    if "isST" in df.columns:
        is_st = df["isST"].astype(str).eq("1").to_numpy()
    else:
        is_st = np.zeros(len(df), dtype=bool)
    dates = df["date"].to_numpy()
    st_idx = np.flatnonzero(is_st)
    if len(st_idx):
        ratio[st_idx] = np.where(dates[st_idx] >= st_change_date, 0.10, 0.05)

    return pd.Series(ratio, index=df.index, name="limit_ratio")


def round_price(x):
    """A股价格按分四舍五入（半入），避免银行家舍入与浮点误差漏判涨跌停边界。"""
    arr = np.asarray(pd.to_numeric(x, errors="coerce"), dtype=float)
    return np.floor(arr * 100.0 + 0.5) / 100.0


def limit_prices(preclose, ratio):
    """返回 (涨停价, 跌停价)，均按分四舍五入。"""
    pre = pd.to_numeric(preclose, errors="coerce")
    r = pd.to_numeric(ratio, errors="coerce")
    return round_price(pre * (1 + r)), round_price(pre * (1 - r))


def build(args: argparse.Namespace) -> None:
    daily_path = locate_input(args.input)
    print(f"读取主日线：{daily_path}")

    df = load_daily(daily_path)

    # 只保留沪深 A 股（与原脚本一致）
    df = df[df["code"].str.startswith(("sh.6", "sz.0", "sz.3"))].copy()

    # 重算收盘涨停标记
    df["limit_ratio"] = add_limit_ratio(df, pd.Timestamp(args.st_change_date))
    trading = df["tradestatus"] == "1"
    pct = pd.to_numeric(df["pctChg"], errors="coerce")
    df["close_limit_up"] = (pct >= df["limit_ratio"] * 100 - args.tol) & trading
    df = df.sort_values(["code", "date"]).reset_index(drop=True)

    # 近 WINDOW 个交易日涨停次数
    df["zt_10"] = (
        df.groupby("code")["close_limit_up"]
        .transform(lambda s: s.rolling(args.window, min_periods=1).sum())
        .astype(int)
    )

    sample = df[(df["tradestatus"] == "1") & (df["zt_10"] >= args.min_zt_count)].copy()
    print(f"样本记录数：{len(sample):,}，覆盖交易日：{sample['date'].nunique()}")

    agg = (
        sample.groupby("date")
        .agg(
            sample_count=("code", "nunique"),
            avg_close=("close", "mean"),
            equal_weight_ret=("pctChg", lambda x: pd.to_numeric(x, errors="coerce").mean() / 100.0),
        )
        .reset_index()
    )

    all_dates = pd.DataFrame({"date": sorted(df["date"].unique())})
    agg = all_dates.merge(agg, on="date", how="left")
    agg["sample_count"] = agg["sample_count"].fillna(0).astype(int)
    agg["equal_weight_ret"] = agg["equal_weight_ret"].fillna(0.0)

    agg = agg.sort_values("date").reset_index(drop=True)
    agg["index_value"] = args.base * (1 + agg["equal_weight_ret"]).cumprod()

    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    out_parquet = output_dir / "883410_最近多板_代理.parquet"
    snapshot_path = output_dir / "883410_最近多板_代理_最近10日快照.csv"
    sample_snapshot_path = output_dir / "883410_最近多板_样本成分快照.csv"

    agg.to_parquet(out_parquet, engine="pyarrow", compression="snappy", index=False)

    snapshot = agg.tail(10).copy()
    snapshot.to_csv(snapshot_path, index=False, encoding="utf-8-sig")

    if sample.empty:
        sample_snapshot = pd.DataFrame(columns=["date", "code", "close", "zt_10", "pctChg"])
    else:
        latest_date = sample["date"].max()
        sample_snapshot = (
            sample[sample["date"] == latest_date][["date", "code", "close", "zt_10", "pctChg"]]
            .sort_values(["zt_10", "code"], ascending=[False, True])
            .head(20)
        )
    sample_snapshot.to_csv(sample_snapshot_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 70)
    print("883410 最近多板代理：最近 10 个交易日快照")
    print("=" * 70)
    print(snapshot.to_string(index=False))

    print("\n" + "=" * 70)
    latest_label = sample["date"].max().date() if not sample.empty else "无样本"
    print(f"最新交易日样本成分快照（{latest_label}，前 20 只）")
    print("=" * 70)
    print(sample_snapshot.to_string(index=False))

    print("\n已保存：")
    print(f"  全量 Parquet：{out_parquet}")
    print(f"  最近10日快照：{snapshot_path}")
    print(f"  样本成分快照：{sample_snapshot_path}")


if __name__ == "__main__":
    build(parse_args())
