#!/usr/bin/env python3
"""生成可复现的示例日线 parquet，用于本地验证 build_index.py 与 build_cycles.py。

生成的数据写入 data/raw/A股日线_2024-09-24_至今_不复权.parquet，
恰好位于两个脚本的默认候选查找路径中。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = PROJECT_ROOT / "data" / "raw" / "A股日线_2024-09-24_至今_不复权.parquet"

CODES = (
    [f"sh.60{i:04d}" for i in range(10)]
    + [f"sz.00{i:04d}" for i in range(10)]
    + [f"sz.30{i:04d}" for i in range(10)]
)
TRADING_DAYS = 80


def main() -> None:
    rng = np.random.default_rng(20241217)
    dates = pd.bdate_range("2024-09-24", periods=TRADING_DAYS)

    rows = []
    for code in CODES:
        limit = 0.20 if code.startswith(("sz.30", "sh.688")) else 0.10
        close = float(rng.uniform(8, 60))
        for dt in dates:
            preclose = close
            pct = float(rng.normal(0.2, 2.5))
            kind = rng.random()
            if kind < 0.04:
                # 涨停：收盘触及涨停价
                new_close = round(preclose * (1 + limit), 2)
                high = new_close
                low = round(preclose * (1 - abs(rng.normal(0, 0.8)) / 100), 2)
            elif kind < 0.06:
                # 跌停：收盘触及跌停价
                new_close = round(preclose * (1 - limit), 2)
                low = new_close
                high = round(preclose * (1 + abs(rng.normal(0, 0.8)) / 100), 2)
            else:
                new_close = round(preclose * (1 + pct / 100.0), 2)
                high = round(max(preclose, new_close) * (1 + abs(rng.normal(0, 0.6)) / 100), 2)
                low = round(min(preclose, new_close) * (1 - abs(rng.normal(0, 0.6)) / 100), 2)
            opn = round(preclose * (1 + float(rng.normal(0, 0.8)) / 100), 2)
            high = max(high, opn, new_close)
            low = min(low, opn, new_close)
            pct = round((new_close / preclose - 1) * 100, 3)
            rows.append(
                {
                    "date": dt,
                    "code": code,
                    "preClose": round(preclose, 2),
                    "open": opn,
                    "high": round(high, 2),
                    "low": round(low, 2),
                    "close": new_close,
                    "pctChg": pct,
                    "tradestatus": "1",
                    "isST": "0",
                }
            )
            close = new_close

    df = pd.DataFrame(rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, engine="pyarrow", compression="snappy", index=False)
    print(f"已生成示例数据：{OUT_PATH}（{len(df):,} 行，{len(CODES)} 只股票）")


if __name__ == "__main__":
    main()
