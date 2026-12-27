#!/usr/bin/env python3
"""枚举 A 股代码空间，通过腾讯批量行情接口探测真实股票，生成全市场代码清单。

腾讯 qt.gtimg.cn 一次可查数百个代码，返回带引号且字段数足够的即为有效证券。
按项目约定只保留沪深 A 股：sh.6 / sz.0 / sz.3。
输出：data/universe.txt（每行一个 sh.600519 / sz.000001 形式代码）。
"""
from __future__ import annotations

import time
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / "data" / "universe.txt"
BATCH = 400
UA = {"User-Agent": "Mozilla/5.0"}

# 代码段（6 位数字前缀 + 3 位序号）
PREFIXES = [
    ("sh", "600", 1000), ("sh", "601", 1000), ("sh", "603", 1000),
    ("sh", "605", 1000), ("sh", "688", 1000),
    ("sz", "000", 1000), ("sz", "001", 1000), ("sz", "002", 1000),
    ("sz", "003", 1000), ("sz", "300", 1000), ("sz", "301", 1000),
]


def probe(batch: list[str]) -> list[str]:
    if not batch:
        return []
    resp = requests.get("https://qt.gtimg.cn/q=" + ",".join(batch),
                        headers=UA, timeout=15)
    txt = resp.content.decode("gbk", errors="ignore")
    valid = []
    for line in txt.strip().split(";"):
        if '"' not in line:
            continue
        key = line.split("=")[0].strip()
        vals = line.split('"')[1].split("~")
        if len(vals) < 4 or not vals[2]:
            continue
        # key 形如 v_sh600000；vals[2] 为 6 位纯数字代码
        raw = key[2:] if key.startswith("v_") else key  # sh600000
        digits = "".join(ch for ch in vals[2] if ch.isdigit())
        if len(digits) != 6:
            continue
        mkt = "sh" if raw.startswith("sh") else "sz"
        code = f"{mkt}.{digits}"
        if code.startswith(("sh.6", "sz.0", "sz.3")):
            valid.append(code)
    return valid


def main() -> None:
    codes: list[str] = []
    for mkt, pfx, n in PREFIXES:
        seq = [f"{mkt}{pfx}{i:03d}" for i in range(n)]
        found = []
        for j in range(0, len(seq), BATCH):
            try:
                found.extend(probe(seq[j:j + BATCH]))
            except Exception:
                pass
            time.sleep(0.05)
        print(f"{mkt}{pfx}: {len(found)} 只")
        codes.extend(found)

    codes = sorted(set(codes))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(codes) + "\n", encoding="utf-8")
    print(f"全市场 A 股合计：{len(codes)} 只 -> {OUT}")


if __name__ == "__main__":
    main()
