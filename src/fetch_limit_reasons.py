#!/usr/bin/env python3
"""按交易日下载个股涨停/强势归因详情到本地。

数据源（已核实本机可用，通达信 mootdx 不提供涨停原因字段且 TCP 7709 不可连）：
  1. 同花顺题材归因 reason：http://zx.10jqka.com.cn/event/api/getharden/date/{date}/...
  2. 东财涨停池 hybk/lbc/zbc/zttj：https://push2ex.eastmoney.com/getTopicZTPool

仅处理主日线中存在收盘涨停或盘中曾涨停的交易日；每日全市场接口结果落盘为
<output-dir>/YYYY-MM-DD.json，并汇总写出 <output-dir>/limit_reasons_summary.csv。
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import date as _date
from pathlib import Path

import pandas as pd
import requests

try:
    from .build_index import PROJECT_ROOT, load_daily, locate_input
    from .build_cycles import add_flag_columns
except ImportError:
    from build_index import PROJECT_ROOT, load_daily, locate_input
    from build_cycles import add_flag_columns

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "limit_reasons"
DEFAULT_START_DATE = "2026-12-01"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
      "Chrome/117.0.0.0 Safari/537.36")
EM_URL = "https://push2ex.eastmoney.com/getTopicZTPool"
THS_POOL_URL = "https://data.10jqka.com.cn/dataapi/limit_up/limit_up_pool"
THS_POOL_START = "2026-01-01"
EM_PARAMS = {
    "ut": "7eea3edcaed734bea9cbfc24409ed989",
    "dpt": "wz.ztzt",
    "Pageindex": 0,
    "pagesize": 500,
    "sort": "fbt:asc",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="按交易日下载涨停原因并保存到本地")
    p.add_argument("--input", type=Path, default=None, help="主日线 parquet")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--start-date", type=str, default=DEFAULT_START_DATE)
    p.add_argument("--end-date", type=str, default=None, help="默认数据末日")
    p.add_argument("--tol", type=float, default=0.01)
    p.add_argument("--st-change-date", type=str, default="2026-07-06")
    p.add_argument("--min-interval", type=float, default=0.3, help="每日请求间隔（秒）")
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--force", action="store_true", help="已有当日文件时仍重新下载")
    return p.parse_args()


def to_std_code(raw: str) -> str | None:
    """6 位代码转 sh./sz./bj. 标准代码。"""
    digits = "".join(ch for ch in str(raw) if ch.isdigit())
    if len(digits) != 6:
        return None
    if digits.startswith("6"):
        return "sh." + digits
    if digits.startswith(("0", "3")):
        return "sz." + digits
    if digits.startswith(("4", "8", "9")):
        return "bj." + digits
    return None


def _get_json(url: str, params: dict | None, retries: int) -> dict | None:
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, headers={"User-Agent": UA}, timeout=12)
            if r.ok:
                return r.json()
        except Exception:
            pass
        if attempt < retries:
            time.sleep(1.5 * attempt)
    return None


def fetch_ths(trade_date: str, retries: int) -> dict[str, dict]:
    """同花顺当日强势股题材归因。"""
    url = (f"http://zx.10jqka.com.cn/event/api/getharden/date/{trade_date}"
           "/orderby/date/orderway/desc/charset/GBK/")
    data = _get_json(url, None, retries)
    if not data or data.get("errocode", 0) != 0:
        return {}
    out: dict[str, dict] = {}
    for row in (data.get("data") or []):
        code = to_std_code(row.get("code", ""))
        if not code:
            continue
        reason = str(row.get("reason") or "").strip()
        if not reason:
            continue
        out[code] = {
            "name": str(row.get("name") or "").strip(),
            "reason": reason,
            "zhangfu": row.get("zhangfu"),
            "huanshou": row.get("huanshou"),
        }
    return out


def fetch_ths_pool(trade_date: str, retries: int) -> dict[str, dict]:
    """同花顺涨停池（支持 2026 年起历史日期）：含涨停原因 reason_type、连板等。"""
    if trade_date < THS_POOL_START:
        return {}
    params = {
        "page": 1, "limit": 200,
        "field": "199112,10,9001,330323,330324,330325,9002,330329,133971,133970,1968584,3475914,9003,330326,330327,330328,330330,330331,330332,9004",
        "filter": "HS,GEM2STAR", "order_field": "330324", "order_type": "0",
        "date": trade_date.replace("-", ""),
    }
    headers = {"User-Agent": UA, "Referer": "https://data.10jqka.com.cn/"}
    out: dict[str, dict] = {}
    for page in range(1, 11):
        p = dict(params, page=page)
        data = None
        for attempt in range(1, retries + 1):
            try:
                r = requests.get(THS_POOL_URL, params=p, headers=headers, timeout=12)
                if r.ok and r.text.strip().startswith("{"):
                    data = r.json()
                    break
            except Exception:
                pass
            if attempt < retries:
                time.sleep(1.5 * attempt)
        if not data or data.get("status_code", 0) != 0:
            break
        info = (data.get("data") or {}).get("info") or []
        if not info:
            break
        for row in info:
            code = to_std_code(row.get("code", ""))
            if not code:
                continue
            reason = str(row.get("reason_type") or "").strip()
            out[code] = {
                "name": str(row.get("name") or "").strip(),
                "reason": reason,
                "zhangfu": row.get("change_rate"),
                "huanshou": row.get("turnover_rate"),
                "high_days": str(row.get("high_days") or "").strip(),
            }
        pg = (data.get("data") or {}).get("page") or {}
        total = int(pg.get("total") or 0)
        if total <= 0 or page * int(params["limit"]) >= total:
            break
    return out


def fetch_em(trade_date: str, retries: int) -> dict[str, dict]:
    """东财涨停池：行业板块、连板数、炸板次数、涨停统计。"""
    params = dict(EM_PARAMS, date=trade_date.replace("-", ""))
    data = _get_json(EM_URL, params, retries)
    pool = ((data or {}).get("data") or {}).get("pool") or []
    out: dict[str, dict] = {}
    for row in pool:
        code = to_std_code(row.get("c", ""))
        if not code:
            continue
        zttj = row.get("zttj") or {}
        out[code] = {
            "name": str(row.get("n") or "").strip(),
            "hybk": str(row.get("hybk") or "").strip(),
            "lbc": row.get("lbc"),
            "zbc": row.get("zbc"),
            "zttj_days": zttj.get("days"),
            "zttj_ct": zttj.get("ct"),
            "zdp": row.get("zdp"),
        }
    return out


def limit_up_dates(df: pd.DataFrame, start: str, end: str) -> list[str]:
    """挑出主日线中存在收盘涨停或曾涨停的交易日。"""
    d = df[(df["date"] >= start) & (df["date"] <= end)]
    hit = d["close_limit_up"].astype(bool) | d["ever_limit_up"].astype(bool)
    return sorted(d.loc[hit, "date"].astype(str).unique())


def merge_day(trade_date: str, ths: dict[str, dict], em: dict[str, dict],
              pool: dict[str, dict] | None = None) -> dict:
    pool = pool or {}
    items: dict[str, dict] = {}
    for code in sorted(set(ths) | set(em) | set(pool)):
        t = ths.get(code, {})
        e = em.get(code, {})
        p = pool.get(code, {})
        src = []
        if t:
            src.append("ths")
        if p:
            src.append("ths_pool")
        if e:
            src.append("em")
        items[code] = {
            "name": t.get("name") or p.get("name") or e.get("name") or "",
            "reason": t.get("reason") or p.get("reason") or "",
            "hybk": e.get("hybk") or "",
            "lbc": e.get("lbc"),
            "zbc": e.get("zbc"),
            "zttj_days": e.get("zttj_days"),
            "zttj_ct": e.get("zttj_ct"),
            "zhangfu": (t.get("zhangfu") if t.get("zhangfu") is not None
                        else (e.get("zdp") if e.get("zdp") is not None
                              else p.get("zhangfu"))),
            "sources": src,
        }
    return {
        "date": trade_date,
        "ths_count": len(ths),
        "ths_pool_count": len(pool),
        "em_count": len(em),
        "items": items,
    }


def main() -> None:
    args = parse_args()
    out_dir: Path = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_daily(locate_input(args.input))
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["code"].str.startswith(("sh.6", "sz.0", "sz.3"))].copy()
    df = add_flag_columns(df, args.tol, pd.Timestamp(args.st_change_date))
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    end = args.end_date or df["date"].max()
    dates = limit_up_dates(df, args.start_date, end)
    print(f"待处理涨停交易日：{len(dates)}（{dates[0] if dates else '-'} 至 {dates[-1] if dates else '-'}）")

    all_rows = []
    for i, d in enumerate(dates, 1):
        fp = out_dir / f"{d}.json"
        if fp.exists() and not args.force:
            payload = json.loads(fp.read_text(encoding="utf-8"))
        else:
            if i > 1:
                time.sleep(args.min_interval)
            ths = fetch_ths(d, args.max_retries)
            pool = fetch_ths_pool(d, args.max_retries)
            em = fetch_em(d, args.max_retries)
            payload = merge_day(d, ths, em, pool)
            fp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        items = payload["items"]
        print(f"[{i}/{len(dates)}] {d}: 同花顺 {payload['ths_count']}、涨停池 {payload.get('ths_pool_count', 0)}、东财 {payload['em_count']}、合并 {len(items)}", flush=True)
        for code, v in items.items():
            all_rows.append({
                "date": d, "code": code, "name": v["name"], "reason": v["reason"],
                "hybk": v["hybk"], "lbc": v["lbc"], "zbc": v["zbc"],
                "zttj_days": v["zttj_days"], "zttj_ct": v["zttj_ct"],
                "zhangfu": v["zhangfu"], "sources": "+".join(v["sources"]),
            })

    csv_path = out_dir / "limit_reasons_summary.csv"
    fields = ["date", "code", "name", "reason", "hybk", "lbc", "zbc",
              "zttj_days", "zttj_ct", "zhangfu", "sources"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n汇总 CSV：{csv_path}，共 {len(all_rows)} 条；按日 JSON：{out_dir}")


if __name__ == "__main__":
    main()
