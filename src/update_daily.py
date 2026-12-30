#!/usr/bin/env python3
"""增量更新日线、涨停原因、跟踪池与龙图腾看板。

时间口径：
  - 交易日 D 的完整数据在 D 日 16:00 后才视为可用；
  - 每次运行按当前时间计算“可见截止交易日” cutoff：
      * 今天为交易日且已过 16:00 -> 今天；
      * 其他情况 -> 今天之前最近一个交易日（例如第二天 16:00 前仍只看到前一交易日）。
  - 本地只补充到 cutoff，避免盘中/未完成数据进入跟踪池与看板。

数据源：
  - 日线优先 baostock 按交易日拉全市场；
  - 失败或不完整时按股票用东财、腾讯补缺（东财提供成交额/换手，腾讯兜底），
    仍缺失且前一日有收盘价的标的补为停牌行；
  - 新数据写入 a_share_daily_by_date 按日缓存并合并进主 parquet，统一重算派生列。

同步操作：
  - 涨停原因按日下载到 data/limit_reasons 并重建汇总 CSV；
  - 重算跟踪池（track_pool.py --clean）与看板（build_dashboard.py）。

进度通过 reporter 回调上报，由命令行显示。
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import requests

try:
    from .build_index import PROJECT_ROOT
    from .master_store import (read_master, write_master, DEFAULT_MASTER_DIR,
                               LEGACY_MASTER_PARQUET)
    from . import merge_daily
    from . import fetch_limit_reasons as flr
    from . import download_daily as dd
except ImportError:
    from build_index import PROJECT_ROOT
    from master_store import (read_master, write_master, DEFAULT_MASTER_DIR,
                              LEGACY_MASTER_PARQUET)
    import merge_daily
    import fetch_limit_reasons as flr
    import download_daily as dd

MASTER_PATH = DEFAULT_MASTER_DIR if DEFAULT_MASTER_DIR.is_dir() else LEGACY_MASTER_PARQUET
DAILY_DIR = PROJECT_ROOT / "data" / "daily_by_date"
REASONS_DIR = PROJECT_ROOT / "data" / "limit_reasons"
CALENDAR_CACHE = PROJECT_ROOT / "data" / "trade_calendar.json"
BACKUP_DIR = PROJECT_ROOT / "data" / "backup"
BACKUP_PREFIX = "master_pre_update"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
DASH_HTML = DASHBOARD_DIR / "tracking_dashboard.html"
CUTOFF_HOUR = 16
MIN_ROWS_PER_DAY = 1000
BS_LOGIN_RETRIES = 3
BS_LOGIN_BACKOFF = (0.5, 1.5, 3.0)
BS_FETCH_RETRIES = 2
ST_CHANGE_DATE = pd.Timestamp("2026-07-06")

CACHE_COLS = [
    "date", "code", "open", "high", "low", "close", "preclose",
    "volume", "amount", "turn", "tradestatus", "pctChg", "isST",
    "high_pct", "low_pct", "limit_ratio",
]
CORE_COLS = [
    "date", "code", "open", "high", "low", "close", "preclose",
    "volume", "amount", "turn", "tradestatus", "pctChg", "isST",
]
EM_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
EM_HEADERS = {"User-Agent": "Mozilla/5.0"}

_BS_READY = False


# ---------------------------------------------------------------------------
# 基础工具与交易日历
# ---------------------------------------------------------------------------

def master_max_date() -> str | None:
    if not MASTER_PATH.exists():
        return None
    s = read_master(MASTER_PATH, columns=["date"])["date"]
    if s.empty:
        return None
    return pd.to_datetime(s).max().strftime("%Y-%m-%d")


def _load_cal_cache() -> dict[str, bool]:
    try:
        obj = json.loads(CALENDAR_CACHE.read_text(encoding="utf-8"))
        days = obj.get("days") if isinstance(obj, dict) else None
        if isinstance(days, dict):
            return {str(k): bool(v) for k, v in days.items()}
    except Exception:
        pass
    return {}


def _save_cal_cache(days: dict[str, bool]) -> None:
    try:
        CALENDAR_CACHE.parent.mkdir(parents=True, exist_ok=True)
        CALENDAR_CACHE.write_text(
            json.dumps({"updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "days": days}, ensure_ascii=False, indent=0),
            encoding="utf-8")
    except Exception:
        pass


def _reset_baostock_socket() -> None:
    """清理 baostock 全局 socket：库内 connect 失败仍会写入未连接 socket，需主动清掉。"""
    try:
        import baostock.common.context as bs_ctx
        sock = getattr(bs_ctx, "default_socket", None)
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass
            setattr(bs_ctx, "default_socket", None)
    except Exception:
        pass


def _baostock_probe() -> bool:
    """轻量交易日历查询，确认登录后的 socket 实际可收发数据。"""
    try:
        import baostock as bs
        rs = bs.query_trade_dates(start_date="2026-01-01", end_date="2026-01-05")
        return rs.error_code == "0" and bool(rs.next())
    except Exception:
        return False


def ensure_baostock() -> bool:
    global _BS_READY
    if _BS_READY:
        return True
    try:
        import baostock as bs
    except Exception as exc:
        print(f"baostock 模块不可用：{type(exc).__name__}: {exc}")
        return False
    for attempt in range(1, BS_LOGIN_RETRIES + 1):
        _reset_baostock_socket()
        try:
            lg = bs.login()
            code = getattr(lg, "error_code", "")
            msg = getattr(lg, "error_msg", "")
            if code == "0" and _baostock_probe():
                _BS_READY = True
                return True
            print(f"baostock 登录/探活失败（{attempt}/{BS_LOGIN_RETRIES}）：{code} {msg}")
        except Exception as exc:
            print(f"baostock 登录异常（{attempt}/{BS_LOGIN_RETRIES}）：{type(exc).__name__}: {exc}")
        if attempt < BS_LOGIN_RETRIES:
            time.sleep(BS_LOGIN_BACKOFF[min(attempt - 1, len(BS_LOGIN_BACKOFF) - 1)])
    return False


def logout_baostock() -> None:
    global _BS_READY
    try:
        import baostock as bs
        bs.logout()
    except Exception:
        pass
    _reset_baostock_socket()
    _BS_READY = False


def get_trade_dates(start_date: str, end_date: str,
                    use_network: bool = True) -> list[str]:
    """返回区间内交易日（升序）；优先 baostock 交易日历，失败用本地缓存+工作日兜底。"""
    cache = _load_cal_cache()
    if use_network and ensure_baostock():
        try:
            import baostock as bs
            rs = bs.query_trade_dates(start_date=start_date, end_date=end_date)
            if rs.error_code == "0":
                changed = False
                while rs.next():
                    row = rs.get_row_data()
                    if len(row) >= 2:
                        val = row[1] == "1"
                        if cache.get(row[0]) != val:
                            changed = True
                        cache[row[0]] = val
                if changed or not CALENDAR_CACHE.exists():
                    _save_cal_cache(cache)
        except Exception:
            pass
    out: list[str] = []
    cur = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()
    while cur <= end_ts:
        ds = cur.strftime("%Y-%m-%d")
        if ds in cache:
            flag = cache[ds]
        else:
            flag = cur.weekday() < 5
        if flag:
            out.append(ds)
        cur += pd.Timedelta(days=1)
    return out


def get_schedule(now: datetime | None = None, use_network: bool = True) -> dict:
    """计算当前可见截止交易日与本地待补交易日列表。"""
    now = now or datetime.now()
    today = now.date()
    today_s = today.isoformat()
    mmax = master_max_date()

    cal_start = today - timedelta(days=30)
    if mmax:
        cal_start = min(cal_start, pd.Timestamp(mmax).date() + timedelta(days=1))
    cal_end = today + timedelta(days=1)
    trade_dates = get_trade_dates(cal_start.isoformat(), cal_end.isoformat(),
                                  use_network=use_network)

    cutoff = None
    for d in trade_dates:
        if d < today_s or (d == today_s and now.hour >= CUTOFF_HOUR):
            cutoff = d
    missing: list[str] = []
    if cutoff:
        missing = [d for d in trade_dates
                   if (mmax is None or d > mmax) and d <= cutoff]
    return {
        "now": now.strftime("%Y-%m-%d %H:%M:%S"),
        "today": today_s,
        "cutoff_date": cutoff,
        "master_max": mmax,
        "missing_dates": missing,
        "is_trading_day": today_s in trade_dates,
    }


# ---------------------------------------------------------------------------
# 日线下载：baostock -> 东财补缺 -> 腾讯补缺 -> 停牌兜底
# ---------------------------------------------------------------------------

def _normalize_day_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out["code"] = out["code"].astype(str)
    for c in CORE_COLS:
        if c not in out.columns:
            out[c] = np.nan
    for c in ("open", "high", "low", "close", "preclose", "volume",
              "amount", "turn", "pctChg"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["tradestatus"] = out["tradestatus"].astype(str)
    out["isST"] = out["isST"].astype(str)
    out = out[out["code"].str.startswith(("sh.6", "sz.0", "sz.3"))]
    out = out.dropna(subset=["date"])
    out = out.drop_duplicates(subset=["code"], keep="last")
    return out.reset_index(drop=True)


def fetch_baostock_day(trade_date: str) -> pd.DataFrame | None:
    """拉全市场日线；连接或行数异常时重登录重试，确认不可用后才交回降级。"""
    global _BS_READY
    if not ensure_baostock():
        return None
    for attempt in range(1, BS_FETCH_RETRIES + 1):
        try:
            df = dd.fetch_one_date(trade_date, max_retries=1)
        except Exception as exc:
            df = None
            print(f"baostock 日线异常（{attempt}/{BS_FETCH_RETRIES}）：{type(exc).__name__}: {exc}")
        out = _normalize_day_df(df) if df is not None and not df.empty else None
        if out is not None and len(out) >= MIN_ROWS_PER_DAY:
            return out
        print(f"baostock 日线不足或为空（{attempt}/{BS_FETCH_RETRIES}）：{trade_date}")
        if attempt < BS_FETCH_RETRIES:
            _BS_READY = False
            logout_baostock()
            ensure_baostock()
    return None


def fetch_eastmoney_one(std_code: str, trade_date: str,
                        prev_isst: str = "0",
                        prev_close: float | None = None) -> dict | None:
    digits = std_code.split(".")[-1]
    secid = ("1." if std_code.startswith("sh.") else "0.") + digits
    params = {
        "secid": secid,
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": "101", "fqt": "0",
        "beg": trade_date.replace("-", ""),
        "end": trade_date.replace("-", ""),
    }
    try:
        r = requests.get(EM_URL, params=params, headers=EM_HEADERS, timeout=10)
        if not r.ok:
            return None
        data = (r.json() or {}).get("data") or {}
        klines = data.get("klines") or []
        for line in klines:
            p = str(line).split(",")
            if len(p) < 11 or p[0] != trade_date:
                continue
            pre = data.get("preKPrice")
            try:
                pre = float(pre)
            except (TypeError, ValueError):
                pre = prev_close
            close = float(p[2])
            if pre is None or not np.isfinite(pre) or pre <= 0:
                return None
            name = str(data.get("name") or "")
            isst = "1" if "ST" in name.upper() else (prev_isst or "0")
            return {
                "date": trade_date, "code": std_code,
                "open": float(p[1]), "high": float(p[3]), "low": float(p[4]),
                "close": close, "preclose": pre,
                "volume": float(p[5]) * 100.0,  # 东财单位手 -> 股
                "amount": float(p[6]) if p[6] not in ("", "-") else np.nan,
                "turn": float(p[10]) if p[10] not in ("", "-") else np.nan,
                "tradestatus": "1", "pctChg": (close / pre - 1) * 100,
                "isST": isst,
            }
    except Exception:
        return None
    return None


def fetch_tencent_one(std_code: str, trade_date: str,
                      prev_isst: str = "0",
                      prev_close: float | None = None) -> dict | None:
    try:
        try:
            from .fetch_daily_skill import fetch_tencent
        except ImportError:
            from fetch_daily_skill import fetch_tencent
        df = fetch_tencent(std_code, trade_date, trade_date)
    except Exception:
        return None
    if df is None or df.empty:
        return None
    df = df[df["date"].astype(str).str[:10] == trade_date]
    if df.empty:
        return None
    r = df.iloc[0]
    pre = float(r["preclose"]) if pd.notna(r.get("preclose")) else prev_close
    close = float(r["close"])
    return {
        "date": trade_date, "code": std_code,
        "open": float(r["open"]), "high": float(r["high"]), "low": float(r["low"]),
        "close": close, "preclose": pre,
        "volume": float(r["volume"]),  # fetch_tencent 已按板块统一换算为股
        "amount": np.nan, "turn": np.nan,
        "tradestatus": "1",
        "pctChg": (close / pre - 1) * 100 if pre else np.nan,
        "isST": str(r.get("isST", prev_isst or "0")),
    }


def fetch_market_day(trade_date: str, expected_codes: set[str],
                     prev_close: dict[str, float], prev_isst: dict[str, str],
                     workers: int = 8,
                     report=None) -> pd.DataFrame:
    """获取某交易日全市场日线：baostock 优先，缺的股票依次用东财、腾讯补齐。"""
    frames: list[pd.DataFrame] = []

    def emit(frac: float, msg: str):
        if report:
            report(max(0.0, min(1.0, frac)), msg)

    emit(0.02, "尝试 baostock 全市场日线...")
    base = fetch_baostock_day(trade_date)
    have: set[str] = set()
    if base is not None and not base.empty:
        frames.append(base)
        have |= set(base["code"].astype(str))
        emit(0.12, f"baostock 返回 {len(base)} 行")
    else:
        emit(0.10, "baostock 不可用，切换东财/腾讯补缺")

    missing = sorted(c for c in expected_codes if c not in have)
    if missing:
        total = len(missing)
        rows: list[dict] = []
        done = 0
        lock = threading.Lock()
        progress_step = max(1, min(100, total // 25))

        def work(code: str):
            row = fetch_eastmoney_one(code, trade_date,
                                      prev_isst.get(code, "0"),
                                      prev_close.get(code))
            if row is None:
                row = fetch_tencent_one(code, trade_date,
                                        prev_isst.get(code, "0"),
                                        prev_close.get(code))
            return row

        failed: list[str] = []
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = {ex.submit(work, c): c for c in missing}
            for fut in as_completed(futs):
                try:
                    row = fut.result()
                except Exception:
                    row = None
                done += 1
                if row is not None:
                    with lock:
                        rows.append(row)
                else:
                    failed.append(futs[fut])
                if done % progress_step == 0 or done == total:
                    frac = 0.12 + 0.84 * done / total
                    emit(frac, f"东财/腾讯补缺 {done}/{total}，成功 {len(rows)}")

        # 补缺失败多为临时网络/限流，先重试再判定，避免把大量正常股票误当停牌
        for attempt in range(1, 3):
            if not failed:
                break
            retry_codes = sorted(failed)
            emit(0.96, f"第 {attempt} 轮重试失败股票 {len(retry_codes)} 只")
            time.sleep(1.0)
            still: list[str] = []
            with ThreadPoolExecutor(max_workers=max(1, min(4, workers))) as ex:
                futs = {ex.submit(work, c): c for c in retry_codes}
                for fut in as_completed(futs):
                    try:
                        row = fut.result()
                    except Exception:
                        row = None
                    if row is not None:
                        with lock:
                            rows.append(row)
                    else:
                        still.append(futs[fut])
            failed = still

        if rows:
            sup = _normalize_day_df(pd.DataFrame(rows))
            frames.append(sup)
            have |= set(sup["code"].astype(str))

    if frames:
        out = pd.concat(frames, ignore_index=True)
        out = _normalize_day_df(out)
    else:
        out = pd.DataFrame(columns=CORE_COLS)

    if len(out) < MIN_ROWS_PER_DAY:
        raise RuntimeError(
            f"{trade_date} 日线下载不足：仅 {len(out)} 行（所有可用数据源均未取全）")

    # 仍缺且前一日有收盘价的标的补为停牌行，保持交易日连续；
    # 但缺失比例过高说明数据源异常，直接报错让更新重试，不写入错误的停牌占位
    still_missing = sorted(c for c in expected_codes if c not in set(out["code"]))
    if expected_codes and len(still_missing) / max(1, len(expected_codes)) > 0.05:
        raise RuntimeError(
            f"{trade_date} 日线缺失过多：{len(still_missing)}/{len(expected_codes)} 只"
            f"（数据源大面积失败），已中止写入，请稍后重试")
    syn_rows = []
    for code in still_missing:
        pc = prev_close.get(code)
        if pc is None or not np.isfinite(pc) or pc <= 0:
            continue
        syn_rows.append({
            "date": trade_date, "code": code,
            "open": pc, "high": pc, "low": pc, "close": pc, "preclose": pc,
            "volume": np.nan, "amount": np.nan, "turn": np.nan,
            "tradestatus": "0", "pctChg": np.nan,
            "isST": prev_isst.get(code, "0"),
        })
    if syn_rows:
        out = pd.concat([out, pd.DataFrame(syn_rows)], ignore_index=True)
        out = _normalize_day_df(out)
        emit(1.0, f"补停牌 {len(syn_rows)} 只，共 {len(out)} 行")
    else:
        emit(1.0, f"共 {len(out)} 行")
    return out


# ---------------------------------------------------------------------------
# 合并本地文件
# ---------------------------------------------------------------------------

def merge_new_dates(rows_by_date: dict[str, pd.DataFrame]) -> None:
    if not rows_by_date:
        return
    if not MASTER_PATH.exists():
        raise RuntimeError(f"主日线文件不存在：{MASTER_PATH}")
    master = merge_daily.normalize(read_master(MASTER_PATH))
    master_cols = list(master.columns)
    new_frames: list[pd.DataFrame] = []
    DAILY_DIR.mkdir(parents=True, exist_ok=True)

    for ds, raw in sorted(rows_by_date.items()):
        df = merge_daily.normalize(_normalize_day_df(raw))
        for c in master_cols:
            if c not in df.columns:
                df[c] = np.nan
        df = df[master_cols]
        new_frames.append(df)

        # 按日缓存：仅保留核心 16 列（与 download_daily.KEEP_COLS 一致）
        cache = df.copy()
        cache = cache[[c for c in CACHE_COLS if c in cache.columns]]
        cache = dd.add_derived(cache)
        cache = cache[[c for c in CACHE_COLS if c in cache.columns]]
        cache["date"] = pd.to_datetime(cache["date"]).dt.strftime("%Y-%m-%d")
        cache = merge_daily.fix_suspended(cache)
        cache.to_parquet(DAILY_DIR / f"daily_{ds.replace('-', '')}.parquet",
                         engine="pyarrow", compression="snappy", index=False)

    new_date_set = {pd.Timestamp(ds) for ds in rows_by_date}
    master = master[~pd.to_datetime(master["date"]).isin(new_date_set)]
    merged = pd.concat([master] + new_frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["date", "code"], keep="last")
    merged = merge_daily.compute_derived(merged)
    merged = merged[[c for c in master_cols]]
    write_master(merged, MASTER_PATH,
                 backup_dir=BACKUP_DIR, backup_prefix=BACKUP_PREFIX)


# ---------------------------------------------------------------------------
# 涨停原因
# ---------------------------------------------------------------------------

def _rebuild_reasons_summary() -> None:
    files = sorted(REASONS_DIR.glob("*.json"))
    rows = []
    for fp in files:
        try:
            obj = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        d = str(obj.get("date") or fp.stem)
        for code, v in (obj.get("items") or {}).items():
            rows.append({
                "date": d, "code": code,
                "name": v.get("name", ""), "reason": v.get("reason", ""),
                "hybk": v.get("hybk", ""), "lbc": v.get("lbc"),
                "zbc": v.get("zbc"),
                "zttj_days": v.get("zttj_days"), "zttj_ct": v.get("zttj_ct"),
                "zhangfu": v.get("zhangfu"),
                "sources": "+".join(v.get("sources") or []),
            })
    fields = ["date", "code", "name", "reason", "hybk", "lbc", "zbc",
              "zttj_days", "zttj_ct", "zhangfu", "sources"]
    with (REASONS_DIR / "limit_reasons_summary.csv").open(
            "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def update_limit_reasons(check_dates: list[str], reporter,
                         pct0: float, pct1: float) -> list[str]:
    if not check_dates:
        return []
    REASONS_DIR.mkdir(parents=True, exist_ok=True)
    master = read_master(
        MASTER_PATH, columns=["date", "close_limit_up", "ever_limit_up"])
    master["date_s"] = pd.to_datetime(master["date"]).dt.strftime("%Y-%m-%d")
    cand = master[master["date_s"].isin(set(check_dates))]
    hit = cand["close_limit_up"].astype(bool) | cand["ever_limit_up"].astype(bool)
    hit_dates = sorted(cand.loc[hit, "date_s"].unique())
    todo = [d for d in hit_dates if not (REASONS_DIR / f"{d}.json").exists()]
    if not todo:
        reporter(pct1, "涨停原因", "无需下载新的涨停原因")
        return []
    written = []
    for i, d in enumerate(todo, 1):
        reporter(pct0 + (pct1 - pct0) * (i - 1) / len(todo),
                 "涨停原因", f"下载 {d}（{i}/{len(todo)}）")
        if i > 1:
            time.sleep(0.3)
        ths = flr.fetch_ths(d, 3)
        pool = flr.fetch_ths_pool(d, 3)
        em = flr.fetch_em(d, 3)
        payload = flr.merge_day(d, ths, em, pool)
        (REASONS_DIR / f"{d}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        written.append(d)
        reporter(pct0 + (pct1 - pct0) * i / len(todo),
                 "涨停原因", f"{d} 完成：同花顺 {payload['ths_count']}、涨停池 {payload.get('ths_pool_count', 0)}、东财 {payload['em_count']}")
    _rebuild_reasons_summary()
    return written


# ---------------------------------------------------------------------------
# 子进程：重算跟踪池与看板
# ---------------------------------------------------------------------------

def _run_script(script: str, args: list[str], reporter,
                pct0: float, pct1: float, stage: str, message: str) -> None:
    reporter(pct0, stage, message)
    fp = PROJECT_ROOT / "src" / script
    res = subprocess.run([sys.executable, str(fp), *args],
                         cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        tail = (res.stderr or res.stdout or "").strip()[-1500:]
        raise RuntimeError(f"{script} 执行失败：{tail}")
    reporter(pct1, stage, f"{stage}完成")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def detect_corrupt_dates(limit: int = 10) -> list[str]:
    """检查最近按日缓存：停牌占比异常偏高的交易日视为数据源异常，需重新下载修复。"""
    bad: list[str] = []
    for fp in sorted(DAILY_DIR.glob("daily_*.parquet"))[-limit:]:
        try:
            df = pd.read_parquet(fp, columns=["tradestatus"])
        except Exception:
            continue
        if df.empty:
            continue
        sus = ~df["tradestatus"].astype(str).str.strip().isin(["1", "1.0"])
        if float(sus.mean()) > 0.10:
            digits = fp.stem.split("_")[-1]
            if len(digits) == 8 and digits.isdigit():
                bad.append(f"{digits[:4]}-{digits[4:6]}-{digits[6:]}")
    return sorted(bad)


def _dashboard_stale() -> bool:
    """看板文件缺失或早于最新按日缓存（说明有新数据未重建看板）。"""
    if not DASH_HTML.exists():
        return True
    try:
        html_m = DASH_HTML.stat().st_mtime
        caches = list(DAILY_DIR.glob("daily_*.parquet"))
        if not caches:
            return False
        latest = max(p.stat().st_mtime for p in caches)
        return latest > html_m + 5
    except Exception:
        return False


def check_and_update(now: datetime | None = None, force_rebuild: bool = False,
                     reporter=None, workers: int = 8,
                     do_reasons: bool = True, do_rebuild: bool = True) -> dict:
    reporter = reporter or (lambda *a, **k: None)
    now = now or datetime.now()
    result = {
        "ok": True, "cutoff_date": None, "master_max_before": None,
        "master_max_after": None, "downloaded": [], "repaired": [], "reasons": [],
    }
    try:
        reporter(1, "检查日期", "读取交易日历与本地数据日期")
        sched = get_schedule(now, use_network=True)
        missing = sched["missing_dates"]
        repaired = [d for d in detect_corrupt_dates() if d not in missing]
        todo_dates = sorted(set(missing) | set(repaired))
        result["cutoff_date"] = sched["cutoff_date"]
        result["master_max_before"] = sched["master_max"]
        result["repaired"] = repaired
        reporter(3, "检查日期",
                 f"今天 {sched['today']}，可见截止交易日 {sched['cutoff_date'] or '-'}，"
                 f"本地最新 {sched['master_max'] or '-'}，待补 {len(missing)} 个交易日"
                 + (f"，需修复异常日 {len(repaired)} 个" if repaired else ""))

        if not todo_dates and not force_rebuild:
            if _dashboard_stale():
                force_rebuild = True
                reporter(5, "检查日期", "看板文件缺失或早于最新数据，触发重建")
            else:
                result["master_max_after"] = sched["master_max"]
                reporter(100, "完成", "数据已是最新，无需更新")
                return result

        rows_by_date: dict[str, pd.DataFrame] = {}
        if todo_dates:
            master = read_master(MASTER_PATH)
            master["date"] = pd.to_datetime(master["date"])
            before = master[master["date"] < pd.Timestamp(todo_dates[0])]
            base_date = (before["date"].max() if not before.empty
                         else master["date"].max())
            last_rows = master[master["date"] == base_date].copy()
            expected_codes = set(last_rows["code"].astype(str))
            prev_close = dict(zip(last_rows["code"].astype(str),
                                  last_rows["close"].astype(float)))
            prev_isst = dict(zip(last_rows["code"].astype(str),
                                 last_rows["isST"].astype(str)))
            total = len(todo_dates)
            for idx, d in enumerate(todo_dates):
                p0 = 8 + 48 * idx / total
                p1 = 8 + 48 * (idx + 1) / total
                tag = "修复" if d in repaired else ""
                reporter(p0, "下载日线",
                         f"{d}（{idx + 1}/{total}）{tag}开始下载")
                df = fetch_market_day(
                    d, expected_codes, prev_close, prev_isst,
                    workers=workers,
                    report=lambda frac, msg, p0=p0, p1=p1, d=d,
                           idx=idx, total=total, tag=tag: reporter(
                        p0 + (p1 - p0) * frac, "下载日线",
                        f"{d}（{idx + 1}/{total}）{tag}{msg}"))
                rows_by_date[d] = df
                expected_codes = set(df["code"].astype(str))
                prev_close = dict(zip(df["code"].astype(str),
                                      df["close"].astype(float)))
                prev_isst = dict(zip(df["code"].astype(str),
                                     df["isST"].astype(str)))
            reporter(56, "合并数据", f"合并 {len(rows_by_date)} 个交易日到主文件与按日缓存")
            merge_new_dates(rows_by_date)
            result["downloaded"] = list(missing)
            reporter(64, "合并数据", "主文件与按日缓存已更新")

        if do_reasons:
            check_dates = set(todo_dates)
            cutoff = result["cutoff_date"]
            if cutoff:
                cal_start = (pd.Timestamp(cutoff) - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
                recent = get_trade_dates(cal_start, cutoff, use_network=False)
                check_dates.update(recent[-5:])
            result["reasons"] = update_limit_reasons(
                sorted(check_dates), reporter, 64, 76)

        if do_rebuild:
            _run_script("track_pool.py", ["--clean"], reporter, 76, 88,
                        "重算跟踪池", "重算跟踪池（约 1-2 分钟）")
            _run_script("build_dashboard.py", [], reporter, 88, 99,
                        "生成看板", "生成龙图腾看板（单文件 HTML）")

        result["master_max_after"] = master_max_date()
        if missing:
            msg = f"更新完成，新增 {len(missing)} 个交易日"
        elif repaired:
            msg = f"更新完成，修复异常交易日 {len(repaired)} 个"
        else:
            msg = "看板已重建"
        reporter(100, "完成", msg)
        return result
    finally:
        logout_baostock()


def _cli_reporter():
    state = {"last_pct": -100.0, "last_stage": None}

    def bar(pct: float, width: int = 22) -> str:
        n = int(round(width * max(0.0, min(100.0, pct)) / 100.0))
        return "█" * n + "░" * (width - n)

    def cb(percent, stage="", message="", current=None, total=None):
        pct = float(percent)
        if stage != state["last_stage"] or pct >= state["last_pct"] + 1 or pct >= 100:
            state["last_stage"] = stage
            state["last_pct"] = pct
            print(f"[{bar(pct)}] {pct:5.1f}% {stage} · {message}", flush=True)
    return cb


def _state_reporter():
    """命令行进度 + 写入 _UPDATE_STATE 供看板 /status 轮询显示进度条。"""
    cli = _cli_reporter()

    def cb(percent, stage="", message="", current=None, total=None):
        try:
            pct = max(0.0, min(100.0, float(percent)))
        except (TypeError, ValueError):
            pct = 0.0
        _set_state(progress={
            "percent": round(pct, 1),
            "stage": str(stage or ""),
            "message": str(message or ""),
            "at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
        cli(percent, stage, message, current, total)
    return cb


def parse_now(s: str | None) -> datetime | None:
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise argparse.ArgumentTypeError(f"无法解析时间：{s}")


WATCH_LOCK_PORT = 47653
CONTROL_PORT = 8766

_STATE_LOCK = threading.Lock()
_UPDATE_RUN_LOCK = threading.Lock()
_UPDATE_STATE: dict = {
    "busy": False, "last": None, "error": None,
    "started_at": None, "finished_at": None, "progress": None,
}


def _acquire_watch_lock() -> socket.socket | None:
    """用本地端口占用保证同一时间只有一个常驻更新进程。"""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", WATCH_LOCK_PORT))
        s.listen(1)
        return s
    except OSError:
        s.close()
        return None


def _log(msg: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def _set_state(**kw) -> None:
    with _STATE_LOCK:
        _UPDATE_STATE.update(kw)


def run_update_job(now: datetime | None = None, force: bool = False,
                   workers: int = 8, tag: str = "更新") -> dict:
    """执行一次更新（自动与手动共用，串行执行避免并发写主文件）。"""
    with _UPDATE_RUN_LOCK:
        started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _set_state(busy=True, last=None, error=None, started_at=started,
                   finished_at=None, progress=None)
        _log(f"{tag}开始" + ("（强制重建）" if force else ""))
        try:
            res = check_and_update(now=now, force_rebuild=force,
                                   reporter=_state_reporter(), workers=workers)
            _set_state(last=res)
            _log(f"{tag}完成：" + json.dumps(res, ensure_ascii=False))
            return res
        except Exception as exc:
            _set_state(error=str(exc))
            _log(f"{tag}失败：{exc}")
            raise
        finally:
            _set_state(busy=False,
                       finished_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            logout_baostock()


class _ControlHandler(BaseHTTPRequestHandler):
    server_version = "AShareQuantControl/1.0"

    def log_message(self, fmt, *args):
        pass

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Private-Network", "true")

    def _json(self, obj: dict, code: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        self._handle()

    def do_POST(self):
        self._handle()

    def _handle(self) -> None:
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/ping":
            with _STATE_LOCK:
                busy = bool(_UPDATE_STATE["busy"])
            self._json({"ok": True, "service": "a-share-quant", "busy": busy})
            return
        if u.path == "/status":
            with _STATE_LOCK:
                st = dict(_UPDATE_STATE)
            st["ok"] = True
            try:
                st["master_max"] = master_max_date()
            except Exception:
                st["master_max"] = None
            self._json(st)
            return
        if u.path == "/update":
            force = q.get("force", ["0"])[0] in ("1", "true", "True")
            with _STATE_LOCK:
                if _UPDATE_STATE["busy"]:
                    busy = True
                else:
                    busy = False
                    _UPDATE_STATE.update(busy=True, last=None, error=None,
                                         finished_at=None, progress=None,
                                         started_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            if busy:
                self._json({"ok": True, "busy": True, "started": False})
                return
            threading.Thread(target=_run_manual_update, args=(force,),
                             name="manual-update", daemon=True).start()
            self._json({"ok": True, "busy": True, "started": True})
            return
        self._json({"ok": False, "error": "not found"}, 404)


def _run_manual_update(force: bool) -> None:
    try:
        run_update_job(now=None, force=force, tag="手动更新")
    except Exception:
        pass


def start_control_server(port: int = CONTROL_PORT):
    """启动本地 HTTP 控制服务，供看板「更新」按钮触发手动更新。"""
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", port), _ControlHandler)
    except OSError as exc:
        _log(f"控制服务端口 {port} 不可用（{exc}），手动更新按钮将不可用")
        return None
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, name="control-http",
                     daemon=True).start()
    _log(f"本地更新控制服务已启动：http://127.0.0.1:{port}")
    return srv


def watch_loop(interval_minutes: int = 10, workers: int = 8,
               control_port: int = CONTROL_PORT) -> None:
    """常驻监听：交易日 16:00 后自动补齐当日数据，当日完成即休眠到次日。"""
    lock = _acquire_watch_lock()
    if lock is None:
        _log("已有常驻更新进程在运行，本进程退出")
        return
    srv = start_control_server(control_port)
    interval = max(1, interval_minutes) * 60
    done_day: str | None = None
    last_try: datetime | None = None
    _log("常驻更新已启动：每日 16:00 后自动检查并补齐日线/涨停原因/跟踪池/看板")
    try:
        while True:
            now = datetime.now()
            today = now.date().isoformat()
            if now.hour >= CUTOFF_HOUR and done_day != today:
                due = last_try is None or (now - last_try).total_seconds() >= interval
                if due:
                    last_try = now
                    try:
                        _log("开始检查并更新")
                        res = run_update_job(now=now, workers=workers, tag="自动更新")
                        sched = get_schedule(now, use_network=False)
                        logout_baostock()
                        if res.get("ok") and not sched["missing_dates"]:
                            done_day = today
                        else:
                            _log("仍待补交易日：" + json.dumps(
                                sched["missing_dates"], ensure_ascii=False))
                    except Exception as exc:
                        _log(f"更新失败（{interval_minutes} 分钟后重试）：{exc}")
                    time.sleep(30)
                    continue
            time.sleep(60)
    except KeyboardInterrupt:
        _log("常驻更新已退出")
    finally:
        if srv:
            try:
                srv.shutdown()
            except Exception:
                pass
        lock.close()


def main() -> None:
    p = argparse.ArgumentParser(description="增量更新日线、涨停原因、跟踪池与看板")
    p.add_argument("--now", type=str, default=None,
                   help="覆盖当前时间（测试用，如 '2026-12-28 16:05'）")
    p.add_argument("--force-rebuild", action="store_true",
                   help="无新交易日时也重算跟踪池与看板")
    p.add_argument("--check", action="store_true",
                   help="只检查并打印交易日历/截止日期/待补日期，不更新")
    p.add_argument("--watch", action="store_true",
                   help="常驻监听：交易日 16:00 后自动更新，直到当日补齐")
    p.add_argument("--interval", type=int, default=10,
                   help="常驻监听模式下失败重试间隔（分钟，默认 10）")
    p.add_argument("--port", type=int, default=CONTROL_PORT,
                   help=f"常驻监听模式下本地更新控制服务端口（默认 {CONTROL_PORT}）")
    p.add_argument("--workers", type=int, default=8, help="东财/腾讯补缺并发数")
    args = p.parse_args()
    now = parse_now(args.now)

    if args.check:
        sched = get_schedule(now, use_network=True)
        logout_baostock()
        print(json.dumps(sched, ensure_ascii=False, indent=2))
        return

    if args.watch:
        log_path = PROJECT_ROOT / "data" / "auto_update.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8", buffering=1) as logf:
            sys.stdout = logf
            sys.stderr = logf
            watch_loop(args.interval, args.workers, args.port)
        return

    try:
        res = check_and_update(now=now, force_rebuild=args.force_rebuild,
                               reporter=_cli_reporter(), workers=args.workers)
        print(json.dumps(res, ensure_ascii=False))
    except Exception as exc:
        print(f"更新失败：{exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
