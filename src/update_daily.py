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

进度通过 reporter 回调上报，可由命令行或本地服务页面显示。
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

try:
    from .build_index import PROJECT_ROOT
    from . import merge_daily
    from . import fetch_limit_reasons as flr
    from . import download_daily as dd
except ImportError:
    from build_index import PROJECT_ROOT
    import merge_daily
    import fetch_limit_reasons as flr
    import download_daily as dd

MASTER_PATH = PROJECT_ROOT / "A股日线_2024-09-24_至今_不复权.parquet"
DAILY_DIR = PROJECT_ROOT / "a_share_daily_by_date"
REASONS_DIR = PROJECT_ROOT / "data" / "limit_reasons"
CALENDAR_CACHE = PROJECT_ROOT / "data" / "trade_calendar.json"
BACKUP_MASTER = PROJECT_ROOT / "data" / "backup" / "master_pre_update.parquet"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
DASH_JSON = DASHBOARD_DIR / "tracking_dashboard.json"
DASH_HTML = DASHBOARD_DIR / "tracking_dashboard_standalone.html"
CUTOFF_HOUR = 16
MIN_ROWS_PER_DAY = 1000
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
    s = pd.read_parquet(MASTER_PATH, columns=["date"])["date"]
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


def ensure_baostock() -> bool:
    global _BS_READY
    if _BS_READY:
        return True
    try:
        import baostock as bs
        lg = bs.login()
        if getattr(lg, "error_code", "") == "0":
            _BS_READY = True
            return True
    except Exception:
        pass
    return False


def logout_baostock() -> None:
    global _BS_READY
    if not _BS_READY:
        return
    try:
        import baostock as bs
        bs.logout()
    except Exception:
        pass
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
    if not ensure_baostock():
        return None
    try:
        df = dd.fetch_one_date(trade_date, max_retries=1)
    except Exception:
        return None
    if df is None or df.empty:
        return None
    return _normalize_day_df(df)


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
        "volume": float(r["volume"]) * 100.0,  # 腾讯单位手 -> 股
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
                if done % progress_step == 0 or done == total:
                    frac = 0.12 + 0.84 * done / total
                    emit(frac, f"东财/腾讯补缺 {done}/{total}，成功 {len(rows)}")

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

    # 仍缺且前一日有收盘价的标的补为停牌行，保持交易日连续
    still_missing = sorted(c for c in expected_codes if c not in set(out["code"]))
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
    master = merge_daily.normalize(pd.read_parquet(MASTER_PATH))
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

    merged = pd.concat([master] + new_frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["date", "code"], keep="last")
    merged = merge_daily.compute_derived(merged)
    merged = merged[[c for c in master_cols]]
    BACKUP_MASTER.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MASTER_PATH, BACKUP_MASTER)
    merged.to_parquet(MASTER_PATH, engine="pyarrow", compression="snappy", index=False)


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
    master = pd.read_parquet(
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
        em = flr.fetch_em(d, 3)
        payload = flr.merge_day(d, ths, em)
        (REASONS_DIR / f"{d}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        written.append(d)
        reporter(pct0 + (pct1 - pct0) * i / len(todo),
                 "涨停原因", f"{d} 完成：同花顺 {payload['ths_count']}、东财 {payload['em_count']}")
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

def check_and_update(now: datetime | None = None, force_rebuild: bool = False,
                     reporter=None, workers: int = 8,
                     do_reasons: bool = True, do_rebuild: bool = True) -> dict:
    reporter = reporter or (lambda *a, **k: None)
    now = now or datetime.now()
    result = {
        "ok": True, "cutoff_date": None, "master_max_before": None,
        "master_max_after": None, "downloaded": [], "reasons": [],
    }
    try:
        reporter(1, "检查日期", "读取交易日历与本地数据日期")
        sched = get_schedule(now, use_network=True)
        missing = sched["missing_dates"]
        result["cutoff_date"] = sched["cutoff_date"]
        result["master_max_before"] = sched["master_max"]
        reporter(3, "检查日期",
                 f"今天 {sched['today']}，可见截止交易日 {sched['cutoff_date'] or '-'}，"
                 f"本地最新 {sched['master_max'] or '-'}，待补 {len(missing)} 个交易日")

        if not missing and not force_rebuild:
            if not DASH_JSON.exists() or not DASH_HTML.exists():
                force_rebuild = True
                reporter(5, "检查日期", "看板文件缺失，触发重建")
            else:
                result["master_max_after"] = sched["master_max"]
                reporter(100, "完成", "数据已是最新，无需更新")
                return result

        rows_by_date: dict[str, pd.DataFrame] = {}
        if missing:
            master = pd.read_parquet(MASTER_PATH)
            master["date"] = pd.to_datetime(master["date"])
            last_date = master["date"].max()
            last_rows = master[master["date"] == last_date].copy()
            expected_codes = set(last_rows["code"].astype(str))
            prev_close = dict(zip(last_rows["code"].astype(str),
                                  last_rows["close"].astype(float)))
            prev_isst = dict(zip(last_rows["code"].astype(str),
                                 last_rows["isST"].astype(str)))
            total = len(missing)
            for idx, d in enumerate(missing):
                p0 = 8 + 46 * idx / total
                p1 = 8 + 46 * (idx + 1) / total
                reporter(p0, "下载日线",
                         f"{d}（{idx + 1}/{total}）开始下载")
                df = fetch_market_day(
                    d, expected_codes, prev_close, prev_isst,
                    workers=workers,
                    report=lambda frac, msg, p0=p0, p1=p1, d=d,
                           idx=idx, total=total: reporter(
                        p0 + (p1 - p0) * frac, "下载日线",
                        f"{d}（{idx + 1}/{total}）{msg}"))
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
            check_dates = set(missing)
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
                        "生成看板", "生成龙图腾看板（HTML/JSON/单文件）")

        result["master_max_after"] = master_max_date()
        reporter(100, "完成",
                 f"更新完成，新增 {len(missing)} 个交易日" if missing else "看板已重建")
        return result
    finally:
        logout_baostock()


def _cli_reporter():
    state = {"last_pct": -100.0, "last_stage": None}

    def cb(percent, stage="", message="", current=None, total=None):
        pct = float(percent)
        if stage != state["last_stage"] or pct >= state["last_pct"] + 1 or pct >= 100:
            state["last_stage"] = stage
            state["last_pct"] = pct
            print(f"[进度 {pct:5.1f}%] {stage} · {message}", flush=True)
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


def main() -> None:
    p = argparse.ArgumentParser(description="增量更新日线、涨停原因、跟踪池与看板")
    p.add_argument("--now", type=str, default=None,
                   help="覆盖当前时间（测试用，如 '2026-12-28 16:05'）")
    p.add_argument("--force-rebuild", action="store_true",
                   help="无新交易日时也重算跟踪池与看板")
    p.add_argument("--check", action="store_true",
                   help="只检查并打印交易日历/截止日期/待补日期，不更新")
    p.add_argument("--workers", type=int, default=8, help="东财/腾讯补缺并发数")
    args = p.parse_args()
    now = parse_now(args.now)

    if args.check:
        sched = get_schedule(now, use_network=True)
        logout_baostock()
        print(json.dumps(sched, ensure_ascii=False, indent=2))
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
