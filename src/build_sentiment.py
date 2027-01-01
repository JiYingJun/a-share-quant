#!/usr/bin/env python3
"""生成看板「每日短线情绪」面板数据（2024-09-24 起全量回补）。

数据源：
  - 通达信官方板块指数日线（data/tdx_vipdoc/vipdoc/sh/lday/*.day，32B <IIIIIfII>，
    价格与家数均按 ÷100 还原）：000001 上证指数、880001 总市值(成交额)、
    880003 平均股价、880005 涨跌家数、880006 涨跌停家数、880008 全A等权、
    880785 最近多板、880812 昨日连板、880863 昨日涨停、880865 近期新高、
    880874 昨曾涨停、880963 昨日断板；
  - 东财两融历史汇总 RPTA_RZRQ_LSHJ（通达信官方日线包不含两融余额与流通市值绝对值），
    带本地缓存 data/sentiment/margin_lshj.json；T+1 公布，当日未公布时留空；
  - 本地全市场日线 data/master/*.parquet 与 data/daily_by_date/*.parquet，
    统一按涨跌停价重算触板/连板标记，用于最高连板、大幅回撤数与个股明细。
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TDX_LDAY = PROJECT_ROOT / "data" / "tdx_vipdoc" / "vipdoc" / "sh" / "lday"
MARGIN_CACHE = PROJECT_ROOT / "data" / "sentiment" / "margin_lshj.json"
MASTER_DIR = PROJECT_ROOT / "data" / "master"
DAILY_BY_DATE = PROJECT_ROOT / "data" / "daily_by_date"
REASONS_DIR = PROJECT_ROOT / "data" / "limit_reasons"
SENTIMENT_OUT = PROJECT_ROOT / "dashboard" / "data" / "daily_sentiment.js"

DAY_STRUCT = struct.Struct("<IIIIIfII")
ST_CHANGE_DATE = pd.Timestamp("2026-07-06")

# 通达信官方指数 -> 面板字段；(代码, 字段, 中文名)
TDX_INDICES = {
    "sh_index": ("000001", "c", "上证指数"),
    "avg_price": ("880003", "c", "平均股价"),
    "all_a": ("880008", "c", "全A等权"),
    "prev_zt": ("880863", "c", "昨日涨停"),
    "prev_lb": ("880812", "c", "昨日连板"),
    "multi_board": ("880785", "c", "最近多板"),
    "prev_zb": ("880874", "c", "昨曾涨停"),
    "prev_db": ("880963", "c", "昨日断板"),
    "new_high": ("880865", "c", "近期新高"),
    "up_count": ("880005", "c", "上涨家数"),
    "down_count": ("880005", "o", "下跌家数"),
    "zt_count": ("880006", "c", "涨停家数"),
    "dt_count": ("880006", "o", "跌停家数"),
    "amount": ("880001", "amt", "全A成交额"),
}

# 情绪面板指标 -> 通达信官方指数代码（用于点击指标弹出指数 K 线）
SENT_INDEX_CODES = {
    "000001": "上证指数", "880003": "平均股价", "880008": "全A等权",
    "880863": "昨日涨停", "880812": "昨日连板", "880785": "最近多板",
    "880874": "昨曾涨停", "880963": "昨日断板", "880865": "近期新高",
    "880005": "涨跌家数", "880006": "涨跌停家数", "880001": "全A成交额/总市值",
}

EM_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
EM_PARAMS = {
    "reportName": "RPTA_RZRQ_LSHJ",
    "columns": "DIM_DATE,RZYE,RQYE,RZRQYE,LTSZ,RZYEZB",
    "sortColumns": "dim_date",
    "sortTypes": -1,
    "pageSize": 100,
    "pageNumber": 1,
    "source": "WEB",
    "client": "WEB",
    "filter": "(DIM_DATE>='2024-09-01')",
}


def parse_tdx_day(path: Path) -> dict[str, dict]:
    """解析通达信 32B 日线文件，价格/家数 ÷100，成交额 ÷1e8（亿元）。"""
    if not path.exists():
        return {}
    raw = path.read_bytes()
    out: dict[str, dict] = {}
    for i in range(len(raw) // 32):
        d, o, h, l, c, amt, vol, _ = DAY_STRUCT.unpack_from(raw, i * 32)
        ds = f"{d // 10000:04d}-{d // 100 % 100:02d}-{d % 100:02d}"
        out[ds] = {"o": o / 100, "h": h / 100, "l": l / 100, "c": c / 100,
                   "amt": amt / 1e8, "vol": vol}
    return out


def load_tdx_indices() -> dict[str, dict[str, float]]:
    cache: dict[str, dict[str, dict]] = {}
    for key, (code, field, _) in TDX_INDICES.items():
        if code not in cache:
            cache[code] = parse_tdx_day(TDX_LDAY / f"sh{code}.day")
    return {key: {d: bar[field] for d, bar in cache[code].items()}
            for key, (code, field, _) in TDX_INDICES.items()}


def load_margin() -> dict[str, dict]:
    """读取东财两融历史汇总（2024-09 至今，翻页拉取并写入本地缓存兜底）。"""
    cached: dict[str, dict] = {}
    if MARGIN_CACHE.exists():
        try:
            cached = json.loads(MARGIN_CACHE.read_text(encoding="utf-8"))
        except Exception:
            cached = {}
    try:
        fetched, total, page = 0, None, 1
        while page <= 20:
            params = dict(EM_PARAMS, pageNumber=page)
            r = requests.get(EM_URL, params=params, timeout=20,
                             headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            res = r.json().get("result") or {}
            rows = res.get("data") or []
            if total is None and res.get("count") is not None:
                total = int(res["count"])
            if not rows:
                break
            for row in rows:
                d = str(row.get("DIM_DATE") or "")[:10]
                rzrqye, ltsz = row.get("RZRQYE"), row.get("LTSZ")
                if d and rzrqye is not None and ltsz:
                    cached[d] = {
                        "margin": round(float(rzrqye) / 1e8, 2),
                        "float_mv": round(float(ltsz) / 1e8, 2),
                        "margin_ratio": round(float(rzrqye) / float(ltsz) * 100, 3),
                    }
            fetched += len(rows)
            if len(rows) < int(EM_PARAMS["pageSize"]) or (total is not None and fetched >= total):
                break
            page += 1
        MARGIN_CACHE.parent.mkdir(parents=True, exist_ok=True)
        MARGIN_CACHE.write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return cached


def load_daily(months: list[str]) -> pd.DataFrame:
    frames = []
    for m in months:
        p = MASTER_DIR / f"{m}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p, columns=["date", "code", "open", "high", "low",
                                                      "close", "preclose", "pctChg", "isST",
                                                      "tradestatus", "volume", "amount"]))
    for p in sorted(DAILY_BY_DATE.glob("daily_*.parquet")):
        d = p.stem.replace("daily_", "")
        ds = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
        if any(ds.startswith(m) for m in months):
            frames.append(pd.read_parquet(p, columns=["date", "code", "open", "high", "low",
                                                      "close", "preclose", "pctChg", "isST",
                                                      "tradestatus", "volume", "amount"]))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df.drop_duplicates(subset=["date", "code"], keep="last")


def enrich_daily(df: pd.DataFrame) -> pd.DataFrame:
    """统一重算涨跌停价、触板标记与连板数（与 src/build_index.py 口径一致）。"""
    if df.empty:
        return df
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    c = df["code"].astype(str)
    ratio = np.full(len(df), 0.10, dtype=float)
    ratio[c.str.startswith("bj.").to_numpy()] = 0.30
    ratio[c.str.startswith(("sz.30", "sh.688")).to_numpy()] = 0.20
    is_st = df["isST"].astype(str).eq("1").to_numpy()
    if is_st.any():
        d = pd.to_datetime(df["date"]).to_numpy()
        ratio[is_st] = np.where(d[is_st] >= ST_CHANGE_DATE.to_datetime64(), 0.10, 0.05)
    pre = pd.to_numeric(df["preclose"], errors="coerce")
    up = np.floor(pre * (1 + ratio) * 100 + 0.5) / 100
    dn = np.floor(pre * (1 - ratio) * 100 + 0.5) / 100
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    close = pd.to_numeric(df["close"], errors="coerce")
    trading = df["tradestatus"].astype(str).eq("1")
    df["ever_limit_up"] = trading & (high >= up - 0.001)
    df["close_limit_up"] = trading & (close >= up - 0.001)
    df["close_limit_down"] = trading & (low <= dn + 0.001)
    # 连板数：连续收盘涨停天数
    zt = df["close_limit_up"].to_numpy()
    streak = np.zeros(len(df), dtype=np.int32)
    for i in range(len(df)):
        if zt[i]:
            streak[i] = streak[i - 1] + 1 if (i > 0 and df["code"].iat[i] == df["code"].iat[i - 1]) else 1
    df["连板数"] = streak
    return df


def load_names(payload: dict) -> dict[str, str]:
    names = {s["code"]: s.get("name") or s["code"] for s in payload.get("stocks") or []}
    for p in sorted(REASONS_DIR.glob("*.json")):
        try:
            items = json.loads(p.read_text(encoding="utf-8")).get("items") or {}
            for code, obj in items.items():
                if code not in names and isinstance(obj, dict) and obj.get("name"):
                    names[code] = obj["name"]
        except Exception:
            pass
    return names


def _brief(rows: list[tuple[str, object]], names: dict[str, str], limit: int = 120) -> list[list]:
    out = []
    for code, pct in rows[:limit]:
        v = None if pct is None or pd.isna(pct) else round(float(pct), 2)
        out.append([code, names.get(code) or code, v])
    return out


def build_sentiment(payload: dict, start_date: str = "2026-12-01",
                    end_date: str | None = None, spark_len: int = 20,
                    return_raw: bool = False):
    dates = [d for d in payload["meta"]["dates"] if d >= start_date]
    if end_date:
        dates = [d for d in dates if d <= end_date]
    if not dates:
        empty = {"dates": [], "items": {}, "meta": {"source": "通达信官方板块指数日线"}}
        return (empty, pd.DataFrame(), []) if return_raw else empty

    idx = load_tdx_indices()
    margin = load_margin()
    first_dt = pd.Timestamp(dates[0])
    last_dt = pd.Timestamp(dates[-1])
    start_m = (first_dt - pd.DateOffset(months=5)).strftime("%Y-%m")
    months = list(pd.period_range(start_m, last_dt.strftime("%Y-%m"), freq="M").astype(str))
    daily = enrich_daily(load_daily(months))
    names = load_names(payload)
    day_frames = {d: g for d, g in daily.groupby("date", sort=True)}
    all_dates = list(day_frames)

    # 预计算每只股票近 100 个交易日最高收盘（用于百日新高明细）
    high100: dict[str, dict[str, float]] = {}
    for code, g in daily.groupby("code", sort=False):
        roll = g["close"].shift(1).rolling(100, min_periods=100).max()
        high100[code] = dict(zip(g["date"], roll))

    # 预计算每只股票近 20 个交易日收盘涨停次数（用于最近多板明细）
    zt20: dict[str, dict[str, int]] = {}
    for code, g in daily.groupby("code", sort=False):
        roll = g["close_limit_up"].astype(int).rolling(20, min_periods=1).sum()
        zt20[code] = dict(zip(g["date"], roll))

    # 在池正/负反馈（按 payload 的 cycles）
    pool_by_day: dict[str, dict[str, list[str]]] = {}
    for s in payload.get("stocks") or []:
        for c in s.get("cycles") or []:
            if not c.get("entry_date") or not c.get("exit_date"):
                continue
            fb = c.get("feedback") or "neg"
            for d in all_dates:
                if c["entry_date"] <= d <= c["exit_date"]:
                    pool_by_day.setdefault(d, {"pos": [], "neg": []})[fb].append(s["code"])

    # 一次性计算每日派生统计与明细
    derived: dict[str, dict] = {}
    date_pos = {d: i for i, d in enumerate(all_dates)}
    for k, d in enumerate(all_dates):
        df = day_frames[d]
        close = df["close"]
        pct = df["pctChg"]
        dd = (df["high"] - close) / df["high"].replace(0, float("nan")) * 100
        big_dd = df["tradestatus"].astype(str).eq("1") & (dd >= 7)
        zt = df["close_limit_up"]
        dt = df["close_limit_down"]
        zb = df["ever_limit_up"] & ~zt
        nh = [(c, p) for c, cl, p in zip(df["code"], close, pct)
              if (h := high100.get(c, {}).get(d)) is not None and pd.notna(cl) and float(cl) >= h]
        mb = [(c, p) for c, p in zip(df["code"], pct)
              if zt20.get(c, {}).get(d, 0) >= 3]
        mb.sort(key=lambda t: (-zt20[t[0]][d], -float(t[1]) if pd.notna(t[1]) else 0))
        derived[d] = {
            "max_board": int(df["连板数"].max()) if len(df) else 0,
            "big_dd_count": int(big_dd.sum()),
            "zt": list(zip(df.loc[zt, "code"], pct[zt])),
            "dt": list(zip(df.loc[dt, "code"], pct[dt])),
            "zb": list(zip(df.loc[zb, "code"], pct[zb])),
            "big_dd": list(zip(df.loc[big_dd, "code"], pct[big_dd])),
            "new_high": nh,
            "multi_board": mb,
            "prev_zt": [], "prev_lb": [], "prev_zb": [], "prev_db": [],
        }
        if k >= 1:
            prev = all_dates[k - 1]
            pz = set(day_frames[prev].loc[day_frames[prev]["close_limit_up"], "code"])
            plb = set(day_frames[prev].loc[day_frames[prev]["连板数"] >= 2, "code"])
            pzb = set(day_frames[prev].loc[day_frames[prev]["ever_limit_up"] &
                                           ~day_frames[prev]["close_limit_up"], "code"])
            derived[d]["prev_zt"] = [(c, p) for c, p in zip(df["code"], pct) if c in pz]
            derived[d]["prev_lb"] = [(c, p) for c, p in zip(df["code"], pct) if c in plb]
            derived[d]["prev_zb"] = [(c, p) for c, p in zip(df["code"], pct) if c in pzb]
            zt_today = set(df.loc[zt, "code"])
            derived[d]["prev_db"] = [(c, p) for c, p in zip(df["code"], pct)
                                     if c in plb and c not in zt_today]

    # 两融 T+1 公布：只用当日记录，未公布日期留空
    def margin_at(d: str) -> dict:
        return margin.get(d) or {}

    items: dict[str, dict] = {}
    full_index_dates = sorted(idx["sh_index"])
    idx_pos = {d: i for i, d in enumerate(full_index_dates)}
    for d in dates:
        i = idx_pos.get(d)
        if i is None:
            continue
        hist = full_index_dates[max(0, i - spark_len + 1): i + 1]

        def pct_change(key: str) -> float | None:
            cur_v, prev_v = idx[key].get(d), idx[key].get(hist[-2]) if len(hist) >= 2 else None
            if cur_v is None or not prev_v:
                return None
            return round((cur_v - prev_v) / prev_v * 100, 2)

        amt = idx["amount"].get(d)
        prev_amt = idx["amount"].get(hist[-2]) if len(hist) >= 2 else None
        amt_chg = round((amt - prev_amt) / prev_amt * 100, 2) if (amt and prev_amt) else None
        dv = derived.get(d, {})
        mg = margin_at(d)
        pool = pool_by_day.get(d, {"pos": [], "neg": []})
        items[d] = {
            "values": {
                "amount": round(amt, 2) if amt is not None else None,
                "amount_chg": amt_chg,
                "sh_index": idx["sh_index"].get(d),
                "sh_index_pct": pct_change("sh_index"),
                "avg_price": idx["avg_price"].get(d),
                "avg_price_pct": pct_change("avg_price"),
                "all_a": idx["all_a"].get(d),
                "all_a_pct": pct_change("all_a"),
                "prev_zt": idx["prev_zt"].get(d),
                "prev_zt_pct": pct_change("prev_zt"),
                "prev_lb": idx["prev_lb"].get(d),
                "prev_lb_pct": pct_change("prev_lb"),
                "multi_board": idx["multi_board"].get(d),
                "multi_board_pct": pct_change("multi_board"),
                "prev_zb": idx["prev_zb"].get(d),
                "prev_zb_pct": pct_change("prev_zb"),
                "prev_db": idx["prev_db"].get(d),
                "prev_db_pct": pct_change("prev_db"),
                "new_high": idx["new_high"].get(d),
                "new_high_pct": pct_change("new_high"),
                "up_count": idx["up_count"].get(d),
                "down_count": idx["down_count"].get(d),
                "zt_count": idx["zt_count"].get(d),
                "dt_count": idx["dt_count"].get(d),
                "max_board": dv.get("max_board"),
                "big_dd_count": dv.get("big_dd_count"),
                "pool_pos": len(pool["pos"]),
                "pool_neg": len(pool["neg"]),
                "margin_balance": mg.get("margin"),
                "float_mv": mg.get("float_mv"),
                "margin_ratio": mg.get("margin_ratio"),
            },
            "details_total": {k: len(v) for k, v in {
                "zt": dv.get("zt", []), "dt": dv.get("dt", []), "zb": dv.get("zb", []),
                "big_dd": dv.get("big_dd", []), "new_high": dv.get("new_high", []),
                "multi_board": dv.get("multi_board", []),
                "prev_zt": dv.get("prev_zt", []), "prev_lb": dv.get("prev_lb", []),
                "prev_zb": dv.get("prev_zb", []), "prev_db": dv.get("prev_db", []),
                "pool_pos": pool["pos"], "pool_neg": pool["neg"],
            }.items()},
            "details": {
                "zt": _brief(dv.get("zt", []), names),
                "dt": _brief(dv.get("dt", []), names),
                "zb": _brief(dv.get("zb", []), names),
                "big_dd": _brief(dv.get("big_dd", []), names),
                "new_high": _brief(dv.get("new_high", []), names),
                "multi_board": _brief(dv.get("multi_board", []), names),
                "prev_zt": _brief(dv.get("prev_zt", []), names),
                "prev_lb": _brief(dv.get("prev_lb", []), names),
                "prev_zb": _brief(dv.get("prev_zb", []), names),
                "prev_db": _brief(dv.get("prev_db", []), names),
                "pool_pos": _brief([(c, None) for c in pool["pos"]], names),
                "pool_neg": _brief([(c, None) for c in pool["neg"]], names),
            },
        }
    result = {
        "dates": [d for d in dates if d in items],
        "items": items,
        "meta": {
            "source": "通达信官方板块指数日线；两融余额与流通市值为东财汇总(T+1)，当日未更新时留空；明细为本地全市场日线",
            "start": start_date,
            "spark_len": spark_len,
        },
    }
    return (result, daily, full_index_dates) if return_raw else result


def write_sentiment_js(data: dict, out: Path = SENTIMENT_OUT) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    out.write_text("window.__DASH_SENTIMENT__=" + text + ";\n", encoding="utf-8")
    return out


def _num(v: object, digits: int = 2) -> float | None:
    if v is None or pd.isna(v):
        return None
    return round(float(v), digits)


def build_mini_klines(daily: pd.DataFrame, idx_dates: list[str], target_dates: list[str],
                      codes: set[str], names: dict[str, str], window: int = 60,
                      detail_dates: dict[str, set[str]] | None = None) -> dict:
    """为情绪面板明细涉及的全部个股生成小窗日线（供小窗 K 线使用）。

    每根 K 线为 [开, 高, 低, 收, 成交量, 涨跌幅, MA5, MA10, MA20]，
    与 axis 日期数组按下标对齐，停牌/缺失日以 None 占位。
    传入 detail_dates 时仅保留各股明细日期前后 window 根日线，其余以 None 占位。
    """
    if daily.empty or not target_dates or not idx_dates or not codes:
        return {"dates": [], "names": {}, "bars": {}, "window": window}
    pos_d = {d: i for i, d in enumerate(idx_dates)}
    i0 = pos_d.get(target_dates[0], 0)
    i1 = pos_d.get(target_dates[-1], len(idx_dates) - 1)
    axis = idx_dates[i0: i1 + 1]
    axis_pos = {d: i for i, d in enumerate(axis)}
    sub = daily[daily["code"].isin(codes) & daily["date"].isin(axis_pos)].copy()
    if sub.empty:
        return {"dates": axis, "names": {c: names.get(c, c) for c in sorted(codes)},
                "bars": {}, "window": window}
    sub = sub.sort_values(["code", "date"]).reset_index(drop=True)
    sub["_seg"] = (pd.to_datetime(sub["date"]).diff().gt(pd.Timedelta(days=15))
                   .groupby(sub["code"]).cumsum())
    for n in (5, 10, 20):
        sub[f"ma{n}"] = sub.groupby(["code", "_seg"])["close"].transform(
            lambda s, n=n: s.rolling(n, min_periods=n).mean())
    bars: dict[str, list] = {}
    for code, g in sub.groupby("code", sort=False):
        arr: list = [None] * len(axis)
        for r in g.itertuples(index=False):
            vol = None if pd.isna(r.volume) else int(round(float(r.volume)))
            arr[axis_pos[r.date]] = [
                _num(r.open), _num(r.high), _num(r.low), _num(r.close), vol,
                _num(r.pctChg), _num(r.ma5), _num(r.ma10), _num(r.ma20),
            ]
        bars[code] = arr
    if detail_dates:
        n = len(axis)
        for code, arr in bars.items():
            keep = bytearray(n)
            for d in detail_dates.get(code, ()):
                di = axis_pos.get(d)
                if di is None:
                    continue
                s = max(0, min(di - window // 2, max(0, n - window)))
                e = min(n, s + window)
                s = max(0, e - window)
                keep[s:e] = b"\x01" * (e - s)
            for i in range(n):
                if not keep[i]:
                    arr[i] = None
    return {
        "dates": axis,
        "names": {c: names.get(c, c) for c in sorted(codes)},
        "bars": bars,
        "window": window,
    }


def build_index_klines(target_dates: list[str], idx_dates: list[str] | None = None,
                       window: int = 60) -> dict:
    """生成情绪面板 12 个通达信官方指数的日线 K 线（开高低收、成交量）。"""
    axis_src = idx_dates or sorted(parse_tdx_day(TDX_LDAY / "sh000001.day"))
    positions = {d: i for i, d in enumerate(axis_src)}
    if target_dates and axis_src:
        i0 = positions.get(target_dates[0], 0)
        i1 = positions.get(target_dates[-1], len(axis_src) - 1)
        axis = axis_src[max(0, i0 - window // 2): i1 + 1]
    else:
        axis = axis_src[-window:]
    axis_pos = {d: i for i, d in enumerate(axis)}
    bars: dict[str, list] = {}
    for code, name in SENT_INDEX_CODES.items():
        raw = parse_tdx_day(TDX_LDAY / f"sh{code}.day")
        arr: list = [None] * len(axis)
        for d, b in raw.items():
            j = axis_pos.get(d)
            if j is None:
                continue
            o, h, l, c = _num(b["o"]), _num(b["h"]), _num(b["l"]), _num(b["c"])
            if None in (o, h, l, c):
                continue
            vol = None if b["vol"] is None else int(b["vol"])
            arr[j] = [o, h, l, c, vol]
        bars[code] = arr
    return {"dates": axis, "names": dict(SENT_INDEX_CODES), "bars": bars, "window": window}


def write_index_kline_js(data: dict, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    out.write_text("window.__DASH_INDEX_KLINES__.push(" + text + ");\n", encoding="utf-8")
    return out


def write_kline_chunks(data: dict, out_dir: Path,
                       target_chars: int = 1_600_000) -> list[str]:
    """把明细股小窗 K 线按股票分块写成 data/kline_*.js（按需加载），并写 manifest。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("kline_*.js"):
        old.unlink()
    bars = data.get("bars") or {}
    dates_json = json.dumps(data.get("dates") or [], ensure_ascii=False, separators=(",", ":"))
    win_json = str(data.get("window", 60))
    chunks: list[str] = []
    manifest: dict[str, str] = {}
    cur: list[str] = []
    cur_names: list[str] = []
    cur_codes: list[str] = []
    cur_len = 0
    idx = 0

    def flush() -> None:
        nonlocal idx, cur, cur_names, cur_codes, cur_len
        if not cur and chunks:
            return
        idx += 1
        name = f"kline_{idx:03d}.js"
        part = ('{"dates":' + dates_json + ',"window":' + win_json +
                ',"names":{' + ",".join(cur_names) +
                '},"bars":{' + ",".join(cur) + '}}')
        (out_dir / name).write_text(
            "window.__DASH_KLINES__.push(" + part + ");\n", encoding="utf-8")
        rel = "data/" + name
        chunks.append(rel)
        for code in cur_codes:
            manifest[code] = rel
        cur, cur_names, cur_codes, cur_len = [], [], [], 0

    names = data.get("names") or {}
    for code, arr in bars.items():
        b = json.dumps(arr, ensure_ascii=False, separators=(",", ":"))
        n = json.dumps(code, ensure_ascii=False) + ":" + json.dumps(
            names.get(code, code), ensure_ascii=False)
        cur.append(json.dumps(code, ensure_ascii=False) + ":" + b)
        cur_names.append(n)
        cur_codes.append(code)
        cur_len += len(b) + len(n) + 2
        if cur_len >= target_chars:
            flush()
    flush()
    (out_dir / "kline_manifest.js").write_text(
        "window.__KLINE_MANIFEST__=" +
        json.dumps(manifest, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8")
    return chunks
