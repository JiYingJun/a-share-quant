#!/usr/bin/env python3
"""生成"本周"K 线形态与七色配色表格快照。

默认取数据集中最近一个自然周（周一至周五）的交易日，对每只股票逐日计算：
  - 形态描述（kline_desc.describe）
  - 标色代号与底色/字色（kline_color.color_of + style_full_table）
输出：
  <output-dir>/weekly_snapshot_YYYYMMDD_YYYYMMDD.csv   数据快照（含描述与配色代号）
  <output-dir>/weekly_snapshot_YYYYMMDD_YYYYMMDD.html  带七色底色的表格快照
"""
from __future__ import annotations

import argparse
import html
from pathlib import Path

import pandas as pd

try:
    from .build_index import PROJECT_ROOT, load_daily, locate_input
    from .build_cycles import add_flag_columns
    from .kline_desc import describe
    from .kline_color import color_of, HEX, FG, BOLD
except ImportError:
    from build_index import PROJECT_ROOT, load_daily, locate_input
    from build_cycles import add_flag_columns
    from kline_desc import describe
    from kline_color import color_of, HEX, FG, BOLD

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "weekly_snapshots"

SNAP_COLUMNS = [
    "date", "code", "name", "open", "high", "low", "close", "preClose", "pctChg",
    "volume", "volume_ratio", "limit_up_price", "limit_down_price", "board_streak",
    "close_limit_up", "ever_limit_up", "close_limit_down", "ever_limit_down",
    "pattern_desc", "color_code", "color_bg", "color_fg",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="生成本周 K 线形态与配色表格快照")
    p.add_argument("--input", type=Path, default=None, help="主日线 parquet")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--week-start", type=str, default=None,
                   help="周起始日 YYYY-MM-DD（默认取数据最新日所在周的周一）")
    p.add_argument("--tol", type=float, default=0.01)
    p.add_argument("--st-change-date", type=str, default="2026-07-06")
    p.add_argument("--no-name", action="store_true", help="不联网取股票名称，直接用代码")
    return p.parse_args()


def fetch_names(codes: list[str]) -> dict[str, str]:
    """批量取股票名称（腾讯行情，技能 Layer 1）；失败返回空 dict。"""
    if not codes:
        return {}
    try:
        import requests
        from .fetch_daily_skill import to_tencent_code
    except ImportError:
        from fetch_daily_skill import to_tencent_code
    names: dict[str, str] = {}
    # 单次查询代码过多会被行情接口拒绝，按 60 只分批
    import time
    for i in range(0, len(codes), 40):
        chunk = codes[i:i + 40]
        q = ",".join(to_tencent_code(c) for c in chunk)
        for attempt in range(2):
            try:
                resp = requests.get(f"https://qt.gtimg.cn/q={q}",
                                    headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
                for line in resp.content.decode("gbk", errors="ignore").strip().split(";"):
                    if '"' not in line:
                        continue
                    v = line.split('"')[1].split("~")
                    if len(v) < 3:
                        continue
                    raw = v[1].replace(" ", "").replace("XD", "").replace("XR", "").replace("DR", "")
                    std = None
                    digits = "".join(ch for ch in v[2] if ch.isdigit())
                    if len(digits) == 6:
                        std = ("sh." if digits.startswith(("6", "9")) else "sz.") + digits
                    if std:
                        names[std] = raw
                break
            except Exception:
                time.sleep(0.3 * (attempt + 1))
        time.sleep(0.08)
    return names


def build_snapshot(args: argparse.Namespace) -> pd.DataFrame:
    df = load_daily(locate_input(args.input))
    df = df[df["code"].str.startswith(("sh.6", "sz.0", "sz.3"))].copy()
    df = add_flag_columns(df, args.tol, pd.Timestamp(args.st_change_date))
    df = df.sort_values(["code", "date"]).reset_index(drop=True)

    df["volume_ratio"] = df.groupby("code")["volume"].transform(
        lambda s: s / s.shift(1).rolling(5, min_periods=1).mean()
    )
    ratio = df["limit_ratio"]
    df["limit_up_price"] = (df["preClose"] * (1 + ratio)).round(2)
    df["limit_down_price"] = (df["preClose"] * (1 - ratio)).round(2)
    df["board_streak"] = df.groupby("code")["close_limit_up"].transform(
        lambda s: s.groupby((~s).cumsum()).cumsum()
    )

    latest = df["date"].max()
    if args.week_start:
        monday = pd.Timestamp(args.week_start)
    else:
        monday = latest - pd.Timedelta(days=latest.weekday())
    friday = monday + pd.Timedelta(days=4)
    week = df[(df["date"] >= monday) & (df["date"] <= friday)].copy()
    if week.empty:
        raise RuntimeError(f"{monday.date()} 至 {friday.date()} 无数据")

    codes = sorted(week["code"].unique())
    names = {} if args.no_name else fetch_names(codes)

    rows = []
    for _, r in week.iterrows():
        board = "首板" if (r["board_streak"] or 0) <= 1 else f"{int(r['board_streak'])}板"
        desc = describe(
            open=r["open"], close=r["close"], high=r["high"], low=r["low"],
            prev_close=r["preClose"], limit_up=r["limit_up_price"],
            limit_down=r["limit_down_price"], volume_ratio=r["volume_ratio"],
            streak=int(r["board_streak"] or 1), board=board,
            tradestatus=r["tradestatus"],
        ).text
        cc = color_of(
            open=r["open"], high=r["high"], low=r["low"], close=r["close"],
            prev_close=r["preClose"], limit_up=r["limit_up_price"],
            limit_down=r["limit_down_price"], tradestatus=r["tradestatus"],
        )
        rows.append({
            "date": r["date"].strftime("%Y-%m-%d"),
            "code": r["code"],
            "name": names.get(r["code"], r["code"]),
            "open": r["open"], "high": r["high"], "low": r["low"], "close": r["close"],
            "preClose": r["preClose"], "pctChg": round(r["pctChg"], 3),
            "volume": r["volume"], "volume_ratio": round(r["volume_ratio"], 3),
            "limit_up_price": r["limit_up_price"], "limit_down_price": r["limit_down_price"],
            "board_streak": int(r["board_streak"] or 0),
            "close_limit_up": bool(r["close_limit_up"]), "ever_limit_up": bool(r["ever_limit_up"]),
            "close_limit_down": bool(r["close_limit_down"]), "ever_limit_down": bool(r["ever_limit_down"]),
            "pattern_desc": desc, "color_code": cc.code,
            "color_bg": cc.bg, "color_fg": cc.fg,
        })
    out = pd.DataFrame(rows, columns=SNAP_COLUMNS)
    out.attrs["week_start"] = monday.strftime("%Y%m%d")
    out.attrs["week_end"] = friday.strftime("%Y%m%d")
    return out


def to_html(snap: pd.DataFrame) -> str:
    """横轴=日期，纵轴=每股票两行（第1行形态描述，第2行涨跌幅），首列股票名称冻结。"""
    ws, we = snap.attrs["week_start"], snap.attrs["week_end"]
    dates = sorted(snap["date"].unique())
    codes = list(dict.fromkeys(snap["code"]))
    # 索引：(code, date) -> 行
    lookup = {(r["code"], r["date"]): r for _, r in snap.iterrows()}

    style = (
        "body{font-family:sans-serif;margin:20px;background:#fafafa;}"
        "table{border-collapse:separate;border-spacing:0;font-size:13px;}"
        "th,td{border:1px solid #ccc;padding:5px 8px;text-align:center;}"
        "thead th{background:#333;color:#fff;}"
        "th.name,td.name{position:sticky;left:0;z-index:2;background:#f0f0f0;font-weight:700;"
        "min-width:96px;}"
        "thead th.name{z-index:3;background:#333;color:#fff;}"
        "td.desc{text-align:left;white-space:pre-line;min-width:140px;}"
        "td.pct{font-variant-numeric:tabular-nums;}"
        "td.blank{background:#FFFFFF;}"
        "h2{color:#333;}"
    )
    parts = [
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>",
        f"<title>本周K线形态快照 {ws}-{we}</title>",
        f"<style>{style}</style></head><body>",
        f"<h2>本周K线形态与七色配色快照（{ws}-{we}）</h2>",
        "<table><thead><tr><th class='name'>股票名称</th>",
    ]
    for d in dates:
        parts.append(f"<th colspan='1'>{html.escape(d)}</th>")
    parts.append("</tr></thead><tbody>")

    for code in codes:
        row0 = lookup.get((code, dates[0])) if dates else None
        name = row0["name"] if row0 is not None else code
        # 第1行：形态描述；第2行：涨跌幅。name 单元格 rowspan=2 冻结
        parts.append(f"<tr><td class='name' rowspan='2'>{html.escape(str(name))}<br>"
                     f"<span style='font-weight:400;color:#888;font-size:11px'>{html.escape(code)}</span></td>")
        for d in dates:
            r = lookup.get((code, d))
            if r is None:
                parts.append("<td class='blank'></td>")
                continue
            bg, fg = r["color_bg"], r["color_fg"]
            bold = "font-weight:700;" if r["color_code"] in BOLD else ""
            desc = "" if pd.isna(r["pattern_desc"]) else str(r["pattern_desc"])
            parts.append(f'<td class="desc" style="background-color:{bg};color:{fg};{bold}">'
                         f'{html.escape(desc)}</td>')
        parts.append("</tr>")
        parts.append("<tr>")
        for d in dates:
            r = lookup.get((code, d))
            if r is None:
                parts.append("<td class='blank'></td>")
                continue
            bg, fg = r["color_bg"], r["color_fg"]
            pct = "" if pd.isna(r["pctChg"]) else f"{float(r['pctChg']):+.2f}%"
            parts.append(f'<td class="pct" style="background-color:{bg};color:{fg}">'
                         f'{html.escape(pct)}</td>')
        parts.append("</tr>")
    parts.append("</tbody></table></body></html>")
    return "\n".join(parts)


def main() -> None:
    args = parse_args()
    snap = build_snapshot(args)
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"weekly_snapshot_{snap.attrs['week_start']}_{snap.attrs['week_end']}"
    csv_path = out_dir / f"{stem}.csv"
    html_path = out_dir / f"{stem}.html"
    snap.to_csv(csv_path, index=False, encoding="utf-8-sig")
    html_path.write_text(to_html(snap), encoding="utf-8")
    print(f"本周交易日：{snap['date'].nunique()}，记录：{len(snap)}")
    print(snap[["date", "name", "close", "pctChg", "pattern_desc", "color_code"]].to_string(index=False))
    print(f"\nCSV：{csv_path}")
    print(f"HTML：{html_path}")


if __name__ == "__main__":
    main()
