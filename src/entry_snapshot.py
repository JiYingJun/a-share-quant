#!/usr/bin/env python3
"""最近两日"进入跟踪池"候选快照。

对最近 N 个交易日（默认 2 日），逐日逐股判定是否满足跟踪池入池条件
（两连板 或 5 交易日内收盘涨停>=2 次，取连续段首次触发），生成表格快照：
  - 横轴=日期，纵轴=每股票两行（第1行形态描述+入池标记，第2行涨跌幅），首列股票名称冻结；
  - 满足入池的格子加「★入池」标记并加粗边框，未入池显示形态描述；
  - 无数据格显式白底。
输出 CSV + HTML。
"""
from __future__ import annotations

import argparse
import html
from pathlib import Path

import pandas as pd

try:
    from .build_index import PROJECT_ROOT, load_daily, locate_input
    from .build_cycles import add_flag_columns
    from .track_pool import compute_entry_mask
    from .weekly_snapshot import fetch_names
    from .kline_desc import describe
    from .kline_color import color_of, BOLD
except ImportError:
    from build_index import PROJECT_ROOT, load_daily, locate_input
    from build_cycles import add_flag_columns
    from track_pool import compute_entry_mask
    from weekly_snapshot import fetch_names
    from kline_desc import describe
    from kline_color import color_of, BOLD

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "weekly_snapshots"

COLS = [
    "date", "code", "name", "close", "pctChg",
    "pattern_desc", "color_code", "color_bg", "color_fg",
    "is_entry", "entry_reason", "close_limit_up", "roll_lu_5",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="最近两日入池候选快照")
    p.add_argument("--input", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--days", type=int, default=2, help="最近 N 个交易日（默认 2）")
    p.add_argument("--tol", type=float, default=0.01)
    p.add_argument("--st-change-date", type=str, default="2026-07-06")
    p.add_argument("--no-name", action="store_true")
    return p.parse_args()


def build(args: argparse.Namespace) -> pd.DataFrame:
    df = load_daily(locate_input(args.input))
    df = df[df["code"].str.startswith(("sh.6", "sz.0", "sz.3"))].copy()
    df = add_flag_columns(df, args.tol, pd.Timestamp(args.st_change_date))
    df = df.sort_values(["code", "date"]).reset_index(drop=True)

    # 派生：量比、涨跌停价、连板数
    df["volume_ratio"] = df.groupby("code")["volume"].transform(
        lambda s: s / s.shift(1).rolling(5, min_periods=1).mean())
    ratio = df["limit_ratio"]
    df["limit_up_price"] = (df["preClose"] * (1 + ratio)).round(2)
    df["limit_down_price"] = (df["preClose"] * (1 - ratio)).round(2)
    df["board_streak"] = df.groupby("code")["close_limit_up"].transform(
        lambda s: s.groupby((~s).cumsum()).cumsum())

    dates = sorted(df["date"].unique())[-args.days:]
    codes = sorted(df["code"].unique())
    names = {} if args.no_name else fetch_names(codes)

    rows = []
    for code in codes:
        g = df[df["code"] == code].sort_values("date").reset_index(drop=True)
        entry_mask = compute_entry_mask(g, 5, 2)
        lu = g["close_limit_up"].to_numpy(dtype=bool)
        roll = pd.Series(lu.astype(int)).rolling(5, min_periods=1).sum().to_numpy()
        for i in range(len(g)):
            r = g.iloc[i]
            if r["date"] not in dates:
                continue
            board = "首板" if (r["board_streak"] or 0) <= 1 else f"{int(r['board_streak'])}板"
            desc = describe(
                open=r["open"], close=r["close"], high=r["high"], low=r["low"],
                prev_close=r["preClose"], limit_up=r["limit_up_price"],
                limit_down=r["limit_down_price"], volume_ratio=r["volume_ratio"],
                streak=int(r["board_streak"] or 1), board=board,
                tradestatus=r["tradestatus"]).text
            cc = color_of(
                open=r["open"], high=r["high"], low=r["low"], close=r["close"],
                prev_close=r["preClose"], limit_up=r["limit_up_price"],
                limit_down=r["limit_down_price"], tradestatus=r["tradestatus"])
            is_two = i >= 1 and lu[i] and lu[i - 1]
            is_entry = bool(entry_mask[i])
            reason = ""
            if is_entry:
                reason = "两连板" if is_two else "5日≥2涨停"
            rows.append({
                "date": r["date"].strftime("%Y-%m-%d"),
                "code": code,
                "name": names.get(code, code),
                "close": r["close"],
                "pctChg": round(r["pctChg"], 3),
                "pattern_desc": desc,
                "color_code": cc.code, "color_bg": cc.bg, "color_fg": cc.fg,
                "is_entry": is_entry, "entry_reason": reason,
                "close_limit_up": bool(lu[i]), "roll_lu_5": int(roll[i]),
            })
    out = pd.DataFrame(rows, columns=COLS)
    out.attrs["dates"] = [str(d)[:10] for d in dates]
    return out


def to_html(snap: pd.DataFrame) -> str:
    dates = snap.attrs["dates"]
    codes = list(dict.fromkeys(snap["code"]))
    lookup = {(r["code"], r["date"]): r for _, r in snap.iterrows()}
    n_entry = int(snap["is_entry"].sum())

    style = (
        "body{font-family:sans-serif;margin:20px;background:#fafafa;}"
        "table{border-collapse:separate;border-spacing:0;font-size:13px;}"
        "th,td{border:1px solid #ccc;padding:5px 8px;text-align:center;}"
        "thead th{background:#333;color:#fff;}"
        "th.name,td.name{position:sticky;left:0;z-index:2;background:#f0f0f0;font-weight:700;min-width:96px;}"
        "thead th.name{z-index:3;background:#333;color:#fff;}"
        "td.desc{text-align:left;white-space:pre-line;min-width:150px;}"
        "td.pct{font-variant-numeric:tabular-nums;}"
        "td.blank{background:#FFFFFF;}"
        "td.entry{outline:2px solid #4a2400;outline-offset:-2px;}"
        "h2{color:#333;}.note{color:#666;font-size:13px;}"
    )
    parts = [
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>",
        "<meta charset='utf-8'><title>近两日入池候选快照</title>",
        f"<style>{style}</style></head><body>",
        f"<h2>近{len(dates)}日跟踪池入池候选快照（{dates[0]} 至 {dates[-1]}）</h2>",
        f"<p class='note'>入池条件：两连板 或 5 交易日内收盘涨停≥2 次。"
        f"本快照入池记录：<b>{n_entry}</b> 条（★入池高亮）</p>",
        "<table><thead><tr><th class='name'>股票名称</th>",
    ]
    for d in dates:
        parts.append(f"<th>{html.escape(d)}</th>")
    parts.append("</tr></thead><tbody>")

    for code in codes:
        r0 = lookup.get((code, dates[0]))
        name = r0["name"] if r0 is not None else code
        parts.append(f"<tr><td class='name' rowspan='2'>{html.escape(str(name))}<br>"
                     f"<span style='font-weight:400;color:#888;font-size:11px'>{html.escape(code)}</span></td>")
        for d in dates:
            r = lookup.get((code, d))
            if r is None:
                parts.append("<td class='blank'></td>")
                continue
            bg, fg = r["color_bg"], r["color_fg"]
            cls = "desc" + (" entry" if r["is_entry"] else "")
            desc = str(r["pattern_desc"])
            mark = "★入池 " + r["entry_reason"] if r["is_entry"] else ""
            parts.append(f'<td class="{cls}" style="background-color:{bg};color:{fg}">'
                         f'{html.escape(mark)}{html.escape(desc)}</td>')
        parts.append("</tr><tr>")
        for d in dates:
            r = lookup.get((code, d))
            if r is None:
                parts.append("<td class='blank'></td>")
                continue
            bg, fg = r["color_bg"], r["color_fg"]
            pct = f"{float(r['pctChg']):+.2f}%"
            parts.append(f'<td class="pct" style="background-color:{bg};color:{fg}">{html.escape(pct)}</td>')
        parts.append("</tr>")
    parts.append("</tbody></table></body></html>")
    return "\n".join(parts)


def main() -> None:
    args = parse_args()
    snap = build(args)
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = snap.attrs["dates"]
    stem = f"entry_snapshot_{ds[0].replace('-','')}_{ds[-1].replace('-','')}"
    csv_path = out_dir / f"{stem}.csv"
    html_path = out_dir / f"{stem}.html"
    snap.to_csv(csv_path, index=False, encoding="utf-8-sig")
    html_path.write_text(to_html(snap), encoding="utf-8")
    print(f"最近 {len(ds)} 日：{ds}；记录 {len(snap)}；入池 {int(snap['is_entry'].sum())} 条")
    print(snap[["date", "name", "close", "pctChg", "is_entry", "entry_reason", "close_limit_up", "roll_lu_5"]].to_string(index=False))
    print(f"\nCSV：{csv_path}")
    print(f"HTML：{html_path}")


if __name__ == "__main__":
    main()
