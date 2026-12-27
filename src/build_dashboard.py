#!/usr/bin/env python3
"""生成独立跟踪池看板（同目录 HTML + JSON）。

数据来源：主日线 parquet 与 src/track_pool.py 输出的 tracking_pool/。
页面结构：
  - 左侧冻结股票名称列；
  - 中间为统一日期轴、可横向滚动并支持缩放（列宽/字号）的日期列，
    每只股票两行：第一行 K 线形态描述，第二行当日涨跌幅，按七色护眼配色；
  - 右侧冻结"跟踪累计涨跌幅"列，以首个涨停前一交易日收盘价为基准，
    多段跟踪周期默认显示最新一段，可在右侧下拉切换。
"""
from __future__ import annotations

import argparse
import html
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

try:
    from .build_index import PROJECT_ROOT, load_daily, locate_input
    from .kline_color import HEX, FG, BOLD
    from .weekly_snapshot import fetch_names
except ImportError:
    from build_index import PROJECT_ROOT, load_daily, locate_input
    from kline_color import HEX, FG, BOLD
    from weekly_snapshot import fetch_names

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "dashboard"
DEFAULT_TRACKING_ROOT = PROJECT_ROOT / "tracking_pool"
DEFAULT_REASONS_DIR = PROJECT_ROOT / "data" / "limit_reasons"
DEFAULT_START_DATE = "2026-12-01"

# 更新日志：按新增顺序追加（最新一条在末尾），版本号采用日期版本 vYYYY.MM.DD.N，
# 同一天内每新增一个功能点 N 递增；新的一天从 .1 重新开始。
# 每条字段统一为：version / type（新增功能|功能优化|数据修复）/ title /
# desc（规则或说明，统一以「规则：」「说明：」开头）/ steps（操作步骤列表）。
CHANGELOG = [
    {
        "version": "v2026.12.27.1",
        "type": "新增功能",
        "title": "独立跟踪池看板",
        "desc": "说明：生成可离线查看的 A 股跟踪池看板，展示每只股票每个跟踪周期的每日形态、涨跌幅与累计涨跌幅。",
        "steps": [
            "打开 dashboard/tracking_dashboard.html，或直接双击单文件版 dashboard/tracking_dashboard_standalone.html。",
            "表头为日期列，左侧冻结股票名称/代码，右侧冻结自首个涨停起累计涨跌幅。",
            "跟踪池规则：纳入出现 2 连板或 3 天 2 板的股票，自首个涨停开始跟踪，最后信号后保留 5 个交易日。",
        ],
    },
    {
        "version": "v2026.12.27.2",
        "type": "功能优化",
        "title": "按首个涨停日期排序",
        "desc": "规则：看板与跟踪汇总表按首次入池日期升序排列，入池越早越靠前。",
        "steps": [
            "无需操作，打开看板即为排序后的结果。",
        ],
    },
    {
        "version": "v2026.12.27.3",
        "type": "数据修复",
        "title": "涨跌停判定修正与冻结列",
        "desc": "规则：涨跌停统一按涨跌停价半分钱容差判定；左右两侧列固定显示，不随日期列滚动。",
        "steps": [
            "无需操作，涨跌停判定自动生效。",
            "左右滚动日期列时，股票名称/代码列与累计涨跌幅列保持冻结。",
            "横向滚动可通过顶部或底部轨道拖动。",
        ],
    },
    {
        "version": "v2026.12.27.4",
        "type": "新增功能",
        "title": "涨停原因弹窗",
        "desc": "说明：查看涨停或曾涨停日期的涨停原因与板块信息。",
        "steps": [
            "点击形态描述中带虚线下划线的涨停或曾涨停日期单元格。",
            "弹窗显示同花顺涨停原因、东财行业板块、连板/炸板/涨停统计与涨幅。",
            "点击空白处或按 Esc 关闭弹窗。",
        ],
    },
    {
        "version": "v2026.12.27.5",
        "type": "新增功能",
        "title": "多期分行、描述排版与日期区间",
        "desc": "规则：同一股票的多个跟踪周期各自占两行并分块显示；断板后再次涨停按本周期累计显示「X天Y板」。",
        "steps": [
            "每个跟踪周期独立显示形态描述行与涨跌幅行。",
            "形态描述水平居中并自动换行。",
            "工具栏「起始日期」输入框可指定起始日；「近30日」「本月」「全部」按钮快速切换。",
            "默认显示最新交易日往前共 30 个交易日。",
        ],
    },
    {
        "version": "v2026.12.27.6",
        "type": "功能优化",
        "title": "外部日线合并补齐",
        "desc": "规则：更新/合并流程自动查缺补漏并补齐派生列，同步刷新主日线、按日缓存、跟踪池、看板 JSON 与单文件版。",
        "steps": [
            "无需手动操作，运行更新流程时自动执行。",
        ],
    },
    {
        "version": "v2026.12.27.7",
        "type": "功能优化",
        "title": "单文件离线打开",
        "desc": "说明：单文件版内联全部看板数据，不再受 file:// 下 fetch 失败限制；原 HTML+JSON 保留作开发版。",
        "steps": [
            "双击 dashboard/tracking_dashboard_standalone.html 即可离线打开。",
        ],
    },
    {
        "version": "v2026.12.27.8",
        "type": "新增功能",
        "title": "多期独立排序与起始日过滤",
        "desc": "规则：有多期的个股按每期自己的起始日独立参与排序；修改起始日期后，在该日期前已出池的周期自动隐藏。",
        "steps": [
            "无需操作，多期个股按各自起始日排序。",
            "修改工具栏「起始日期」后，仍跨期跟踪或之后新入池的周期正常显示。",
        ],
    },
    {
        "version": "v2026.12.27.9",
        "type": "数据修复",
        "title": "停牌数据修正",
        "desc": "规则：停牌日形态统一显示「停牌」；停牌日不计入最后信号后 5 个交易日保留计数；停牌日 OHLC 规整为停牌前最后有效收盘价。",
        "steps": [
            "无需操作，停牌日描述、保留计数与 OHLC 自动按规则处理。",
        ],
    },
    {
        "version": "v2026.12.27.10",
        "type": "新增功能",
        "title": "K线弹框",
        "desc": "说明：查看任一跟踪周期的 K 线走势；区间覆盖跟踪起始日前一交易日到出池日。",
        "steps": [
            "点击任意一期的股票名称单元格，弹出该跟踪期 K 线图。",
            "图中包含蜡烛图、成交量、MA5/10/20 与入池/出池标记。",
            "鼠标悬浮显示日期、开高低收、涨跌幅、成交量、均线与当日形态。",
            "点击关闭按钮、点击遮罩或按 Esc 关闭弹框。",
        ],
    },
    {
        "version": "v2026.12.27.11",
        "type": "功能优化",
        "title": "K线七色配色",
        "desc": "规则：K 线蜡烛按对应日期在表格中的七色护眼配色着色（表格底色填充 + 深色描边）；成交量柱保持红涨绿跌。",
        "steps": [
            "无需操作，打开 K 线弹框即按七色配色显示。",
            "弹框图例同步显示七色色块。",
        ],
    },
    {
        "version": "v2026.12.27.12",
        "type": "新增功能",
        "title": "拖动排序与本地保存",
        "desc": "规则：调整后的全局顺序自动保存到浏览器本地存储，下次打开保持修改后的顺序。",
        "steps": [
            "按住任意股票名称单元格上下拖动，橙色落点线指示插入位置后松手。",
            "点击工具栏「重置排序」可清除自定义顺序，恢复按起始日期默认排序。",
        ],
    },
    {
        "version": "v2026.12.27.13",
        "type": "新增功能",
        "title": "自动更新服务、16:00 规则与进度提示",
        "desc": "规则：每天 16:00 后自动检查并下载当日最新数据；未到 16:00 只显示前一交易日数据；遗漏交易日自动补下载。",
        "steps": [
            "终端运行 python3 src/open_dashboard.py 启动本地服务并自动打开看板。",
            "下载、合并、涨停原因、重算跟踪池与生成看板时，页面弹窗和命令行显示百分比进度。",
            "点击工具栏「检查更新」可手动触发更新。",
        ],
    },
    {
        "version": "v2026.12.27.14",
        "type": "功能优化",
        "title": "滚动条置底与移除颜色图例",
        "desc": "说明：日期横向滚动轨道固定于页面底部；移除原滑轨下方的颜色提示图例，可视区域相应增大。",
        "steps": [
            "直接左右拖动页面底部的水平滚动条查看不同日期。",
        ],
    },
    {
        "version": "v2026.12.27.15",
        "type": "新增功能",
        "title": "更新日志按钮",
        "desc": "规则：日志按新增顺序倒序显示（最新功能在最上方）；版本号按 vYYYY.MM.DD.N 顺序递增，并同步显示在按钮上。",
        "steps": [
            "点击标题「龙图腾」右侧的「更新日志」按钮，查看各功能点的版本、规则说明与操作步骤。",
            "点击关闭按钮、空白处或按 Esc 关闭日志弹窗。",
        ],
    },
    {
        "version": "v2026.12.27.16",
        "type": "新增功能",
        "title": "周期标签与标签筛选",
        "desc": "规则：每个跟踪周期单独设置一个标签（不联动）；未开启标签筛选时自动隐藏「跟风」周期，勾选「跟风」后才显示；标签与筛选条件保存在浏览器本地。",
        "steps": [
            "点击股票名称右侧的标签按钮，在弹出小窗中选择「先于」「补涨」「切换」「跟风」「套利」之一；或在自定义输入框填写最多 10 字的新标签后点击「添加」；点击「清除标签」取消该期标签。",
            "每期同时只保留一个标签，仅作用于当前股票当前跟踪周期。",
            "点击表头「标签筛选」按钮，可单选或多选标签；多选为匹配任一标签即显示；点击「清空筛选」恢复未筛选状态。",
            "标签、自定义标签、已选筛选项与名称搜索词自动保存到浏览器本地存储，下次打开保持。",
            "点击弹窗外空白处或按 Esc 关闭小窗。",
        ],
    },
]
DASHBOARD_VERSION = CHANGELOG[-1]["version"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="生成独立跟踪池看板（HTML + 同目录 JSON）")
    p.add_argument("--input", type=Path, default=None, help="主日线 parquet")
    p.add_argument("--tracking-root", type=Path, default=DEFAULT_TRACKING_ROOT)
    p.add_argument("--reasons-dir", type=Path, default=DEFAULT_REASONS_DIR,
                   help="按日涨停原因 JSON 目录（src/fetch_limit_reasons.py 输出）")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--start-date", type=str, default=None,
                   help="只看该日期及之后的跟踪周期与数据（默认全部，由页面起始日期控件筛选）")
    p.add_argument("--end-date", type=str, default=None, help="截止日期（默认数据末日）")
    p.add_argument("--stem", type=str, default="tracking_dashboard", help="输出文件名主干")
    p.add_argument("--no-name", action="store_true", help="不联网取股票名称，直接用代码")
    return p.parse_args()


def _num(v) -> float | None:
    try:
        f = float(v)
        return None if pd.isna(f) else round(f, 3)
    except (TypeError, ValueError):
        return None


def build_payload(args: argparse.Namespace) -> dict:
    daily_path = locate_input(args.input)
    df = load_daily(daily_path)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    full = df
    start = args.start_date or df["date"].min()
    end = args.end_date or df["date"].max()
    df = df[(df["date"] >= start) & (df["date"] <= end)]
    dates = sorted(df["date"].unique())
    if not dates:
        raise RuntimeError(f"{start} 至 {end} 无日线数据")

    summary_path = args.tracking_root / "tracking_summary.parquet"
    if not summary_path.exists():
        raise RuntimeError(f"未找到跟踪池汇总：{summary_path}")
    summary = pd.read_parquet(summary_path)
    if summary.empty:
        raise RuntimeError("跟踪池汇总为空，请先运行 python3 src/track_pool.py")
    summary = summary[(summary["entry_date"].astype(str) >= start)
                      & (summary["entry_date"].astype(str) <= end)].copy()
    if summary.empty:
        raise RuntimeError(f"{start} 至 {end} 没有跟踪周期，请先运行 python3 src/track_pool.py")

    # 为 K 线弹框准备跟踪个股的全量日线、均线（段内按 5/10/20 日，跨数据空档不连算）
    need_codes = set(summary["code"].astype(str))
    fullk = full[full["code"].isin(need_codes)].copy()
    fullk["_dt"] = pd.to_datetime(fullk["date"])
    fullk = fullk.sort_values(["code", "date"]).reset_index(drop=True)
    fullk["_seg"] = fullk.groupby("code")["_dt"].transform(
        lambda s: s.diff().gt(pd.Timedelta(days=15)).cumsum())
    for n in (5, 10, 20):
        fullk[f"ma{n}"] = fullk.groupby(["code", "_seg"])["close"].transform(
            lambda s, n=n: s.rolling(n, min_periods=n).mean().round(3))
    full_by_code = {c: g.reset_index(drop=True) for c, g in fullk.groupby("code", sort=False)}
    pos_by_code = {c: {d: i for i, d in enumerate(g["date"])} for c, g in full_by_code.items()}

    # 按日涨停原因（仅收盘涨停/曾涨停日挂接到对应单元格）
    reasons: dict[tuple[str, str], dict] = {}
    reasons_dir: Path = args.reasons_dir.resolve()
    if reasons_dir.exists():
        for fp in sorted(reasons_dir.glob("*.json")):
            try:
                obj = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            d = str(obj.get("date") or fp.stem)
            for code, info in (obj.get("items") or {}).items():
                reasons[(d, code)] = info

    by_code_dir = args.tracking_root / "by_code"
    records: dict[str, dict] = {}
    reason_hits = 0
    for _, s in summary.sort_values(["code", "entry_date", "pool_id"]).iterrows():
        code = str(s["code"])
        fp = by_code_dir / str(s["file"])
        if not fp.exists():
            continue
        seg = pd.read_parquet(fp)
        days = {}
        for _, r in seg.iterrows():
            d = str(r["date"])[:10]
            if d < start or d > end:
                continue
            cell = {
                "desc": "" if pd.isna(r.get("pattern_desc")) else str(r["pattern_desc"]),
                "pct": _num(r.get("pctChg")),
                "color": str(r.get("color_code") or "n"),
            }
            is_limit = bool(r.get("close_limit_up")) or bool(r.get("ever_limit_up"))
            if is_limit and (d, code) in reasons:
                info = reasons[(d, code)]
                if info.get("reason") or info.get("hybk"):
                    cell["reason"] = {
                        k: info.get(k) for k in
                        ("reason", "hybk", "lbc", "zbc", "zttj_days", "zttj_ct", "zhangfu", "sources")
                        if info.get(k) not in (None, "", [])
                    }
                    reason_hits += 1
            days[d] = cell
        if not days:
            continue
        # K 线数据：跟踪起始日前一交易日（同段内）到出池日，含均线与快照
        bars = []
        g = full_by_code.get(code)
        if g is not None:
            pos = pos_by_code.get(code, {})
            entry_s = str(s["entry_date"])[:10]
            exit_s = str(s["exit_date"])[:10]
            ei, xi = pos.get(entry_s), pos.get(exit_s)
            if ei is not None and xi is not None:
                si = ei
                if ei > 0:
                    prev_dt = g.at[ei - 1, "_dt"]
                    cur_dt = g.at[ei, "_dt"]
                    if (cur_dt - prev_dt).days <= 15:
                        si = ei - 1
                for r in g.iloc[si:xi + 1].itertuples(index=False):
                    vol = getattr(r, "volume", None)
                    vol = None if pd.isna(vol) else int(round(float(vol)))
                    bars.append([
                        r.date, _num(r.open), _num(r.high), _num(r.low), _num(r.close),
                        vol, _num(getattr(r, "ma5", None)), _num(getattr(r, "ma10", None)),
                        _num(getattr(r, "ma20", None)), _num(getattr(r, "pctChg", None)),
                    ])
        cycle = {
            "pool_id": int(s["pool_id"]),
            "entry_date": str(s["entry_date"])[:10],
            "exit_date": str(s["exit_date"])[:10],
            "last_signal_date": str(s.get("last_signal_date") or s["entry_date"])[:10],
            "entry_prev_close": _num(s.get("entry_prev_close")),
            "final_cum_pct": _num(s.get("final_cum_pct")),
            "max_cum_pct": _num(s.get("max_cum_pct")),
            "min_cum_pct": _num(s.get("min_cum_pct")),
            "exit_reason": str(s.get("exit_reason") or ""),
            "duration": int(s.get("duration") or len(days)),
            "days": days,
            "bars": bars,
        }
        records.setdefault(code, {"code": code, "name": code, "cycles": []})["cycles"].append(cycle)

    if not records:
        raise RuntimeError("没有可展示的跟踪明细，请检查 tracking_pool/by_code")

    # 个股按首个涨停板所在日期（最早跟踪周期的 entry_date）升序，同日按代码
    codes = sorted(records, key=lambda c: (min(x["entry_date"] for x in records[c]["cycles"]), c))
    names = {} if args.no_name else fetch_names(codes)
    for code in codes:
        records[code]["name"] = names.get(code, code)
    stocks = [records[c] for c in codes]

    return {
        "meta": {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "data_start": dates[0],
            "data_end": dates[-1],
            "dates": dates,
            "stock_count": len(stocks),
            "cycle_count": sum(len(s["cycles"]) for s in stocks),
            "reason_hits": reason_hits,
            "color": {"HEX": HEX, "FG": FG, "BOLD": sorted(BOLD)},
        },
        "stocks": stocks,
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>龙图腾 · __TITLE__</title>
<style>
:root{
  --col-w:136px;
  --font-size:12px;
  --name-w:150px;
  --total-w:176px;
  --border:#d8dde3;
  --head-bg:#263445;
  --head-fg:#f3f6fa;
}
*{box-sizing:border-box}
body{margin:0;background:#f5f7fa;color:#22303e;
     font-family:"PingFang SC","Microsoft YaHei",system-ui,sans-serif;font-size:var(--font-size)}
header{position:sticky;top:0;z-index:20;background:#fff;border-bottom:1px solid var(--border);
       padding:10px 16px 6px;display:flex;flex-wrap:wrap;align-items:center;gap:10px 14px;
       box-shadow:0 1px 4px rgba(20,40,60,.06)}
.hscroll{position:fixed;left:0;right:0;bottom:0;z-index:30;overflow-x:auto;overflow-y:hidden;
         height:16px;background:#e8eef5;border-top:1px solid #c8d4e0}
.hscroll::-webkit-scrollbar{height:13px}
.hscroll::-webkit-scrollbar-track{background:#e8eef5}
.hscroll::-webkit-scrollbar-thumb{background:#9fb2c6;border-radius:6px}
.hscroll-inner{height:1px}
header h1{font-size:17px;margin:0 8px 0 0;color:#1b2b3b}
.meta{color:#66788a;font-size:12px}
.toolbar{margin-left:auto;display:flex;align-items:center;gap:8px;font-size:12px}
.toolbar input[type=range]{width:150px;accent-color:#3b6ea5}
.toolbar button{border:1px solid #c6d2de;background:#fff;border-radius:4px;padding:3px 9px;
                cursor:pointer;color:#22303e;white-space:nowrap}
.toolbar button:hover{background:#eef3f8}
.toolbar input[type=search]{border:1px solid #c6d2de;border-radius:4px;padding:4px 8px;width:150px}
.date-range{display:flex;align-items:center;gap:5px;font-size:12px;white-space:nowrap}
.date-range input[type=date]{border:1px solid #c6d2de;border-radius:4px;padding:3px 5px;font-size:12px}
.date-range button{border:1px solid #c6d2de;background:#fff;border-radius:4px;padding:3px 7px;
                   cursor:pointer;color:#22303e;white-space:nowrap}
.date-range button:hover{background:#eef3f8}
#zoom-val{min-width:38px;text-align:right;font-variant-numeric:tabular-nums}
.wrap{overflow:auto;max-height:calc(100vh - 84px);padding:0 0 28px}
table{border-collapse:separate;border-spacing:0;table-layout:fixed;width:max-content;
      background:#fff;box-shadow:0 2px 10px rgba(20,40,60,.08)}
th,td{border-right:1px solid var(--border);border-bottom:1px solid var(--border);
      padding:4px 6px;vertical-align:middle;text-align:center;overflow:hidden;
      font-size:var(--font-size)}
thead th{position:sticky;top:0;z-index:6;background:var(--head-bg);color:var(--head-fg);
         height:42px;font-weight:600}
thead th.col-name{left:0;z-index:9;width:var(--name-w);min-width:var(--name-w)}
thead th.col-total{right:0;z-index:9;width:var(--total-w);min-width:var(--total-w)}
th.col-date{width:var(--col-w);min-width:var(--col-w)}
th.col-date small{display:block;font-size:10px;font-weight:400;color:#b9c8d8;margin-top:2px}
th.col-date.is-entry{background:#3d5a78}
tbody tr{height:34px}
tbody tr.desc-row td{height:auto;min-height:44px}
tbody td.col-name{position:sticky;left:0;z-index:4;background:#f1f4f8;font-weight:700;
                  width:var(--name-w);min-width:var(--name-w);text-align:left;
                  padding-left:10px;line-height:1.25;border-right:1px solid #b8c5d3}
tbody td.col-name small{display:block;font-weight:400;color:#7b8b9c;font-size:10px}
tbody td.col-total{position:sticky;right:0;z-index:4;background:#fbfcfd;
                   width:var(--total-w);min-width:var(--total-w);line-height:1.35;
                   border-left:1px solid #b8c5d3}
thead th.col-name{border-right:1px solid #4b6078}
thead th.col-total{border-left:1px solid #4b6078}
tbody td.cell{width:var(--col-w);min-width:var(--col-w);max-width:var(--col-w)}
td.desc{white-space:pre-line;text-align:center;line-height:1.25;word-break:break-all}
td.pct{font-variant-numeric:tabular-nums;white-space:nowrap}
td.blank{background:#FFFFFF!important}
td.is-entry{box-shadow:inset 3px 0 0 #d98a2b}
td.is-exit{box-shadow:inset -3px 0 0 #5b8dbd}
.total-pct{font-size:calc(var(--font-size) + 3px);font-weight:700;font-variant-numeric:tabular-nums}
.total-meta{display:block;color:#7a8b9c;font-size:10px;margin-top:2px}
.cycle-select{margin-top:4px;width:96%;font-size:11px;border:1px solid #c9d5e1;border-radius:3px;
              background:#fff;color:#263445;padding:1px 2px}
td.desc.has-reason{cursor:pointer;text-decoration:underline dotted #8a5a1a;text-underline-offset:2px}
#tip{position:fixed;z-index:60;display:none;max-width:340px;min-width:210px;
     background:#fff;border:1px solid #c4d1de;border-radius:6px;padding:9px 11px;
     box-shadow:0 6px 20px rgba(20,40,60,.18);font-size:12px;line-height:1.5;color:#22303e}
#tip .tip-head{font-weight:700;border-bottom:1px solid #e5ebf1;padding-bottom:5px;margin-bottom:6px}
#tip .tip-label{color:#7b8b9c;margin-top:4px}
#tip .tip-reason{font-weight:600;color:#8a3c00;white-space:pre-wrap}
#msg{padding:24px;color:#a33;font-size:14px}
tbody td.col-name.clickable{cursor:grab}
tbody td.col-name.clickable:hover{background:#e3edf7}
th.col-name .th-name{display:flex;flex-direction:column;align-items:center;gap:3px;line-height:1.15}
.tag-filter-btn{font-size:10px;padding:1px 6px;border-radius:3px;border:1px solid #6c8ba8;
                background:#31465c;color:#e8f0f7;cursor:pointer;white-space:nowrap;font-weight:400}
.tag-filter-btn:hover{background:#3e5872}
.tag-filter-btn.active{background:#d98a2b;border-color:#d98a2b;color:#fff;font-weight:700}
.name-line{display:flex;align-items:center;gap:4px;flex-wrap:wrap;font-weight:700}
.stock-name{line-height:1.25}
.tag-btn{font-size:10px;line-height:1.2;padding:1px 5px;border-radius:8px;border:1px solid #b7c5d4;
         background:#fff;color:#6b7b8c;cursor:pointer;white-space:nowrap;font-weight:400}
.tag-btn:hover{border-color:#7f9ab4;color:#263445}
.tag-btn.has-tag{font-weight:700}
.tag-btn.tag-pre{background:#fde2e1;color:#8a2b26;border-color:#e2a39d}
.tag-btn.tag-add{background:#fdebd6;color:#8a4b00;border-color:#e8bc85}
.tag-btn.tag-switch{background:#f0e1f8;color:#5b2c7d;border-color:#c9a7df}
.tag-btn.tag-follow{background:#eceff1;color:#4e5b66;border-color:#b8c2ca}
.tag-btn.tag-arb{background:#dfefff;color:#1f4f85;border-color:#9cc0e3}
.tag-btn.tag-custom{background:#dff3ef;color:#1d6455;border-color:#96cfc3}
.tagpop{position:fixed;z-index:100;display:none;background:#fff;border:1px solid #c4d1de;
        border-radius:6px;padding:8px;box-shadow:0 6px 20px rgba(20,40,60,.22);
        font-size:12px;color:#22303e;min-width:160px;max-width:270px}
.tagpop-title{font-weight:700;margin-bottom:6px;color:#1b2b3b}
.tagpop-tip{font-size:10px;color:#7b8b9c;margin-top:5px;line-height:1.4}
.tagpop-actions{margin-top:7px;text-align:right}
.tagpop-actions button,.tagpick-foot button,.tagpick-custom button{border:1px solid #c6d2de;
        background:#fff;border-radius:4px;padding:2px 8px;cursor:pointer;color:#22303e;font-size:11px}
.tagpop-actions button:hover,.tagpick-foot button:hover,.tagpick-custom button:hover{background:#eef3f8}
.tagopt{display:flex;align-items:center;gap:6px;padding:3px 2px;cursor:pointer;user-select:none}
.tagopt input{accent-color:#3b6ea5}
.tagpick-head{font-weight:700;margin-bottom:6px;color:#1b2b3b;line-height:1.4}
.tagpick-opts{display:flex;flex-wrap:wrap;gap:5px;margin-bottom:7px}
.tagopt-btn{border:1px solid #c6d2de;background:#fff;border-radius:11px;padding:2px 9px;
            cursor:pointer;color:#263445;font-size:12px}
.tagopt-btn:hover{background:#eef3f8}
.tagopt-btn.selected{background:#d98a2b;border-color:#d98a2b;color:#fff;font-weight:700}
.tagpick-custom{display:flex;gap:4px;margin-bottom:7px}
.tagpick-custom input{flex:1;min-width:0;border:1px solid #c6d2de;border-radius:4px;padding:3px 6px;
                      font-size:12px}
.tagpick-foot{display:flex;justify-content:flex-end;gap:6px}
tbody tr.dragging td{opacity:.35}
#kdrop{position:fixed;height:3px;background:#d98a2b;border-radius:2px;display:none;
       z-index:75;pointer-events:none;box-shadow:0 0 0 1px rgba(255,255,255,.6)}
#kdrag{position:fixed;display:none;z-index:85;pointer-events:none;background:#fff;
       border:1px solid #8fb0cf;border-radius:4px;padding:4px 9px;font-size:12px;
       box-shadow:0 4px 14px rgba(20,40,60,.25);color:#1b2b3b;white-space:nowrap}
.changelog-btn{margin-left:2px;border:1px solid #c6d2de;background:#fff;border-radius:4px;
               padding:3px 9px;cursor:pointer;color:#22303e;font-size:12px;
               display:inline-flex;align-items:center;gap:6px}
.changelog-btn:hover{background:#eef3f8}
.changelog-btn .cl-ver{color:#7b8b9c;font-size:11px;font-variant-numeric:tabular-nums}
#clmodal{position:fixed;inset:0;z-index:92;display:none;background:rgba(20,35,50,.45);
         align-items:center;justify-content:center;padding:16px}
#clmodal.open{display:flex}
.clbox{background:#fff;border-radius:8px;box-shadow:0 12px 40px rgba(10,25,40,.35);
       width:min(780px,94vw);max-height:88vh;display:flex;flex-direction:column;overflow:hidden}
.clhead{display:flex;align-items:center;gap:10px;padding:10px 14px;border-bottom:1px solid #dde4ec}
.clhead h2{font-size:15px;margin:0;color:#1b2b3b}
.clhead .cl-cur{color:#66788a;font-size:12px}
.clclose{margin-left:auto;border:1px solid #c6d2de;background:#fff;border-radius:4px;
         width:28px;height:26px;cursor:pointer;color:#22303e;font-size:14px;line-height:1}
.clclose:hover{background:#eef3f8}
.clbody{overflow:auto;padding:8px 16px 14px}
.cl-item{border-bottom:1px dashed #e3e9ef;padding:10px 0}
.cl-item:last-child{border-bottom:none}
.cl-item-head{display:flex;align-items:center;gap:8px;margin-bottom:5px;flex-wrap:wrap}
.cl-version{background:#eaf1f8;color:#2b5a88;border-radius:4px;padding:1px 7px;font-size:11px;
            font-weight:700;font-variant-numeric:tabular-nums}
.cl-title{font-size:13px;font-weight:700;color:#1b2b3b}
.cl-type{font-size:10px;border-radius:3px;padding:1px 6px;background:#eef4f9;color:#35587a;
         border:1px solid #cdddea}
.cl-desc{font-size:12px;color:#4c5d6e;line-height:1.65;margin:2px 0 4px}
.cl-sub{font-size:11px;color:#7b8b9c;margin:4px 0 2px}
.cl-ops{margin:0;padding-left:20px;color:#3d4d5d;font-size:12px;line-height:1.75}
.cl-ops li{margin:2px 0}
.kmodal{position:fixed;inset:0;z-index:80;display:none;background:rgba(20,35,50,.45);
        align-items:center;justify-content:center;padding:16px}
.kmodal.open{display:flex}
.kbox{background:#fff;border-radius:8px;box-shadow:0 12px 40px rgba(10,25,40,.35);
      width:min(1080px,96vw);max-height:94vh;display:flex;flex-direction:column;overflow:hidden}
.khead{display:flex;align-items:center;gap:10px;padding:9px 14px;border-bottom:1px solid #dde4ec}
.khead h2{font-size:15px;margin:0;color:#1b2b3b}
.khead .kinfo{color:#66788a;font-size:12px}
.kclose{margin-left:auto;border:1px solid #c6d2de;background:#fff;border-radius:4px;
        width:28px;height:26px;cursor:pointer;font-size:14px;line-height:1;color:#22303e}
.kclose:hover{background:#eef3f8}
.klegend{display:flex;gap:14px;flex-wrap:wrap;padding:6px 14px 0;font-size:11px;color:#4c5d6e}
.klegend i{display:inline-block;width:14px;height:2px;vertical-align:middle;margin-right:4px}
.kbody{position:relative;padding:4px 10px 10px}
#kcanvas{width:100%;height:min(62vh,520px);display:block}
#khover{position:fixed;display:none;pointer-events:none;background:rgba(255,255,255,.97);
        border:1px solid #c4d1de;border-radius:5px;padding:7px 9px;font-size:11px;
        line-height:1.55;box-shadow:0 4px 14px rgba(20,40,60,.18);z-index:90}
#upd-mask{position:fixed;inset:0;z-index:95;display:none;background:rgba(15,30,45,.45);
          align-items:center;justify-content:center;padding:16px}
#upd-mask.open{display:flex}
.upd-box{background:#fff;border-radius:8px;padding:18px 20px 14px;width:min(500px,92vw);
         box-shadow:0 12px 40px rgba(10,25,40,.35)}
.upd-title{font-size:15px;font-weight:700;color:#1b2b3b;margin-bottom:8px}
.upd-stage{font-size:13px;color:#22303e;font-weight:600}
.upd-bar{height:12px;background:#e8eef5;border-radius:6px;overflow:hidden;margin:10px 0 8px}
.upd-fill{height:100%;width:0;background:linear-gradient(90deg,#4d86bd,#6da9dd);transition:width .25s}
.upd-msg{font-size:12px;color:#66788a;min-height:18px;word-break:break-all;line-height:1.5}
.upd-actions{margin-top:10px;text-align:right}
.upd-actions button{border:1px solid #c6d2de;background:#fff;border-radius:4px;padding:4px 12px;
                   cursor:pointer;color:#22303e;font-size:12px}
.upd-actions button:hover{background:#eef3f8}
</style>
</head>
<body>
<header>
  <h1>龙图腾</h1>
  <button id="changelog-btn" class="changelog-btn" title="查看更新日志">更新日志 <span class="cl-ver" id="cl-ver"></span></button>
  <div class="meta" id="meta"></div>
  <div class="meta" id="server-meta"></div>
  <div class="toolbar">
    <button id="check-update" style="display:none" title="立即检查并更新数据">检查更新</button>
    <div class="date-range">起始日期
      <input type="date" id="start-date">
      <button data-range="30" title="从最新交易日往前共30个交易日">近30日</button>
      <button data-range="month" title="数据最新日所在月份的第一天">本月</button>
      <button data-range="all" title="全部交易日">全部</button>
    </div>
    <input type="search" id="filter" placeholder="筛选名称/代码">
    <label>列缩放 <input type="range" id="zoom" min="70" max="220" step="5" value="100">
      <span id="zoom-val">100%</span></label>
    <button id="zoom-out" title="缩小">−</button>
    <button id="zoom-in" title="放大">＋</button>
    <button id="zoom-reset">重置</button>
    <button id="order-reset" title="清除自定义排序，恢复按起始日期排序">重置排序</button>
  </div>
</header>
<div class="wrap" id="wrap"><div id="msg">加载数据中…</div></div>
<div class="hscroll" id="hscroll" title="日期横向滚动"><div class="hscroll-inner" id="hscroll-inner"></div></div>
<div id="tip"></div>
<div id="kdrop"></div>
<div id="kdrag"></div>
<div id="tagfilter-pop" class="tagpop"></div>
<div id="tagpick-pop" class="tagpop"></div>
<div id="kmodal" class="kmodal" role="dialog" aria-modal="true">
  <div class="kbox">
    <div class="khead">
      <h2 id="ktitle"></h2>
      <div class="kinfo" id="kinfo"></div>
      <button class="kclose" id="kclose" title="关闭 (Esc)">✕</button>
    </div>
    <div class="klegend" id="klegend"></div>
    <div class="kbody"><canvas id="kcanvas"></canvas><div id="khover"></div></div>
  </div>
</div>
<div id="clmodal" role="dialog" aria-modal="true">
  <div class="clbox">
    <div class="clhead"><h2>龙图腾 · 更新日志</h2><span class="cl-cur" id="clcur"></span><button class="clclose" id="clclose" title="关闭 (Esc)">✕</button></div>
    <div class="clbody" id="clbody"></div>
  </div>
</div>
<div id="upd-mask">
  <div class="upd-box">
    <div class="upd-title">数据更新</div>
    <div class="upd-stage" id="upd-stage">正在检查更新…</div>
    <div class="upd-bar"><div class="upd-fill" id="upd-fill"></div></div>
    <div class="upd-msg" id="upd-msg"></div>
    <div class="upd-actions"><button id="upd-close" style="display:none">关闭</button></div>
  </div>
</div>
<script>
let DATA=null, REASON={};
const SERVER_MODE=(location.protocol==='http:'||location.protocol==='https:');
let CUTOFF_DATE=null, SERVER_STATUS=null, POLL_TIMER=null, LOADED_VERSION=null;
const INLINE_DATA=__INLINE_DATA__;
const DASHBOARD_VERSION=__VERSION__;
const CHANGELOG=__CHANGELOG__;
const WD=['日','一','二','三','四','五','六'];
const HEX=__HEX__, FG=__FG__, BOLD=new Set(__BOLD__);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=p=>(p===null||p===undefined||Number.isNaN(p))?'':(p>0?'+':'')+Number(p).toFixed(2)+'%';

function syncHScroll(){
  const wrap=document.getElementById('wrap'), hs=document.getElementById('hscroll');
  const t=wrap.querySelector('table');
  document.getElementById('hscroll-inner').style.width=(t?t.scrollWidth:0)+'px';
  if(hs.scrollLeft!==wrap.scrollLeft) hs.scrollLeft=wrap.scrollLeft;
}

function setZoom(pct){
  pct=Math.max(70,Math.min(220,Math.round(pct/5)*5));
  document.documentElement.style.setProperty('--col-w',Math.round(136*pct/100)+'px');
  document.documentElement.style.setProperty('--font-size',Math.max(10,Math.min(18,12*pct/100)).toFixed(1)+'px');
  document.getElementById('zoom').value=pct;
  document.getElementById('zoom-val').textContent=pct+'%';
  requestAnimationFrame(syncHScroll);
}

function clientCutoffDate(){
  if(!DATA) return null;
  const now=new Date();
  const p=n=>String(n).padStart(2,'0');
  const ymd=now.getFullYear()+'-'+p(now.getMonth()+1)+'-'+p(now.getDate());
  const after16=now.getHours()>=16;
  let c=null;
  DATA.meta.dates.forEach(d=>{if(d<ymd||(d===ymd&&after16)) c=d;});
  return c;
}
function effectiveCutoff(){return CUTOFF_DATE||clientCutoffDate();}
function activeDates(){
  const start=document.getElementById('start-date').value;
  const cut=effectiveCutoff();
  return DATA.meta.dates.filter(d=>(!start||d>=start)&&(!cut||d<=cut));
}
function constrainStartDate(){
  if(!DATA) return;
  const sd=document.getElementById('start-date');
  const cut=effectiveCutoff();
  const last=cut||DATA.meta.dates[DATA.meta.dates.length-1];
  if(last){sd.max=last; if(sd.value>last) sd.value=last;}
}

function render(){
  const wrap=document.getElementById('wrap');
  const dates=activeDates(), stocks=DATA.stocks;
  const start=document.getElementById('start-date').value;
  const kw=(document.getElementById('filter').value||'').trim().toLowerCase();
  const shown=stocks.filter(s=>!kw||s.name.toLowerCase().includes(kw)||s.code.toLowerCase().includes(kw));
  // 每期独立按起始日期参与排序；起始日期时已出池的期（exit_date < 起始日）隐藏
  const rows=[];
  shown.forEach(s=>s.cycles.forEach(c=>{
    if(start && c.exit_date < start) return;
    const key=cycleKey(s,c);
    const cycleTag=TAGS[key]||'';
    // 未选择标签筛选时自动隐藏「跟风」；选择后按 OR 规则匹配所选标签
    if(TAG_FILTER.length){
      if(!TAG_FILTER.includes(cycleTag)) return;
    }else if(cycleTag==='跟风'){
      return;
    }
    rows.push({s,c,key,cycleTag});
  }));
  const rank={}; CUSTOM_ORDER.forEach((k,i)=>{rank[k]=i;});
  const defSort=(a,b)=>a.c.entry_date.localeCompare(b.c.entry_date) ||
    a.s.code.localeCompare(b.s.code) || (a.c.pool_id-b.c.pool_id);
  rows.sort((a,b)=>{
    const ra=rank[a.key], rb=rank[b.key];
    if(ra!==undefined && rb!==undefined) return ra-rb;
    if(ra!==undefined) return -1;
    if(rb!==undefined) return 1;
    return defSort(a,b);
  });
  const tfLabel='标签筛选'+(TAG_FILTER.length?'('+TAG_FILTER.length+')':'')+' ▾';
  const head=['<table><thead><tr><th class="col-name"><div class="th-name"><span>股票名称 / 代码</span><button id="tag-filter-btn" class="tag-filter-btn'+(TAG_FILTER.length?' active':'')+'" title="按标签筛选（可多选）">'+tfLabel+'</button></div></th>'];
  dates.forEach(d=>{
    const dt=new Date(d+'T00:00:00');
    head.push('<th class="col-date">'+d.slice(5)+'<small>周'+WD[dt.getDay()]+'</small></th>');
  });
  head.push('<th class="col-total">自首个涨停起累计涨跌幅<br><small style="font-weight:400;color:#b9c8d8">（至最后在池交易日）</small></th></tr></thead><tbody>');
  const body=[];
  if(!rows.length){
    body.push('<tr><td id="msg" colspan="'+(dates.length+2)+'">没有匹配的股票（可调整名称搜索，或点击表头「标签筛选」修改/清空筛选）</td></tr>');
  }
  rows.forEach(({s,c,key,cycleTag})=>{
    // 每个跟踪周期独立占两行（形态描述行 + 涨跌幅行）
    const total=c.final_cum_pct;
    const periodTag=s.cycles.length>1?' · 第'+c.pool_id+'期':'';
    const tagCls='tag-btn'+(cycleTag?' has-tag '+tagClass(cycleTag):'');
    const tagBtn='<button class="'+tagCls+'" data-code="'+esc(s.code)+'" data-pool="'+c.pool_id+
      '" title="设置标签（当前：'+(cycleTag?esc(cycleTag):'未设置')+'）">'+
      esc(cycleTag||'标签')+'</button>';
    body.push('<tr class="desc-row" data-key="'+esc(key)+'"><td class="col-name clickable" rowspan="2" title="点击查看该跟踪期K线，按住上下拖动调整顺序" data-code="'+esc(s.code)+'" data-pool="'+c.pool_id+'"><span class="name-line"><span class="stock-name">'+esc(s.name)+'</span>'+tagBtn+'</span>'+
      '<small>'+esc(s.code)+periodTag+'</small></td>');
    dates.forEach(d=>{
      const cell=c.days[d];
      if(!cell){body.push('<td class="cell desc blank"></td>');return;}
      const bg=HEX[cell.color]||'#FFFFFF', fg=FG[cell.color]||'#000000';
      const cls='cell desc'+(d===c.entry_date?' is-entry':'')+(d===c.exit_date?' is-exit':'')+
        (cell.reason?' has-reason':'');
      body.push('<td class="'+cls+'"'+(cell.reason?' data-code="'+esc(s.code)+'" data-date="'+esc(d)+'"':'')+
        ' style="background:'+bg+';color:'+fg+';'+
        (BOLD.has(cell.color)?'font-weight:700;':'')+'">'+esc(cell.desc)+'</td>');
    });
    body.push('<td class="col-total" rowspan="2"><span class="total-pct" style="color:'+
      (total===null||total===undefined?'#888':(total>=0?'#9c3029':'#2f6a1c'))+'">'+
      fmt(total)+'</span><span class="total-meta">'+esc(c.entry_date)+' → '+esc(c.exit_date)+
      '<br>基准前收 '+esc(c.entry_prev_close)+'</span></td></tr>');
    body.push('<tr class="pct-row" data-key="'+esc(key)+'">');
    dates.forEach(d=>{
      const cell=c.days[d];
      if(!cell){body.push('<td class="cell pct blank"></td>');return;}
      const bg=HEX[cell.color]||'#FFFFFF', fg=FG[cell.color]||'#000000';
      const cls='cell pct'+(d===c.entry_date?' is-entry':'')+(d===c.exit_date?' is-exit':'');
      body.push('<td class="'+cls+'" style="background:'+bg+';color:'+fg+';'+
        (BOLD.has(cell.color)?'font-weight:700;':'')+'">'+fmt(cell.pct)+'</td>');
    });
    body.push('</tr>');
  });
  const st=wrap.scrollTop, sl=wrap.scrollLeft;
  wrap.innerHTML=head.join('')+body.join('')+'</tbody></table>';
  wrap.scrollTop=st; wrap.scrollLeft=sl;
  syncHScroll();
}

function hideTip(){document.getElementById('tip').style.display='none';}
function showTip(ev){
  const td=ev.target.closest('td.desc.has-reason');
  if(!td){hideTip();return;}
  const info=REASON[td.dataset.code+'|'+td.dataset.date]; if(!info)return;
  let h='<div class="tip-head">'+esc(info.date)+' · '+esc(info.name)+' ('+esc(info.code)+')</div>';
  if(info.reason) h+='<div class="tip-label">涨停原因（同花顺）</div><div class="tip-reason">'+esc(info.reason)+'</div>';
  if(info.hybk) h+='<div class="tip-label">行业板块（东财）：'+esc(info.hybk)+'</div>';
  const extra=[];
  if(info.lbc!==undefined&&info.lbc!==null) extra.push('连板 '+info.lbc);
  if(info.zbc!==undefined&&info.zbc!==null) extra.push('炸板 '+info.zbc);
  if(info.zttj_days!==undefined&&info.zttj_ct!==undefined) extra.push(info.zttj_days+'天'+info.zttj_ct+'板');
  if(info.zhangfu!==undefined&&info.zhangfu!==null) extra.push('涨幅 '+Number(info.zhangfu).toFixed(2)+'%');
  if(extra.length) h+='<div class="tip-label">'+esc(extra.join(' · '))+'</div>';
  const tip=document.getElementById('tip'); tip.innerHTML=h; tip.style.display='block';
  const x=Math.min(ev.clientX+12, innerWidth-tip.offsetWidth-10);
  const y=Math.min(ev.clientY+12, innerHeight-tip.offsetHeight-10);
  tip.style.left=Math.max(6,x)+'px'; tip.style.top=Math.max(6,y)+'px';
}

let KSTATE=null;
const MA_COLORS={5:'#e09a2b',10:'#357fb8',20:'#9b59b6'};
const K_NAMES={o:'一字涨停',y:'涨停',b:'曾涨停',u:'跌停',w:'曾跌停',p:'阳线',g:'阴线',h:'停牌'};

function fmtNum(v,digits){
  const d=digits===undefined?2:digits;
  return (v===null||v===undefined||Number.isNaN(Number(v)))?'--':Number(v).toFixed(d);
}
function hideKTip(){document.getElementById('khover').style.display='none';}
function klineGeom(canvas,n){
  const W=canvas.clientWidth||900, H=canvas.clientHeight||460;
  const padL=58, padR=16, padT=14, padB=26, volH=Math.round(H*0.24), gap=18;
  const plotW=W-padL-padR;
  const priceTop=padT, priceBot=H-padB-volH-gap;
  const volTop=priceBot+gap, volBot=H-padB;
  return {W,H,padL,padR,padT,padB,volH,gap,plotW,priceTop,priceBot,volTop,volBot,slot:plotW/Math.max(1,n)};
}
function openKline(code,poolId){
  if(!DATA) return;
  const s=DATA.stocks.find(x=>x.code===code);
  const c=s&&s.cycles.find(x=>x.pool_id===poolId);
  if(!s||!c) return;
  KSTATE={s,c,hover:-1};
  document.getElementById('ktitle').textContent=s.name+'（'+s.code+'） · 第'+c.pool_id+'期 K线';
  document.getElementById('kinfo').textContent='跟踪期 '+c.entry_date+' → '+c.exit_date+
    ' · 区间涨跌 '+fmt(c.final_cum_pct)+' · 基准前收 '+c.entry_prev_close+
    ' · 共 '+(c.bars||[]).length+' 根（含起始日前一交易日）';
  document.getElementById('klegend').innerHTML=
    Object.keys(K_NAMES).map(k=>'<span><span style="display:inline-block;width:10px;height:9px;'+
      'border:1px solid '+FG[k]+';border-radius:2px;vertical-align:middle;margin-right:4px;background:'+
      HEX[k]+'"></span>'+K_NAMES[k]+'</span>').join('')+
    '<span><i style="background:'+MA_COLORS[5]+'"></i>MA5</span>'+
    '<span><i style="background:'+MA_COLORS[10]+'"></i>MA10</span>'+
    '<span><i style="background:'+MA_COLORS[20]+'"></i>MA20</span>'+
    '<span><i style="background:#d98a2b"></i>入池日</span>'+
    '<span><i style="background:#5b8dbd"></i>出池日</span>'+
    '<span>成交量：红涨绿跌</span>';
  document.getElementById('kmodal').classList.add('open');
  hideKTip();
  requestAnimationFrame(drawKline);
}
function closeKline(){
  document.getElementById('kmodal').classList.remove('open');
  KSTATE=null; hideKTip();
}
function drawKline(){
  if(!KSTATE) return;
  const c=KSTATE.c, bars=c.bars||[];
  const canvas=document.getElementById('kcanvas');
  const g=klineGeom(canvas,bars.length);
  const dpr=window.devicePixelRatio||1;
  canvas.width=Math.round(g.W*dpr); canvas.height=Math.round(g.H*dpr);
  const ctx=canvas.getContext('2d');
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,g.W,g.H);
  if(!bars.length){
    ctx.fillStyle='#888'; ctx.font='13px sans-serif'; ctx.fillText('暂无K线数据',g.padL,g.H/2); return;
  }
  let lo=Infinity, hi=-Infinity, vmax=0;
  bars.forEach(b=>{
    [b[2],b[3],b[6],b[7],b[8]].forEach(v=>{
      if(v!==null&&v!==undefined&&!Number.isNaN(v)){lo=Math.min(lo,v);hi=Math.max(hi,v);}});
    if(b[5]) vmax=Math.max(vmax,b[5]);
  });
  if(!isFinite(lo)||!isFinite(hi)){lo=0;hi=1;}
  const padP=(hi-lo||1)*0.06; lo-=padP; hi+=padP;
  const px=i=>g.padL+(i+0.5)*g.slot;
  const py=v=>g.priceTop+(hi-v)/(hi-lo)*(g.priceBot-g.priceTop);
  const vy=v=>g.volBot-(vmax?v/vmax:0)*(g.volBot-g.volTop);
  const cw=Math.max(2, Math.min(11, g.slot*0.66));
  ctx.font='11px sans-serif'; ctx.textBaseline='middle';
  for(let k=0;k<=4;k++){
    const v=lo+(hi-lo)*k/4, y=py(v);
    ctx.strokeStyle='#eef2f6'; ctx.lineWidth=1;
    ctx.beginPath(); ctx.moveTo(g.padL,y); ctx.lineTo(g.W-g.padR,y); ctx.stroke();
    ctx.fillStyle='#7b8b9c'; ctx.textAlign='right';
    ctx.fillText(v.toFixed(2), g.padL-6, y);
  }
  ctx.textAlign='right'; ctx.fillStyle='#7b8b9c';
  ctx.fillText(vmax?('量 '+(vmax/10000).toFixed(1)+'万'):'量 --', g.padL-6, g.volTop+8);
  ctx.strokeStyle='#e6ecf2';
  ctx.beginPath(); ctx.moveTo(g.padL,g.volTop); ctx.lineTo(g.W-g.padR,g.volTop); ctx.stroke();
  const step=Math.max(1, Math.ceil(bars.length/8));
  const lastIdx=bars.length-1;
  ctx.textAlign='center'; ctx.fillStyle='#7b8b9c'; ctx.textBaseline='top';
  bars.forEach((b,i)=>{
    if(i===lastIdx || (i%step===0 && lastIdx-i>=Math.max(2,Math.floor(step*0.6)))){
      const tx=Math.min(Math.max(px(i), g.padL+18), g.W-g.padR-18);
      ctx.fillText(b[0].slice(5), tx, g.volBot+6);
    }
  });
  bars.forEach((b,i)=>{
    const up=b[4]>=b[1], v=b[5]||0;
    if(v>0){
      ctx.fillStyle=up?'rgba(211,58,44,.55)':'rgba(47,143,70,.55)';
      const y=vy(v);
      ctx.fillRect(px(i)-cw/2, y, cw, Math.max(1, g.volBot-y));
    }
  });
  bars.forEach((b,i)=>{
    const o=b[1],h=b[2],l=b[3],cl=b[4];
    if([o,h,l,cl].some(x=>x===null||x===undefined||Number.isNaN(x))) return;
    const cell=c.days[b[0]];
    const code=(cell&&cell.color&&cell.color!=='n')?cell.color:(cl>=o?'p':'g');
    const bg=HEX[code]||'#FFFFFF', fg=FG[code]||'#333333';
    const x=px(i);
    ctx.strokeStyle=fg; ctx.lineWidth=1.1;
    ctx.beginPath(); ctx.moveTo(x,py(h)); ctx.lineTo(x,py(l)); ctx.stroke();
    const yo=py(o), yc=py(cl);
    const top=Math.min(yo,yc), hgt=Math.max(2,Math.abs(yc-yo));
    ctx.fillStyle=bg; ctx.fillRect(x-cw/2, top, cw, hgt);
    if(cw>=4){
      ctx.strokeStyle=fg; ctx.lineWidth=1;
      ctx.strokeRect(x-cw/2+0.5, top+0.5, Math.max(1,cw-1), Math.max(1,hgt-1));
    }
  });
  [[5,6],[10,7],[20,8]].forEach(([n,idx])=>{
    ctx.strokeStyle=MA_COLORS[n]; ctx.lineWidth=1.4; ctx.beginPath();
    let started=false;
    bars.forEach((b,i)=>{
      const v=b[idx];
      if(v===null||v===undefined||Number.isNaN(v)) return;
      if(!started){ctx.moveTo(px(i),py(v));started=true;}else ctx.lineTo(px(i),py(v));
    });
    if(started) ctx.stroke();
  });
  if(bars[0][0]!==c.entry_date){
    ctx.save(); ctx.strokeStyle='#b8c5d3'; ctx.setLineDash([2,3]); ctx.lineWidth=1;
    ctx.beginPath(); ctx.moveTo(px(0),g.priceTop); ctx.lineTo(px(0),g.volBot); ctx.stroke();
    ctx.restore();
  }
  const mark=(date,color,label)=>{
    const i=bars.findIndex(b=>b[0]===date); if(i<0) return;
    const x=px(i);
    ctx.save(); ctx.strokeStyle=color; ctx.setLineDash([4,3]); ctx.lineWidth=1.2;
    ctx.beginPath(); ctx.moveTo(x,g.priceTop); ctx.lineTo(x,g.volBot); ctx.stroke();
    ctx.restore();
    ctx.fillStyle=color; ctx.font='bold 10px sans-serif'; ctx.textAlign='center'; ctx.textBaseline='top';
    ctx.fillText(label, Math.min(Math.max(x, g.padL+12), g.W-g.padR-12), g.priceTop+1);
  };
  mark(c.entry_date,'#d98a2b','入池');
  mark(c.exit_date,'#5b8dbd','出池');
  if(KSTATE.hover>=0 && KSTATE.hover<bars.length){
    const x=px(KSTATE.hover);
    ctx.save(); ctx.strokeStyle='rgba(60,80,100,.55)'; ctx.setLineDash([3,3]); ctx.lineWidth=1;
    ctx.beginPath(); ctx.moveTo(x,g.priceTop); ctx.lineTo(x,g.volBot); ctx.stroke();
    ctx.restore();
  }
}
function klineHover(ev){
  if(!KSTATE) return;
  const canvas=document.getElementById('kcanvas');
  const bars=KSTATE.c.bars||[];
  const g=klineGeom(canvas,bars.length);
  const rect=canvas.getBoundingClientRect();
  const idx=Math.floor((ev.clientX-rect.left-g.padL)/g.slot);
  if(idx<0||idx>=bars.length){KSTATE.hover=-1;hideKTip();drawKline();return;}
  KSTATE.hover=idx;
  const b=bars[idx], cell=KSTATE.c.days[b[0]];
  const pct=b[9];
  const lines=[
    '<b>'+esc(b[0])+'</b>'+(idx===0&&b[0]!==KSTATE.c.entry_date?'（跟踪起始日前一交易日）':''),
    '开 '+fmtNum(b[1])+'　高 '+fmtNum(b[2])+'　低 '+fmtNum(b[3])+'　收 '+fmtNum(b[4]),
    '涨跌 '+((pct===null||pct===undefined)?'--':((pct>0?'+':'')+fmtNum(pct)+'%'))+
      '　量 '+((b[5]===null||b[5]===undefined)?'--':(b[5]/10000).toFixed(1)+'万'),
    'MA5 '+fmtNum(b[6])+'　MA10 '+fmtNum(b[7])+'　MA20 '+fmtNum(b[8])
  ];
  if(cell&&cell.desc) lines.push('形态：'+esc(cell.desc).split(String.fromCharCode(10)).join(' / '));
  const tip=document.getElementById('khover');
  tip.innerHTML=lines.join('<br>'); tip.style.display='block';
  const w=tip.offsetWidth, h=tip.offsetHeight;
  let tx=ev.clientX+14, ty=ev.clientY+14;
  if(tx+w>innerWidth-8) tx=ev.clientX-w-14;
  if(ty+h>innerHeight-8) ty=ev.clientY-h-14;
  tip.style.left=Math.max(6,tx)+'px'; tip.style.top=Math.max(6,ty)+'px';
  drawKline();
}

const ORDER_KEY='longtutu_custom_order_v1';
let CUSTOM_ORDER=[];
let DRAG=null, suppressClick=false;

function cycleKey(s,c){return s.code+'|'+c.pool_id;}
function loadOrder(){
  CUSTOM_ORDER=[];
  try{
    const raw=localStorage.getItem(ORDER_KEY);
    if(raw){const arr=JSON.parse(raw);if(Array.isArray(arr)) CUSTOM_ORDER=arr.filter(x=>typeof x==='string');}
  }catch(e){CUSTOM_ORDER=[];}
}
function saveOrder(){
  try{localStorage.setItem(ORDER_KEY,JSON.stringify(CUSTOM_ORDER));}catch(e){}
}
function ensureFullOrder(){
  const all=[];
  DATA.stocks.forEach(s=>s.cycles.forEach(c=>all.push({s,c,key:cycleKey(s,c)})));
  const rank={}; CUSTOM_ORDER.forEach((k,i)=>{rank[k]=i;});
  const defSort=(a,b)=>a.c.entry_date.localeCompare(b.c.entry_date) ||
    a.s.code.localeCompare(b.s.code) || (a.c.pool_id-b.c.pool_id);
  all.sort((a,b)=>{
    const ra=rank[a.key], rb=rank[b.key];
    if(ra!==undefined && rb!==undefined) return ra-rb;
    if(ra!==undefined) return -1;
    if(rb!==undefined) return 1;
    return defSort(a,b);
  });
  CUSTOM_ORDER=all.map(x=>x.key);
}
function applyDragOrder(dragKey,targetKey,after){
  if(!dragKey||!targetKey||dragKey===targetKey) return false;
  ensureFullOrder();
  const from=CUSTOM_ORDER.indexOf(dragKey);
  if(from<0) return false;
  CUSTOM_ORDER.splice(from,1);
  let to=CUSTOM_ORDER.indexOf(targetKey);
  if(to<0){CUSTOM_ORDER.push(dragKey);}
  else{if(after) to+=1; CUSTOM_ORDER.splice(to,0,dragKey);}
  saveOrder();
  return true;
}

function dragRows(){return Array.from(document.querySelectorAll('#wrap tr.desc-row[data-key]'));}
function findDropTarget(clientY, dragKey){
  let best=null, bestDist=Infinity;
  dragRows().forEach(tr=>{
    if(tr.dataset.key===dragKey) return;
    const pct=tr.nextElementSibling;
    const top=tr.getBoundingClientRect().top;
    const bottom=(pct&&pct.classList.contains('pct-row'))?pct.getBoundingClientRect().bottom:tr.getBoundingClientRect().bottom;
    const mid=(top+bottom)/2;
    const dist=Math.abs(clientY-mid);
    if(dist<bestDist){bestDist=dist;best={tr,pct,key:tr.dataset.key,top,bottom,mid,after:clientY>mid};}
  });
  return best;
}
function updateDropTarget(){
  if(!DRAG||!DRAG.dragging) return;
  const wrap=document.getElementById('wrap');
  const target=findDropTarget(DRAG.lastY, DRAG.key);
  DRAG.target=target;
  const ind=document.getElementById('kdrop');
  if(!target){ind.style.display='none';return;}
  const wr=wrap.getBoundingClientRect();
  const y=target.after?target.bottom+1:target.top-2;
  ind.style.display='block';
  ind.style.left=Math.max(4,wr.left+4)+'px';
  ind.style.width=Math.max(20,wr.width-8)+'px';
  ind.style.top=Math.max(0,Math.min(innerHeight-3,y))+'px';
  ind.style.bottom='auto';
}
function startDragVisual(){
  DRAG.dragging=true;
  DRAG.rows=dragRows().filter(tr=>tr.dataset.key===DRAG.key || tr.dataset.key===undefined);
  // 标记该期两行（data-key 相同的 desc/pct 行）
  document.querySelectorAll('#wrap tr[data-key]').forEach(tr=>{
    if(tr.dataset.key===DRAG.key) tr.classList.add('dragging');
  });
  const ghost=document.getElementById('kdrag');
  ghost.textContent=DRAG.name;
  ghost.style.display='block';
  document.body.style.userSelect='none';
  requestAnimationFrame(dragScrollLoop);
}
function endDragVisual(){
  document.querySelectorAll('#wrap tr.dragging').forEach(tr=>tr.classList.remove('dragging'));
  document.getElementById('kdrop').style.display='none';
  document.getElementById('kdrag').style.display='none';
  document.body.style.userSelect='';
  DRAG=null;
}
function dragScrollLoop(){
  if(!DRAG||!DRAG.dragging) return;
  const wrap=document.getElementById('wrap');
  const wr=wrap.getBoundingClientRect();
  let d=0;
  if(DRAG.lastY<wr.top+46) d=-Math.min(20,(wr.top+46-DRAG.lastY)/3);
  else if(DRAG.lastY>wr.bottom-46) d=Math.min(20,(DRAG.lastY-(wr.bottom-46))/3);
  if(d!==0){
    const before=wrap.scrollTop; wrap.scrollTop+=d;
    if(wrap.scrollTop!==before) updateDropTarget();
  }
  requestAnimationFrame(dragScrollLoop);
}
function onNameMouseDown(e){
  if(e.button!==0) return;
  if(e.target.closest('.tag-btn')) return;
  const td=e.target.closest('td.col-name.clickable');
  if(!td) return;
  const tr=td.closest('tr.desc-row');
  if(!tr) return;
  const s=DATA&&DATA.stocks.find(x=>x.code===td.dataset.code);
  const c=s&&s.cycles.find(x=>x.pool_id===Number(td.dataset.pool));
  DRAG={
    key:tr.dataset.key, name:s?(s.name+(s.cycles.length>1?' 第'+c.pool_id+'期':'')):td.dataset.code,
    startY:e.clientY, startX:e.clientX, lastY:e.clientY, dragging:false,
    target:null, rows:[]
  };
  e.preventDefault();
}
function onDocMouseMove(e){
  if(!DRAG) return;
  DRAG.lastY=e.clientY;
  if(!DRAG.dragging){
    if(Math.abs(e.clientY-DRAG.startY)<5 && Math.abs(e.clientX-DRAG.startX)<5) return;
    startDragVisual();
  }
  const ghost=document.getElementById('kdrag');
  ghost.style.left=(e.clientX+12)+'px';
  ghost.style.top=(e.clientY+10)+'px';
  updateDropTarget();
}
function onDocMouseUp(e){
  if(!DRAG) return;
  const wasDragging=DRAG.dragging, target=DRAG.target, key=DRAG.key;
  if(wasDragging){
    suppressClick=true;
    setTimeout(()=>{suppressClick=false;},0);
    if(target && target.key!==key && applyDragOrder(key,target.key,target.after)){
      endDragVisual();
      render();
    }else{
      endDragVisual();
    }
  }else{
    endDragVisual();
  }
}

const PRESET_TAGS=['先于','补涨','切换','跟风','套利'];
const TAGS_KEY='longtutu_cycle_tags_v1';
const CUSTOM_TAGS_KEY='longtutu_custom_tags_v1';
const TAG_FILTER_KEY='longtutu_tag_filter_v1';
const NAME_FILTER_KEY='longtutu_name_filter_v1';
let TAGS={}, CUSTOM_TAGS=[], TAG_FILTER=[], TAG_PICK_KEY=null;

function tagClass(t){
  return ({'先于':'tag-pre','补涨':'tag-add','切换':'tag-switch','跟风':'tag-follow','套利':'tag-arb'})[t]||'tag-custom';
}
function loadTagState(){
  try{const v=JSON.parse(localStorage.getItem(TAGS_KEY)||'{}'); TAGS=(v&&typeof v==='object'&&!Array.isArray(v))?v:{};}catch(e){TAGS={};}
  try{const v=JSON.parse(localStorage.getItem(CUSTOM_TAGS_KEY)||'[]'); CUSTOM_TAGS=Array.isArray(v)?v.filter(x=>typeof x==='string'&&x):[];}catch(e){CUSTOM_TAGS=[];}
  try{const v=JSON.parse(localStorage.getItem(TAG_FILTER_KEY)||'[]'); TAG_FILTER=Array.isArray(v)?v.filter(x=>typeof x==='string'&&x):[];}catch(e){TAG_FILTER=[];}
  try{const nf=localStorage.getItem(NAME_FILTER_KEY)||''; const inp=document.getElementById('filter'); if(inp) inp.value=nf;}catch(e){}
}
function saveTags(){try{localStorage.setItem(TAGS_KEY,JSON.stringify(TAGS));}catch(e){}}
function saveCustomTags(){try{localStorage.setItem(CUSTOM_TAGS_KEY,JSON.stringify(CUSTOM_TAGS));}catch(e){}}
function saveTagFilter(){try{localStorage.setItem(TAG_FILTER_KEY,JSON.stringify(TAG_FILTER));}catch(e){}}
function allTagOptions(){
  const out=PRESET_TAGS.slice();
  CUSTOM_TAGS.forEach(t=>{if(!out.includes(t)) out.push(t);});
  return out;
}
function placeTagPop(pop,anchor){
  pop.style.display='block';
  const r=anchor.getBoundingClientRect();
  const w=pop.offsetWidth, h=pop.offsetHeight;
  let left=r.left, top=r.bottom+4;
  if(left+w>innerWidth-8) left=innerWidth-w-8;
  if(top+h>innerHeight-8) top=Math.max(6,r.top-h-4);
  pop.style.left=Math.max(6,left)+'px'; pop.style.top=Math.max(6,top)+'px';
}
function closeTagPick(){
  const el=document.getElementById('tagpick-pop'); if(el) el.style.display='none';
  TAG_PICK_KEY=null;
}
function closeTagPops(){
  ['tagfilter-pop','tagpick-pop'].forEach(id=>{const el=document.getElementById(id); if(el) el.style.display='none';});
  TAG_PICK_KEY=null;
}
function openTagFilter(anchor){
  const pop=document.getElementById('tagfilter-pop');
  if(pop.style.display==='block'){pop.style.display='none'; return;}
  closeTagPick();
  pop.innerHTML='<div class="tagpop-title">按标签筛选（可多选）</div>'+
    allTagOptions().map(t=>'<label class="tagopt"><input type="checkbox" data-tag="'+esc(t)+'"'+
      (TAG_FILTER.includes(t)?' checked':'')+'> '+esc(t)+'</label>').join('')+
    '<div class="tagpop-tip">未筛选时自动隐藏「跟风」；勾选后按任一匹配显示</div>'+
    '<div class="tagpop-actions"><button id="tagfilter-clear">清空筛选</button></div>';
  placeTagPop(pop,anchor);
}
function openTagPick(anchor){
  closeTagPops();
  const code=anchor.dataset.code, pid=Number(anchor.dataset.pool), key=code+'|'+pid;
  TAG_PICK_KEY=key;
  const stock=DATA&&DATA.stocks.find(x=>x.code===code);
  const cur=TAGS[key]||'';
  const pop=document.getElementById('tagpick-pop');
  pop.innerHTML='<div class="tagpick-head">'+esc(stock?stock.name:code)+'（'+esc(code)+'）'+
    (stock&&stock.cycles.length>1?' · 第'+pid+'期':'')+'</div>'+
    '<div class="tagpick-opts">'+allTagOptions().map(t=>'<button class="tagopt-btn'+
      (t===cur?' selected':'')+'" data-tag="'+esc(t)+'">'+esc(t)+'</button>').join('')+'</div>'+
    '<div class="tagpick-custom"><input id="tagpick-custom" maxlength="10" placeholder="自定义标签（最多10字）"><button id="tagpick-add">添加</button></div>'+
    '<div class="tagpick-foot"><button id="tagpick-clear"'+(cur?'':' disabled')+'>清除标签</button><button id="tagpick-cancel">取消</button></div>';
  placeTagPop(pop,anchor);
}
function setCycleTag(key,tag){
  if(!key) return;
  if(tag) TAGS[key]=tag; else delete TAGS[key];
  saveTags(); closeTagPick(); render();
}
function addCustomTag(raw){
  const t=String(raw||'').trim().slice(0,10);
  if(!t) return '';
  if(!PRESET_TAGS.includes(t)&&!CUSTOM_TAGS.includes(t)){CUSTOM_TAGS.push(t); saveCustomTags();}
  return t;
}

function renderChangelog(){
  const verEl=document.getElementById('cl-ver');
  if(verEl) verEl.textContent=DASHBOARD_VERSION;
  const cur=document.getElementById('clcur');
  if(cur) cur.textContent='当前版本 '+DASHBOARD_VERSION+' · 最新功能在最上方';
  const body=document.getElementById('clbody');
  if(!body) return;
  body.innerHTML=CHANGELOG.slice().reverse().map(e=>{
    const steps=e.steps||e.ops||[];
    return '<div class="cl-item"><div class="cl-item-head"><span class="cl-version">'+esc(e.version||'')+
      '</span>'+(e.type?'<span class="cl-type">'+esc(e.type)+'</span>':'')+
      '<span class="cl-title">'+esc(e.title||'')+'</span></div>'+
      (e.desc?'<div class="cl-desc">'+esc(e.desc)+'</div>':'')+
      (steps.length?'<div class="cl-sub">操作步骤</div><ol class="cl-ops">'+
      steps.map(op=>'<li>'+esc(op)+'</li>').join('')+'</ol>':'')+'</div>';
  }).join('');
}
function openChangelog(){renderChangelog();document.getElementById('clmodal').classList.add('open');}
function closeChangelog(){document.getElementById('clmodal').classList.remove('open');}
function setServerMeta(t){
  const el=document.getElementById('server-meta');
  if(el) el.textContent=t||'';
}
function showUpdOverlay(st){
  const mask=document.getElementById('upd-mask');
  if(!mask) return;
  if(st&&st.updating){
    mask.classList.add('open');
    const pct=Math.max(0,Math.min(100,Number(st.percent)||0));
    document.getElementById('upd-fill').style.width=pct+'%';
    document.getElementById('upd-stage').textContent='['+pct.toFixed(0)+'%] '+(st.stage||'更新中');
    document.getElementById('upd-msg').textContent=st.message||'';
    document.getElementById('upd-close').style.display='none';
  }else if(st&&st.error){
    mask.classList.add('open');
    document.getElementById('upd-fill').style.width='100%';
    document.getElementById('upd-stage').textContent='更新失败';
    document.getElementById('upd-msg').textContent=st.error;
    document.getElementById('upd-close').style.display='inline-block';
  }else{
    mask.classList.remove('open');
  }
}
function updateServerMetaFromStatus(st){
  if(!SERVER_MODE){
    const cut=effectiveCutoff();
    setServerMeta('离线模式：按当前时间显示截至 '+(cut||'-')+' 的数据');
    return;
  }
  if(!st) return;
  const cut=st.cutoff_date||effectiveCutoff()||'-';
  if(st.updating){
    setServerMeta('更新中 '+Math.round(Number(st.percent)||0)+'% · '+(st.stage||''));
  }else if(st.error){
    setServerMeta('更新异常：'+String(st.error).slice(0,80));
  }else{
    setServerMeta('可见截至 '+cut+' · 本地数据至 '+(st.data_end||'-')+
      ' · 每日16:00自动更新'+(st.last_updated?' · 上次更新 '+st.last_updated.slice(5,16):''));
  }
}
function schedulePoll(ms){
  if(POLL_TIMER) clearTimeout(POLL_TIMER);
  POLL_TIMER=setTimeout(pollServer,ms);
}
function triggerServerUpdate(){
  if(!SERVER_MODE) return;
  fetch('/api/update',{method:'POST'}).then(()=>schedulePoll(300)).catch(()=>{});
}
function reloadDataFromServer(){
  fetch('./__JSON__?t='+Date.now())
   .then(r=>{if(!r.ok) throw new Error('HTTP '+r.status);return r.json();})
   .then(d=>{
     const oldStart=document.getElementById('start-date').value;
     initData(d);
     const sd=document.getElementById('start-date');
     if(oldStart && d.meta.dates.includes(oldStart) && (!sd.max || oldStart<=sd.max)){
       sd.value=oldStart; render();
     }
   }).catch(()=>{location.reload();});
}
function pollServer(){
  if(!SERVER_MODE) return;
  fetch('/api/status',{cache:'no-store'})
   .then(r=>{if(!r.ok) throw new Error('HTTP '+r.status);return r.json();})
   .then(st=>{
     SERVER_STATUS=st;
     if(LOADED_VERSION===null && st.data_version) LOADED_VERSION=st.data_version;
     const newCut=st.cutoff_date||null;
     if(newCut && newCut!==CUTOFF_DATE){
       CUTOFF_DATE=newCut;
       if(DATA){constrainStartDate(); render();}
     }
     updateServerMetaFromStatus(st);
     showUpdOverlay(st);
     if(!st.updating && LOADED_VERSION && st.data_version && st.data_version!==LOADED_VERSION){
       LOADED_VERSION=st.data_version;
       reloadDataFromServer();
     }
     if(!st.updating && !st.error && st.cutoff_date && st.data_end && st.cutoff_date>st.data_end){
       triggerServerUpdate();
     }
     schedulePoll(st.updating?800:15000);
   }).catch(()=>{schedulePoll(30000);});
}

function initData(d){
  DATA=d; REASON={};
  d.stocks.forEach(s=>s.cycles.forEach(c=>Object.keys(c.days).forEach(dt=>{
    const cell=c.days[dt];
    if(cell.reason) REASON[s.code+'|'+dt]=Object.assign({date:dt,name:s.name,code:s.code},cell.reason);
  })));
  const sd=document.getElementById('start-date');
  sd.min=d.meta.dates[0]; sd.max=d.meta.dates[d.meta.dates.length-1];
  sd.value=d.meta.dates[Math.max(0,d.meta.dates.length-30)];  // 默认最新日前共30个交易日
  constrainStartDate();
  document.getElementById('meta').textContent=
    '区间 '+d.meta.data_start+' ~ '+d.meta.data_end+' · '+d.meta.stock_count+' 只股票 · '+
    d.meta.cycle_count+' 个跟踪周期 · 涨停归因 '+d.meta.reason_hits+' 处 · 生成于 '+d.meta.generated_at;
  render();
}

loadOrder();
loadTagState();
if(INLINE_DATA){
  initData(INLINE_DATA);
}else{
  fetch('./__JSON__').then(r=>{if(!r.ok)throw new Error('HTTP '+r.status);return r.json();})
   .then(initData).catch(err=>{
     document.getElementById('msg').innerHTML='加载 __JSON__ 失败：'+esc(err.message)+
       '<br>本页面需与 JSON 同目录并通过本地 HTTP 服务打开，例如：<code>python3 -m http.server 8080</code>'+
       '<br>或直接双击打开单文件版 __STANDALONE__';
   });
}

function setStartDate(v){document.getElementById('start-date').value=v;hideTip();render();}
document.getElementById('start-date').addEventListener('change',e=>setStartDate(e.target.value));
document.querySelectorAll('.date-range button[data-range]').forEach(b=>b.addEventListener('click',()=>{
  if(!DATA)return;
  const cut=effectiveCutoff();
  const ds=DATA.meta.dates.filter(d=>!cut||d<=cut), latest=ds[ds.length-1];
  let v;
  if(b.dataset.range==='30') v=ds[Math.max(0,ds.length-30)];
  else if(b.dataset.range==='month') v=latest.slice(0,7)+'-01';
  else v=ds[0];
  setStartDate(v);
}));
document.getElementById('filter').addEventListener('input',e=>{
  try{localStorage.setItem(NAME_FILTER_KEY,e.target.value||'');}catch(err){}
  if(DATA) render();
});
document.getElementById('zoom').addEventListener('input',e=>setZoom(Number(e.target.value)));
document.getElementById('zoom-in').addEventListener('click',()=>setZoom(Number(document.getElementById('zoom').value)+15));
document.getElementById('zoom-out').addEventListener('click',()=>setZoom(Number(document.getElementById('zoom').value)-15));
document.getElementById('zoom-reset').addEventListener('click',()=>setZoom(100));
document.getElementById('wrap').addEventListener('scroll',()=>{
  const wrap=document.getElementById('wrap'), hs=document.getElementById('hscroll');
  if(hs.scrollLeft!==wrap.scrollLeft) hs.scrollLeft=wrap.scrollLeft;
  closeTagPops();
});
document.getElementById('hscroll').addEventListener('scroll',()=>{
  const wrap=document.getElementById('wrap'), hs=document.getElementById('hscroll');
  if(wrap.scrollLeft!==hs.scrollLeft) wrap.scrollLeft=hs.scrollLeft;
});
document.getElementById('wrap').addEventListener('click',e=>{
  if(suppressClick){suppressClick=false; return;}
  const tfBtn=e.target.closest('#tag-filter-btn');
  if(tfBtn){openTagFilter(tfBtn); return;}
  const tagBtn=e.target.closest('.tag-btn');
  if(tagBtn){openTagPick(tagBtn); return;}
  const td=e.target.closest('td.col-name.clickable');
  if(td){openKline(td.dataset.code, Number(td.dataset.pool)); return;}
  showTip(e);
});
document.getElementById('tagfilter-pop').addEventListener('change',e=>{
  const cb=e.target.closest('input[data-tag]'); if(!cb) return;
  const t=cb.dataset.tag;
  if(cb.checked){if(!TAG_FILTER.includes(t)) TAG_FILTER.push(t);}
  else{TAG_FILTER=TAG_FILTER.filter(x=>x!==t);}
  saveTagFilter(); render();
});
document.getElementById('tagfilter-pop').addEventListener('click',e=>{
  if(e.target.id!=='tagfilter-clear') return;
  TAG_FILTER=[]; saveTagFilter();
  document.querySelectorAll('#tagfilter-pop input[data-tag]').forEach(c=>{c.checked=false;});
  render();
});
document.getElementById('tagpick-pop').addEventListener('click',e=>{
  if(!TAG_PICK_KEY) return;
  const b=e.target.closest('button[data-tag]');
  if(b){setCycleTag(TAG_PICK_KEY,b.dataset.tag); return;}
  if(e.target.id==='tagpick-clear'){setCycleTag(TAG_PICK_KEY,''); return;}
  if(e.target.id==='tagpick-cancel'){closeTagPick(); return;}
  if(e.target.id==='tagpick-add'){
    const inp=document.getElementById('tagpick-custom');
    const t=addCustomTag(inp?inp.value:'');
    if(t) setCycleTag(TAG_PICK_KEY,t);
    return;
  }
});
document.getElementById('tagpick-pop').addEventListener('keydown',e=>{
  if(e.key==='Enter'&&e.target.closest('#tagpick-custom')&&TAG_PICK_KEY){
    const t=addCustomTag(e.target.value);
    if(t) setCycleTag(TAG_PICK_KEY,t);
  }
});
document.addEventListener('mousedown',e=>{
  const fp=document.getElementById('tagfilter-pop');
  if(fp&&fp.style.display==='block'&&!e.target.closest('#tagfilter-pop')&&!e.target.closest('#tag-filter-btn')) fp.style.display='none';
  const pp=document.getElementById('tagpick-pop');
  if(pp&&pp.style.display==='block'&&!e.target.closest('#tagpick-pop')&&!e.target.closest('.tag-btn')) closeTagPick();
});
document.addEventListener('mousedown',onNameMouseDown);
document.addEventListener('mousemove',onDocMouseMove);
document.addEventListener('mouseup',onDocMouseUp);
document.getElementById('order-reset').addEventListener('click',()=>{
  if(!DATA) return;
  CUSTOM_ORDER=[];
  try{localStorage.removeItem(ORDER_KEY);}catch(e){}
  render();
});
document.getElementById('kclose').addEventListener('click',closeKline);
document.getElementById('kmodal').addEventListener('mousedown',e=>{if(e.target.id==='kmodal')closeKline();});
document.getElementById('kcanvas').addEventListener('mousemove',klineHover);
document.getElementById('kcanvas').addEventListener('mouseleave',()=>{
  if(KSTATE){KSTATE.hover=-1;} hideKTip(); drawKline();
});
document.addEventListener('click',e=>{if(!e.target.closest('td.desc.has-reason'))hideTip();});
document.addEventListener('keydown',e=>{if(e.key==='Escape'){hideTip();if(KSTATE)closeKline();closeChangelog();closeTagPops();}});
document.getElementById('wrap').addEventListener('scroll',hideTip);
window.addEventListener('resize',()=>{hideTip();closeTagPops();if(KSTATE)drawKline();});
setZoom(100);
renderChangelog();
document.getElementById('changelog-btn').addEventListener('click',openChangelog);
document.getElementById('clclose').addEventListener('click',closeChangelog);
document.getElementById('clmodal').addEventListener('mousedown',e=>{if(e.target.id==='clmodal')closeChangelog();});
if(SERVER_MODE){
  const btn=document.getElementById('check-update');
  if(btn){btn.style.display='inline-block'; btn.addEventListener('click',triggerServerUpdate);}
  const closeBtn=document.getElementById('upd-close');
  if(closeBtn) closeBtn.addEventListener('click',()=>document.getElementById('upd-mask').classList.remove('open'));
  pollServer();
}else{
  updateServerMetaFromStatus(null);
}
</script>
</body>
</html>
"""


def build_html(payload: dict, json_name: str, inline_data: str = "null",
               standalone_name: str = "") -> str:
    meta = payload["meta"]
    title = f"{meta['data_start']}_{meta['data_end']}"
    changelog_json = (json.dumps(CHANGELOG, ensure_ascii=False, separators=(",", ":"))
                      .replace("</", "<\\/"))
    return (HTML_TEMPLATE
            .replace("__TITLE__", html.escape(title))
            .replace("__JSON__", html.escape(json_name))
            .replace("__STANDALONE__", html.escape(standalone_name))
            .replace("__HEX__", json.dumps(meta["color"]["HEX"], ensure_ascii=False))
            .replace("__FG__", json.dumps(meta["color"]["FG"], ensure_ascii=False))
            .replace("__BOLD__", json.dumps(meta["color"]["BOLD"], ensure_ascii=False))
            .replace("__VERSION__", json.dumps(DASHBOARD_VERSION, ensure_ascii=False))
            .replace("__CHANGELOG__", changelog_json)
            .replace("__INLINE_DATA__", inline_data))


def build_standalone_html(payload: dict, json_name: str, standalone_name: str) -> str:
    inline = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    inline = (inline.replace("</", "<\\/")
                    .replace("\u2028", "\\u2028")
                    .replace("\u2029", "\\u2029"))
    return build_html(payload, json_name, inline_data=inline, standalone_name=standalone_name)


def main() -> None:
    args = parse_args()
    payload = build_payload(args)
    out_dir: Path = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_name = f"{args.stem}.json"
    html_name = f"{args.stem}.html"
    standalone_name = f"{args.stem}_standalone.html"
    (out_dir / json_name).write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (out_dir / html_name).write_text(
        build_html(payload, json_name, standalone_name=standalone_name), encoding="utf-8")
    (out_dir / standalone_name).write_text(
        build_standalone_html(payload, json_name, standalone_name), encoding="utf-8")
    print(f"输出目录：{out_dir}")
    print(f"  HTML：{out_dir / html_name}")
    print(f"  JSON：{out_dir / json_name}")
    print(f"  单文件版：{out_dir / standalone_name}（双击即可打开）")
    print(f"  区间 {payload['meta']['data_start']} ~ {payload['meta']['data_end']}，"
          f"交易日 {len(payload['meta']['dates'])}，"
          f"股票 {payload['meta']['stock_count']} 只，跟踪周期 {payload['meta']['cycle_count']} 个，"
          f"涨停归因 {payload['meta']['reason_hits']} 处")


if __name__ == "__main__":
    main()
