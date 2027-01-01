#!/usr/bin/env python3
"""生成独立跟踪池看板（单文件 HTML，数据内联，双击即可打开）。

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
    from .build_index import PROJECT_ROOT, limit_prices, load_daily, locate_input
    from .master_store import read_master
    from .build_cycles import add_flag_columns
    from .kline_color import HEX, FG, BOLD, color_of
    from .kline_desc import describe
    from .build_sentiment import (build_sentiment, write_sentiment_js, load_names,
                                  build_mini_klines, write_kline_chunks,
                                  build_index_klines, write_index_kline_js)
except ImportError:
    from build_index import PROJECT_ROOT, limit_prices, load_daily, locate_input
    from master_store import read_master
    from build_cycles import add_flag_columns
    from kline_color import HEX, FG, BOLD, color_of
    from kline_desc import describe
    from build_sentiment import (build_sentiment, write_sentiment_js, load_names,
                                 build_mini_klines, write_kline_chunks,
                                 build_index_klines, write_index_kline_js)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "dashboard"
DEFAULT_TRACKING_ROOT = PROJECT_ROOT / "data" / "tracking_pool"
DEFAULT_REASONS_DIR = PROJECT_ROOT / "data" / "limit_reasons"
DEFAULT_START_DATE = "2026-12-01"
RECORD_FILE_NAME = "操作记录.json"
RECORD_DESCRIPTION = ("龙图腾看板操作记录：保存排序、标签、自定义标签、标签筛选、名称搜索词、"
                      "起止日期、多期合并与勾选合并方案、延伸范围、叠加K线勾选与纵轴口径、缩放等当前状态"
                      "及最近操作历史；关联记录文件后由看板自动写回，也可导出/导入；生成/更新看板时自动读取。")
RECORD_HISTORY_LIMIT = 300


def default_record_state() -> dict:
    return {"order": [], "tags": {}, "custom_tags": [], "tag_filter": [],
            "name_filter": "", "start_date": None, "end_date": None,
            "data_end": None, "merged": [], "merge_plans": {},
            "range_ext": {}, "selected_stocks": [],
            "overlay_mode": "norm", "zoom": 100, "hide_st": False}


def normalize_record_state(state) -> dict:
    out = default_record_state()
    if not isinstance(state, dict):
        return out
    order = state.get("order")
    if isinstance(order, list):
        out["order"] = [x for x in order if isinstance(x, str)]
    tags = state.get("tags")
    if isinstance(tags, dict):
        for k, v in tags.items():
            if isinstance(k, str) and isinstance(v, str) and v:
                out["tags"][k] = v[:10]
    for key in ("custom_tags", "tag_filter"):
        val = state.get(key)
        if isinstance(val, list):
            out[key] = [x for x in val if isinstance(x, str)]
    if isinstance(state.get("name_filter"), str):
        out["name_filter"] = state["name_filter"]
    if isinstance(state.get("start_date"), str) and state["start_date"]:
        out["start_date"] = state["start_date"]
    if isinstance(state.get("end_date"), str) and state["end_date"]:
        out["end_date"] = state["end_date"]
    if isinstance(state.get("data_end"), str) and state["data_end"]:
        out["data_end"] = state["data_end"]
    merged = state.get("merged")
    if isinstance(merged, list):
        out["merged"] = []
        for code in merged:
            if isinstance(code, str) and code and code not in out["merged"]:
                out["merged"].append(code)
    plans = state.get("merge_plans")
    if isinstance(plans, dict):
        for code, plan in plans.items():
            if not isinstance(code, str) or not code or not isinstance(plan, dict):
                continue
            raw_ids = plan.get("ids")
            if not isinstance(raw_ids, list):
                continue
            ids = sorted({x for x in raw_ids
                          if isinstance(x, int) and not isinstance(x, bool) and x > 0})
            if len(ids) >= 2:
                out["merge_plans"][code] = {"ids": ids, "gap": "fill"}
    selected = state.get("selected_stocks")
    if isinstance(selected, list):
        for key in selected:
            if isinstance(key, str) and key and key not in out["selected_stocks"]:
                out["selected_stocks"].append(key)
    if state.get("overlay_mode") == "price":
        out["overlay_mode"] = "price"
    out["hide_st"] = bool(state.get("hide_st"))
    ext = state.get("range_ext")
    if isinstance(ext, dict):
        for key, val in ext.items():
            if not isinstance(key, str) or not isinstance(val, dict):
                continue
            item = {}
            for side in ("start", "end"):
                d = val.get(side)
                if isinstance(d, str) and d:
                    item[side] = d
            if item:
                out["range_ext"][key] = item
    try:
        z = float(state.get("zoom", 100))
        if z > 0:
            out["zoom"] = max(70, min(220, int(round(z / 5) * 5)))
    except (TypeError, ValueError):
        pass
    return out


def state_from_history(history: list) -> dict:
    """把旧版 v1 操作历史重放成当前状态，兼容旧记录文件。"""
    st = default_record_state()
    for op in history:
        if not isinstance(op, dict):
            continue
        t = op.get("type")
        if t in ("order_move", "order_set"):
            order = op.get("order")
            if isinstance(order, list):
                st["order"] = [x for x in order if isinstance(x, str)]
        elif t == "order_reset":
            st["order"] = []
        elif t == "tag_set":
            key = op.get("key")
            if isinstance(key, str):
                tag = op.get("tag")
                if isinstance(tag, str) and tag:
                    st["tags"][key] = tag[:10]
                else:
                    st["tags"].pop(key, None)
        elif t == "tag_clear":
            key = op.get("key")
            if isinstance(key, str):
                st["tags"].pop(key, None)
        elif t == "custom_tag_add":
            tag = op.get("tag")
            if isinstance(tag, str) and tag and tag not in st["custom_tags"]:
                st["custom_tags"].append(tag)
        elif t == "tag_filter_set":
            tags = op.get("tags")
            if isinstance(tags, list):
                st["tag_filter"] = [x for x in tags if isinstance(x, str)]
        elif t == "name_filter_set":
            val = op.get("value")
            st["name_filter"] = val if isinstance(val, str) else ""
        elif t == "start_date_set":
            val = op.get("value")
            if isinstance(val, str) and val:
                st["start_date"] = val
        elif t == "end_date_set":
            val = op.get("value")
            if isinstance(val, str) and val:
                st["end_date"] = val
        elif t == "merge_set":
            code = op.get("code")
            if isinstance(code, str) and code:
                st["merge_plans"].pop(code, None)
                if op.get("merged") and code not in st["merged"]:
                    st["merged"].append(code)
                elif not op.get("merged") and code in st["merged"]:
                    st["merged"] = [x for x in st["merged"] if x != code]
        elif t == "merge_plan_set":
            code = op.get("code")
            if isinstance(code, str) and code:
                st["merged"] = [x for x in st["merged"] if x != code]
                plan = op.get("plan")
                ids = []
                if isinstance(plan, dict) and isinstance(plan.get("ids"), list):
                    ids = sorted({x for x in plan["ids"]
                                  if isinstance(x, int) and not isinstance(x, bool) and x > 0})
                if len(ids) >= 2:
                    st["merge_plans"][code] = {"ids": ids, "gap": "fill"}
                else:
                    st["merge_plans"].pop(code, None)
        elif t == "range_ext_set":
            key = op.get("key")
            rng = op.get("range")
            if isinstance(key, str) and isinstance(rng, dict):
                item = {}
                for side in ("start", "end"):
                    d = rng.get(side)
                    if isinstance(d, str) and d:
                        item[side] = d
                if item:
                    st["range_ext"][key] = item
                else:
                    st["range_ext"].pop(key, None)
        elif t == "range_reset":
            key = op.get("key")
            if isinstance(key, str):
                st["range_ext"].pop(key, None)
        elif t in ("stock_select_set", "overlay_kline_open"):
            codes = op.get("codes")
            if isinstance(codes, list):
                out = []
                for key in codes:
                    if isinstance(key, str) and key and key not in out:
                        out.append(key)
                st["selected_stocks"] = out
        elif t == "overlay_mode_set":
            st["overlay_mode"] = "price" if op.get("value") == "price" else "norm"
        elif t == "zoom_set":
            val = op.get("value")
            if isinstance(val, (int, float)):
                st["zoom"] = max(70, min(220, int(round(val / 5) * 5)))
        elif t == "hide_st_set":
            st["hide_st"] = bool(op.get("value"))
    return st


def normalize_record(obj) -> dict:
    if isinstance(obj, list):
        obj = {"history": obj}
    if not isinstance(obj, dict):
        return {"version": 2, "description": RECORD_DESCRIPTION, "updated_at": None,
                "state": default_record_state(), "history": []}
    history = obj.get("history")
    history = [x for x in history if isinstance(x, dict)] if isinstance(history, list) else []
    history = history[-RECORD_HISTORY_LIMIT:]
    if isinstance(obj.get("state"), dict):
        state = normalize_record_state(obj["state"])
    elif history:
        state = state_from_history(history)
    else:
        state = default_record_state()
    desc = obj.get("description")
    return {
        "version": 2,
        "description": desc if isinstance(desc, str) and desc else RECORD_DESCRIPTION,
        "updated_at": obj.get("updated_at") if isinstance(obj.get("updated_at"), str) else None,
        "state": state,
        "history": history,
    }


def load_or_create_record(out_dir: Path) -> dict:
    """读取看板同目录的操作记录文件（兼容旧版历史格式）；不存在时新建空记录文件。"""
    path = out_dir / RECORD_FILE_NAME
    default = {"version": 2, "description": RECORD_DESCRIPTION, "updated_at": None,
               "state": default_record_state(), "history": []}
    if path.exists():
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, (dict, list)):
                return normalize_record(obj)
            print(f"警告：操作记录文件格式异常，按空记录处理：{path}")
        except Exception as exc:
            print(f"警告：操作记录文件读取失败（{exc}），按空记录处理：{path}")
        return default
    path.write_text(json.dumps(default, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已新建操作记录文件：{path}")
    return default


def fetch_names(codes: list[str]) -> dict[str, str]:
    """批量取股票名称（腾讯行情）；失败返回空 dict。"""
    if not codes:
        return {}
    try:
        import requests
        from .fetch_daily_skill import to_tencent_code
    except ImportError:
        from fetch_daily_skill import to_tencent_code
    names: dict[str, str] = {}
    # 单次查询代码过多会被行情接口拒绝，按 40 只分批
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

# 更新日志：按新增顺序追加（最新一条在末尾），版本号采用日期版本 vYYYY.MM.DD.N，
# 日期取改动完成当天，同一天内每新增一个功能点 N 递增；新的一天从 .1 重新开始。
# 由 _validate_changelog() 在生成看板时校验，防止版本日期或序号错位。
# 每条字段统一为：version / type（新增功能|功能优化|双重修复）/ title /
# desc（规则或说明，统一以「规则：」「说明：」开头）/ steps（操作步骤列表）。
CHANGELOG = [
    {
        "version": "v2026.12.27.1",
        "type": "新增功能",
        "title": "独立跟踪池看板",
        "desc": "说明：生成可离线查看的 A 股跟踪池看板，展示每只股票每个跟踪周期的每日形态、涨跌幅与累计涨跌幅。",
        "steps": [
            "直接双击打开 dashboard/tracking_dashboard.html。",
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
        "type": "双重修复",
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
        "desc": "规则：更新/合并流程自动查缺补漏并补齐派生列，同步刷新主日线、按日缓存、跟踪池与看板。",
        "steps": [
            "无需手动操作，运行更新流程时自动执行。",
        ],
    },
    {
        "version": "v2026.12.27.7",
        "type": "功能优化",
        "title": "单文件离线打开",
        "desc": "说明：看板为单个 HTML 文件并内联全部数据，不受 file:// 下 fetch 失败限制，无需本地服务。",
        "steps": [
            "直接双击 dashboard/tracking_dashboard.html 即可离线打开。",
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
        "type": "双重修复",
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
        "title": "每日 16:00 更新规则与进度提示",
        "desc": "规则：每天 16:00 后当日数据才视为可用，未到 16:00 只显示前一交易日数据；遗漏交易日自动补下载。",
        "steps": [
            "终端运行 python3 src/update_daily.py 检查并更新最新日线、涨停原因、跟踪池与看板（自 v2026.12.27.17 起不再需要后台服务）。",
            "下载、合并、涨停原因、重算跟踪池与生成看板时，命令行显示百分比进度。",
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
    {
        "version": "v2026.12.27.17",
        "type": "功能优化",
        "title": "单文件看板与移除后台服务",
        "desc": "规则：看板只生成唯一的单文件 dashboard/tracking_dashboard.html，数据已内联，双击即可打开；不再生成 JSON，也不再需要后台服务（取代 v2026.12.27.13 的本地服务方式）。",
        "steps": [
            "直接双击 dashboard/tracking_dashboard.html 打开看板，无需 HTTP 服务或 JSON 文件。",
            "页面仍按本机时间执行每日 16:00 截止规则：未到 16:00 只显示前一交易日数据。",
            "需要更新数据时手动运行 python3 src/update_daily.py，完成后重新打开看板即可。",
        ],
    },
    {
        "version": "v2026.12.27.18",
        "type": "新增功能",
        "title": "操作记录文件与导入导出",
        "desc": "规则：看板操作（排序调整/重置、周期标签与自定义标签、标签筛选、名称搜索词、起始日期、缩放比例）逐条追加到操作历史；生成看板时自动检测 dashboard/操作记录.json，存在则内嵌读取，不存在则新建空记录文件；加载时以记录文件历史为准，忽略浏览器本地旧记录。",
        "steps": [
            "在工具栏操作排序、标签、筛选、搜索词、起始日期或缩放，变更自动写入浏览器本地操作历史。",
            "点击工具栏「导出记录」下载 操作记录.json，将其放入 dashboard/ 目录覆盖原文件。",
            "更新或重新生成看板时，会自动读取 dashboard/操作记录.json 并内嵌到看板中，下次打开按该记录重放全部操作。",
            "点击「导入记录」选择任一操作记录文件，可立即按该文件重放全部操作历史。",
        ],
    },
    {
        "version": "v2026.12.28.1",
        "type": "功能优化",
        "title": "记录文件自动保存与状态快照",
        "desc": "规则：操作记录改为保存当前完整状态（排序、标签、自定义标签、标签筛选、搜索词、起始日期、缩放）并保留最近操作历史；关联 dashboard/操作记录.json 后每次操作防抖 500ms 自动写回该文件；生成/更新看板时自动读取并内嵌，打开时在记录文件、内嵌记录与浏览器本地缓存中取最新的一份。",
        "steps": [
            "首次使用点击工具栏「关联记录文件」，选择 dashboard/操作记录.json 并允许写入（Chrome/Edge 支持；句柄保存在浏览器本地，下次打开无需重选；若浏览器提示需授权，再点一次该按钮确认即可）。",
            "之后调整排序、标签、标签筛选、搜索词、起始日期或缩放，修改约 0.5 秒后自动写入该记录文件，工具栏下方状态行显示最近写入时间。",
            "运行 python3 src/update_daily.py 更新数据时，会自动读取该记录文件并内嵌到新看板，打开后保持原有排序、标签与筛选。",
            "换电脑或浏览器时，将 dashboard/操作记录.json 一并拷走并点击「关联记录文件」选择它即可；仍可用「导出记录」「导入记录」手动备份与恢复。",
            "不支持直接关联文件的浏览器继续使用浏览器本地保存，可用导出/导入备份。",
        ],
    },
    {
        "version": "v2026.12.28.2",
        "type": "新增功能",
        "title": "日期范围、多期合并与空白格新增跟踪范围",
        "desc": "规则：看板支持设置起始日期与终止日期，显示范围内的交易日并隐藏出池日早于起始日或入池日晚于终止日的周期；日期列表头显示完整年份；「全部」改为月份选择弹窗，选择后起始日期跳到该月 1 日；多期股票可单独合并，合并后最早入池日到最晚出池日之间的空档用日线形态、涨跌幅与配色补齐，可随时取消合并；点击某期开始跟踪前或结束跟踪后的空白格，可将该期范围延伸至所点日期并用日线数据补齐，可还原原范围；以上操作均保存到操作记录（状态快照与操作历史）并自动写回记录文件。",
        "steps": [
            "工具栏「起始日期」「终止日期」或快捷按钮设置显示范围；「近30日」「本月」按最新可见交易日快速切换；点击「月份 ▾」选择月份，起始日期跳到该月 1 日。",
            "多期股票名称旁点击「合并」将各期合并为一块显示，中间缺失日期自动补齐；点击「取消合并」撤销合并，恢复分期显示。",
            "点击某期起始日前或结束日后的空白格，该期范围延伸到所点日期并补齐日线形态；点击该期右侧「还原范围」可恢复原跟踪范围。",
            "以上调整会记录到操作历史与状态快照；关联记录文件时自动写回 dashboard/操作记录.json，更新数据后保持。",
        ],
    },
    {
        "version": "v2026.12.28.3",
        "type": "功能优化",
        "title": "主日线按月分区与差异写入",
        "desc": "规则：主日线由整文件按行数分片改为 data/master/ 下按自然月分区（每月一个 parquet，单文件约 3~10MiB），一个交易日不再跨文件；日常更新只重写内容有变化的月份，历史月份不变，备份也仅覆盖变动分区，显著降低每次更新的存储改动。",
        "steps": [
            "无需操作；运行 python3 src/update_daily.py 时自动按月分区差异写入，并仅备份本次变动的分区。",
            "旧的两份大分片已迁移为 28 个月份分区，无需再次迁移。",
            "自定义 --master 指向单个 parquet 时沿用原分片模式。",
        ],
    },
    {
        "version": "v2026.12.28.4",
        "type": "功能优化",
        "title": "延伸范围累计联动与K线合并方案",
        "desc": "规则：点击空白格延伸跟踪范围后，右侧累计涨跌幅按延伸后的区间复合重算并同步更新基准前收；点击股票名打开K线弹框，可选择「不合并」「全部合并」或任意连续2期及以上期段合并，并可选「补齐空档」或「仅跟踪日」，表格与K线图同步按所选方案合并，合并K线均线按合并序列重算。",
        "steps": [
            "点击某期起始日前或结束日后的空白格延伸范围，右侧累计涨跌幅与基准前收立即按新区间重算；「还原范围」可恢复原值。",
            "点击股票名打开K线弹框，在顶部下拉框选择要合并的连续期段（2期及以上），或点击「合并全部」「取消合并」。",
            "合并后在弹框内切换「补齐空档」或「仅跟踪日」：前者用日线形态补齐中间日期（无OHLC的补档日仅显示形态与涨跌幅），后者跳过空档只拼接各期跟踪日。",
            "合并方案与延伸范围一样写入操作记录并自动写回 dashboard/操作记录.json，更新数据后保持。",
        ],
    },
    {
        "version": "v2026.12.28.5",
        "type": "双重修复",
        "title": "涨跌停价四舍五入修正",
        "desc": "规则：涨跌停价统一按分四舍五入（半入）计算，修正原银行家舍入在半分钱边界造成的漏判与误判（如超声电子 2026-07-13 前收 18.05、跌停价 16.245 应为 16.25，原按 16.24 判定未归类跌停）；主日线派生列、跟踪池与看板已按新口径全量重算。",
        "steps": [
            "无需操作；每日更新自动按四舍五入后的涨跌停价判定。",
            "如本地仍有旧缓存，运行 python3 src/update_daily.py --force-rebuild 可刷新跟踪池与看板。",
        ],
    },
    {
        "version": "v2026.12.28.6",
        "type": "双重修复",
        "title": "收盘后自动更新入口与环境修复",
        "desc": "规则：交易日 16:00 后自动补齐截止日日线、涨停原因、跟踪池与看板；重建损坏的 .venv（Python 3.12）与 requirements.txt，新增 auto_update.bat 单次执行入口与 auto_update_watch.bat 常驻监听入口（日志 data/auto_update.log），支持缺日补抓、单实例锁与失败重试（默认 10 分钟）。",
        "steps": [
            "双击 auto_update.bat 可立即补跑当日收盘数据；auto_update_watch.bat 启动常驻监听，已注册到当前用户登录启动项（HKCU Run），无需管理员权限即可每日 16:00 后自动执行。",
            "更新按 16:00 截止口径判断交易日，数据已是最新时自动跳过，不会重复下载或重建；常驻进程当日补齐后休眠到次日。",
        ],
    },
    {
        "version": "v2026.12.28.7",
        "type": "新增功能",
        "title": "多股K线叠加与60/120日均线",
        "desc": "规则：主表勾选多只股票后点「叠加K线」，以跟踪范围（含手动延伸）最大的股票为基准生成统一日期轴；各股按勾选顺序分配独立颜色、同日错位绘制便于区分；均线新增 MA60/MA120，且只绘制第一只被选中个股的均线；叠加图保留悬停/点击显示每日OHLC、涨跌幅、形态与涨停原因，并支持归一化与原始价格切换。",
        "steps": [
            "勾选主表股票名称左侧复选框（按勾选顺序决定第一只），点击工具栏「叠加K线」；也可在K线弹框顶部下拉框继续添加或移除股票。",
            "叠加K线以跟踪范围最大的股票决定日期跨度，各股用不同颜色描边与错位K线区分，非跟踪日显示形态标记；默认归一化（首根收盘=100）便于跨股比较，可切换原始价格。",
            "鼠标悬停或点击叠加图任一交易日，显示当日各股开高低收、涨跌幅、成交量、形态描述与涨停原因；MA5/10/20/60/120 仅显示第一只选中个股。",
        ],
    },
    {
        "version": "v2026.12.28.8",
        "type": "新增功能",
        "title": "看板手动更新按钮与本地控制服务",
        "desc": "规则：常驻更新进程（auto_update_watch.bat）启动本地 HTTP 控制服务 127.0.0.1:8766，看板头部「⟳ 更新」按钮调用该服务执行一次补数据（日线、涨停原因、跟踪池、看板），完成后自动刷新页面；自动与手动更新共用同一串行锁，避免并发写入主文件。",
        "steps": [
            "点击头部「⟳ 更新」：服务在线时自动开始更新并轮询进度，完成后页面自动刷新。",
            "若提示未连接本地更新服务，双击 auto_update_watch.bat 启动（登录后已随 HKCU Run 自启）；服务未运行不影响看板离线查看。",
        ],
    },
    {
        "version": "v2026.12.28.9",
        "type": "双重修复",
        "title": "显示范围控制与终止日期修复",
        "desc": "规则：起始日期与终止日期改为「显示范围」控件，仅调整表格显示的日期列与区间，不改变股票与跟踪数据；修复原两个日期输入框互相设置 min/max 导致终止日期无法选择更早日期的问题，现在两者均可在数据全范围内独立选择。",
        "steps": [
            "修改「显示范围」的起始或终止日期即可调整表格展示的日期窗口；若终止日期早于起始日期会自动对齐到同一天后再调整另一端。",
            "「近30日」「本月」「月份」快捷按钮同步按显示范围计算。",
        ],
    },
    {
        "version": "v2026.12.28.10",
        "type": "功能优化",
        "title": "多期合并入口统一到K线弹框",
        "desc": "规则：移除主表行内的「合并」「取消合并」按钮，多期合并与取消统一在点击股票名打开的K线弹框内操作（合并期段下拉、补齐空档/仅跟踪日、合并全部/取消合并）；主表仅保留合并状态标记与多期提示。",
        "steps": [
            "点击股票名打开K线弹框，在弹框顶部选择连续期段合并方案或一键合并/取消合并。",
            "合并状态仍保存在操作记录中，表格与K线同步生效。",
        ],
    },
    {
        "version": "v2026.12.28.11",
        "type": "功能优化",
        "title": "界面样式美化与K线叠加加固",
        "desc": "规则：整体美化头部、工具栏、日期范围、表格、弹框与滚动条样式；K线叠加加固：叠加数量上限 10 只保证颜色区分、单股弹框可直接下拉添加叠加股票、非法/过期合并方案自动忽略、单股K线纵轴纳入 MA60/MA120、合并「仅跟踪日」不再补形态点、悬停与点击详情补充涨停原因。",
        "steps": [
            "单股K线弹框顶部下拉框可选择其他股票直接进入叠加；叠加超过 10 只时仅取前 10 只并提示。",
            "悬停或点击K线查看当日开高低收、涨跌幅、成交量、形态与涨停原因，均线仅显示第一只选中个股。",
        ],
    },
    {
        "version": "v2026.12.29.1",
        "type": "功能优化",
        "title": "跟踪池入池口径扩展为5天2次触板并按入池日排序、叠加K线当期与相对超额归一",
        "desc": "规则：跟踪池入池条件由 3 天 2 板改为 5 个交易日内至少 2 个交易日触板（盘中曾涨停或曾跌停均可，同一交易日只计 1 次）即入池；跟踪周期仍从 5 日窗口内首次触板日开始，价格基准与出池规则不变（最后涨跌停信号后保留 5 个交易日、次日剔出）；看板与跟踪汇总默认按入池日（窗口内第 2 次触板日）排序，不再按首个涨停日排序。叠加K线只叠加每只股票被选中的当期，保持最多 60 根K线、同日稍微错位、单股单色随机配色且不区分形态状态，不绘制均线（单股K线仍保留均线）；归一模式改为相对超额收益（各股按自身首日收盘=100 计算累计涨幅后减去第一只选中股票同日累计涨幅，允许负值，第一只恒为 0 线），可切换原始价格。",
        "steps": [
            "无需操作；每日更新与重建跟踪池时自动按 5 天 2 次触板口径计算。",
            "表格默认按入池日排序；拖动排序后的自定义顺序仍优先于默认排序。",
            "跟踪池与看板已按 2024-09-24 至今全部日线重新生成。",
            "勾选股票后点「叠加K线」进入叠加图；仅叠加所选当期，悬停/点击可查看原始开高低收、涨跌幅与各股相对超额收益。",
            "叠加图工具栏「相对超额(%)」与「原始价格」可切换纵轴口径；相对超额以第一只选中股票为基准，跑输基准显示负值；叠加图不显示均线，单股K线弹框仍显示均线。",
        ],
    },
    {
        "version": "v2026.12.29.2",
        "type": "双重修复",
        "title": "baostock 登录重试与降级前健康检查",
        "desc": "规则：baostock 登录失败时按退避间隔自动重试 3 次，并在登录后进行轻量交易日历探活，确认连接真正可用；全市场日线拉取异常或行数不足时清理旧 socket、重新登录并重试 2 次，确认 baostock 确实不可用后才降级到东财/腾讯补缺；登录与探活失败原因写入日志，不再静默吞掉。",
        "steps": [
            "无需操作；每日 16:00 自动更新与看板手动更新均自动生效。",
            "baostock 短暂抖动时自动重试恢复，避免使用缺成交额、单位不一致的补缺数据。",
            "若仍失败，可在 data/auto_update.log 中查看具体错误码与重试次数。",
        ],
    },
    {
        "version": "v2026.12.29.3",
        "type": "双重修复",
        "title": "多期合并勾选交互与空档完整K线补齐",
        "desc": "规则：K线弹框内勾选合并期数时，勾选第 1 期仅作待选状态，不再弹出「至少勾选 2 期」提示；勾选 2 期及以上即合并，表格中合并为同一行，后续通过同一组期数多选框取消勾选即可拆分。合并后各期之间断开跟踪的空档交易日统一补齐完整日线K线（开高低收、成交量、均线）一并显示，不再仅显示形态圆点或跳过空档。",
        "steps": [
            "点击股票名打开K线弹框，在「合并」多选框中依次勾选需要合并的期数（第 1 期勾选不提示，勾选第 2 期起生效）。",
            "合并后主表对应股票各期合并为一行显示，空档日期一并补齐形态与K线。",
            "需要拆分时再次点击股票名，在期数多选框中取消勾选相应期数即可按剩余勾选期数合并或恢复分期显示。",
        ],
    },
    {
        "version": "v2026.12.29.4",
        "type": "功能优化",
        "title": "看板日线数据拆分为分块脚本按需加载",
        "desc": "规则：dashboard/tracking_dashboard.html 不再内嵌日线数据，改为在同目录 data/ 下生成多个分块脚本 daily_*.js，由 HTML 通过普通 script 标签逐块加载并在浏览器中拼装后生成表格与K线；双击 HTML 即可使用，无需端口服务或目录授权，避免单一文件过大。",
        "steps": [
            "保持 dashboard/tracking_dashboard.html 与同目录 data/daily_*.js 一起存放，双击 HTML 即可查看。",
            "每次运行更新或生成看板时，data/daily_*.js 会按最新日线文件重新生成。",
        ],
    },
    {
        "version": "v2026.12.30.1",
        "type": "双重修复",
        "title": "操作记录补全合并方案、叠加勾选与叠加图口径",
        "desc": "规则：操作记录状态快照与操作历史补充保存多期勾选合并方案（merge_plans）、叠加K线勾选股票（selected_stocks）、叠加图纵轴口径相对超额/原始价格（overlay_mode）及数据末日标记（data_end）；修复生成/更新看板读取并规范化操作记录时丢失合并方案与叠加勾选、以及由纯历史重放时缺少对应当前操作的问题。",
        "steps": [
            "在K线弹框勾选合并期数、在列表勾选叠加股票、切换叠加图「相对超额(%)」/「原始价格」后，均会写入状态快照与操作历史，并随关联记录文件自动写回 dashboard/操作记录.json。",
            "运行更新或重新生成看板后，合并方案、叠加勾选与叠加口径保持生效；换电脑或导入记录文件后同样恢复。",
        ],
    },
    {
        "version": "v2026.12.30.2",
        "type": "新增功能",
        "title": "ST/退市股一键隐藏与入池时累计涨跌幅默认排序",
        "desc": "规则：新增主板工具栏「隐藏 ST/退市」一键开关，按最新交易日日线 isST 标记（名称含 ST 兜底）及名称含「退」（退市整理期「XXX退」与已退市「退市XXX」）隐藏或显示所有 ST/*ST 与退市个股；个股默认排序改为先按入池日（pool_entry_date）升序，同一入池日内按入池时累计涨跌幅（首个触板日前收 → 入池日收盘，entry_cum_pct）从大到小，入池后涨跌幅不影响默认排序；自定义拖动排序仍优先。",
        "steps": [
            "点击工具栏「隐藏 ST/退市」即可隐藏最新交易日判定为 ST 或退市的个股，按钮高亮并变为「显示 ST/退市」，再次点击恢复显示；该状态写入操作记录并随更新/导入恢复，主表与「在池股票」小窗图片同步生效。",
            "未手动拖动排序时，主表默认按入池日升序排列，同一入池日按入池时累计涨跌幅从大到小排列。",
            "点击「重置排序」可清除自定义拖动排序，恢复默认的入池日+入池时涨跌幅排序。",
        ],
    },
    {
        "version": "v2026.12.30.3",
        "type": "双重修复",
        "title": "十字星误判修正为小阳/小阴",
        "desc": "规则：实体分级中开收不相等（价差超过半分钱）不再判为十字星，按实体幅度 <3% 判为小阳/小阴（3-7% 中、>=7% 长仍按方向），仅开收相等（半分钱容差）或一字/T字/倒T字才判十字星；全量重算跟踪池逐日形态描述，修正古汉医药 2026-12-30（开 8.05、收 8.07 涨停）等被误判为十字星的记录为小阳/小阴。",
        "steps": [
            "无需操作，更新或重新生成看板后，跟踪池所有周期的形态描述均按新口径显示。",
            "例如古汉医药 2026-12-30 显示为「巨量小阳」、2025-07-23 显示为「缩量小阴」，不再显示十字星。",
        ],
    },
    {
        "version": "v2026.12.30.4",
        "type": "双重修复",
        "title": "历史涨停原因全量补齐",
        "desc": "规则：按交易日回补同花顺强势股题材归因与涨停池（2026 年起）数据到 data/limit_reasons，覆盖跟踪池全部 550 个交易日并重算汇总 CSV；表格内收盘涨停及曾涨停单元格挂接涨停原因弹窗，后续每日更新自动合并同花顺与涨停池两个来源；公开数据源无原因记录的少数曾涨停（炸板）与跌停日不显示原因弹窗。",
        "steps": [
            "打开看板，涨停或曾涨停单元格带虚线下划线，悬停或点击可查看涨停原因与连板、炸板、涨停统计及涨幅。",
            "历史交易日的涨停原因已全部回补，无需额外操作；每日更新后最新交易日原因自动补齐。",
        ],
    },
    {
        "version": "v2026.12.30.5",
        "type": "新增功能",
        "title": "在池股票名称图片弹窗与复制",
        "desc": "规则：主表工具栏新增「在池股票 (N)」按钮，点击弹出小窗口展示最新日期仍在跟踪池所有股票名称的图片（图片条目为 6 位数字代码 + 名称，例如「600881 亚泰集团」；按默认入池日升序、同一入池日按入池时累计涨跌幅降序排列，多列排版）；名单仅跟随「隐藏 ST/退市」开关，不受名称搜索、标签筛选与显示范围影响；支持复制图片、下载 PNG 与复制名称文本（文本仅名称、不含代码）。",
        "steps": [
            "点击工具栏「在池股票 (N)」弹出名称图片窗口，按钮上的 N 为当前口径下的在池股票数量。",
            "点击「复制图片」可将名单图片直接粘贴到聊天窗口或文档；「下载图片」保存为 PNG；「复制文本」粘贴为每行一个股票名称（仅名称，不含代码）。",
            "打开「隐藏 ST/退市」时图片名单与数量同步排除最新交易日 ST/退市股，点击空白处、关闭按钮或按 Esc 关闭窗口。",
        ],
    },
    {
        "version": "v2026.12.30.6",
        "type": "新增功能",
        "title": "在池股票图片拆分为正反馈池/负反馈池两张图片",
        "desc": "规则：在池股票小窗将正反馈池与负反馈池拆成两张独立图片，图片条目均为「6 位数字代码 + 名称」（例如「600881 亚泰集团」）。正反馈池图片为当前跟踪周期内最近一次触板（涨停/跌停，含盘中触及）以收盘涨停封板的个股；负反馈池图片为最近一次触板为收盘跌停、盘中曾跌停或盘中曾涨停但未封板（炸板）的个股；两池互斥且覆盖全部在池股，均沿用默认排序并跟随「隐藏 ST/退市」开关；每张图片各自提供「复制图片」「下载图片」，底部保留「复制文本」按两池分段输出仅名称清单。",
        "steps": [
            "点击「在池股票 (N)」弹出小窗：上方为红字标题的正反馈池图片，下方为绿字标题的负反馈池图片，各自按多列排版展示「代码 + 名称」清单。",
            "每张图片旁各有「复制图片」「下载图片」，可分别粘贴到聊天窗口/文档或保存为 PNG（文件名含池名）；「复制文本」按「正反馈池/负反馈池」分段输出仅名称清单（不含代码）。",
        ],
    },
    {
        "version": "v2026.12.30.7",
        "type": "功能优化",
        "title": "月份跳转同时调整显示起止日期为该月份",
        "desc": "规则：点击工具栏「月份 ▾」选择某个月后，显示范围的起始日期与终止日期同时跳转到该月首个与最后一个交易日（受 16:00 截止规则约束），不再仅调整起始日期；起止日期变更均写入操作记录，自定义拖动排序与标签等其他状态不受影响。",
        "steps": [
            "点击「月份 ▾」并在弹出网格中选择月份，主表立即只显示该月交易日。",
            "如需恢复更宽区间，可再手动调整「显示范围」的起始/终止日期或使用「近30日」「本月」快捷按钮。",
        ],
    },
    {
        "version": "v2026.12.31.1",
        "type": "新增功能",
        "title": "点击日期弹出每日短线情绪面板（12月调试版）",
        "desc": "规则：点击主表表头任一日期列时，表格整体下移并在表格上方固定展开该日期的「每日短线情绪」面板，再次收起后恢复；切换显示范围时面板保持展开并跟随范围末日，点击其他日期列则跟随所选日期。数据以通达信官方板块指数日线为主（上证 000001、全A等权 880008、平均股价 880003、昨日涨停 880863、昨日连板 880812、最近多板 880785、昨曾涨停 880874、昨日断板 880963、近期新高 880865、涨跌家数 880005、涨跌停家数 880006、全A成交额 880001），两融余额/大盘流通市值/两融占比取自东财两融历史汇总（通达信官方日线包不含绝对值，T+1 公布顺延），最高连板、当日大幅回撤数、在池正/负反馈数量及个股明细由本地日线与跟踪周期计算；先回补 2026 年 12 月交易日用于调试，每项指标附近 20 日迷你走势，点击卡片展开当日个股明细。",
        "steps": [
            "点击表头任意日期，表格下移并展开该日情绪面板，含量能、指数、情绪指数、涨跌停与广度、在池及资金四组指标卡片与近 20 日迷你走势。",
            "点击「涨停家数」「跌停家数」「昨曾涨停」「大幅回撤」「近期新高」「在池正/负反馈」等卡片，可在面板内展开当日个股明细（名称、代码、涨跌幅）。",
            "切换显示范围或月份跳转时面板保持展开并跟随范围末日；点「收起」关闭面板，表格回到原位。",
        ],
    },
    {
        "version": "v2027.01.01.1",
        "type": "新增功能",
        "title": "点击情绪面板个股明细弹出小窗口 K 线",
        "desc": "规则：点击情绪面板个股明细中的任一名称时，弹出可拖动、可关闭的独立浮动小窗口 K 线，覆盖在情绪面板上方，不遮挡其余指标与明细；小窗以该明细所属日期为中心显示最多 60 根完整日线（开高低收、成交量、涨跌幅与 MA5/10/20），红涨绿跌，悬停显示当日日线详情；覆盖明细涉及的全部个股（含不在跟踪池的个股），日线按股票分块外置到 data/kline_*.js，双击 HTML 离线可用，不再要求个股必须已进入跟踪池。",
        "steps": [
            "点击表头日期展开情绪面板，点击指标卡片展开当日个股明细。",
            "点击明细中的任一股票名称即弹出浮动小窗 K 线，可拖动标题栏调整位置，悬停查看日线详情，点「✕」或按 Esc 关闭。",
            "再次点击其他明细名称时小窗直接切换到对应个股与日期，不重复叠加窗口。",
        ],
    },
    {
        "version": "v2027.01.01.2",
        "type": "功能优化",
        "title": "情绪看板改为按日期列对齐的冻结表格与指数K线联动",
        "desc": "规则：每日短线情绪面板紧贴在表头日期行下方展开并冻结在上方，按日期横向排列成表格，同一天的全部指标只显示在同一列里，日期列宽与主表一致并随横向滚动同步跟随，指标名列固定在左侧；去掉近 20 日迷你走势，改为 22 项指标逐行展示；点击 12 个通达信官方指数对应项（上证指数、平均股价、全A等权、昨日涨停、昨日连板、最近多板、昨曾涨停、昨日断板、近期新高、上涨/下跌家数、涨停/跌停家数、全A成交额）弹出该指数的日线 K 线小窗，本地派生指标（成交额环比、最高连板、当日大幅回撤数、在池正/负反馈、两融余额、大盘流通市值、两融占比）无对应指数 K 线，点击不弹出；在打开的指数 K 线小窗中点击某日柱线，才展开该指数当日对应的个股明细（昨日涨停、昨日连板、昨曾涨停、近期新高、当日涨停/跌停有对应明细，其余指数无对应个股明细不展开），点击个股名称可继续弹出该股 K 线。",
        "steps": [
            "点击表头任一日期，该日期行下方冻结展开情绪表格，同一日期的指标数值都在同一列，横向滚动时与主表日期列同步对齐。",
            "点击带手型光标的官方指数指标单元格，弹出该指数近 60 根日线 K 线；无对应指数的指标不弹窗。",
            "在指数 K 线小窗中点击某日柱线，小窗下方展开该日对应个股明细；点击个股名称弹出该股日线 K 线。",
            "点表格左上角「收起」关闭面板，表格恢复原状；切换显示范围时面板保持展开并跟随范围末日。",
        ],
    },
    {
        "version": "v2027.01.01.3",
        "type": "功能优化",
        "title": "情绪看板行距收紧、两融未更新留空与个股K线右侧独立弹窗",
        "desc": "规则：每日短线情绪表格的行距由 34px 收紧到 19px，恢复单元格内边距与网格线，视觉更紧凑；取消左上角「收起」按钮，改为点击主表表头日期展开情绪面板后再次点击同一日期即可收回，点击其他日期则切换并展开，面板内日期列头同样支持再次点击收回；两融余额、两融占比、大盘流通市值仅在交易日当日已有东财两融汇总记录时显示，T+1 尚未公布时（如 12-31）三项一起留空显示为「—」，不再沿用上一交易日数值；补充最近多板（近 20 个交易日收盘涨停≥3 次）与昨日断板（昨日连板今日未涨停）两个官方指数的个股明细；点击指数 K 线小窗内展开的个股明细名称时，该股 K 线改为在屏幕右侧新开的独立浮动弹窗中显示，可拖动标题栏与单独关闭，不再替换指数 K 线小窗，指数小窗及当日个股明细保持打开。",
        "steps": [
            "点击主表任一日期展开情绪面板，再次点击同一日期收回，点击其他日期切换选中日期；面板内点击当前选中的日期列头也可收回。",
            "两融数据 T+1 公布，未公布的交易日两融余额、两融占比、大盘流通市值显示为「—」，公布后自动恢复数值。",
            "点击最近多板、昨日断板等官方指数指标单元格弹出指数 K 线小窗，再点击某日柱线，小窗下方展开当日个股明细（含最近多板、昨日断板）。",
            "点击明细中的个股名称，右侧弹出该股 K 线小窗，左侧指数 K 线小窗与个股明细保持不变；两个小窗可分别拖动、分别关闭，按 Esc 依次关闭。",
        ],
    },
    {
        "version": "v2027.01.01.4",
        "type": "功能优化",
        "title": "情绪面板回补 2024-09-24 至今全量数据并按显示范围展示",
        "desc": "规则：每日短线情绪面板数据从仅 2026 年 12 月回补到 2024-09-24 至今全部 551 个交易日，指数取自通达信官方板块指数日线，最高连板、大幅回撤、在池反馈与个股明细取自本地全市场日线，两融余额、大盘流通市值与两融占比通过东财两融汇总翻页回补至 2024-09 至今（仅尚未公布的交易日留空）；面板日期列只显示当前主表显示范围内的交易日，随显示范围、月份跳转与缩放同步变化，跨年份时日期列头显示为「25-12-01」样式；明细个股小窗 K 线改为仅保存每只股票明细日期前后 60 根日线并按股票分块，通过 kline_manifest.js 在首次点击该股时按需加载对应分块（约 1.5MB，本地离线读取），避免全部历史 K 线在打开页面时一次性加载；说明：本地个股日线自 2024-09-24 开始，因此最初 100 个交易日的「近期新高」与最初几日的连板类明细可能不完整，指数数值仍正常显示。",
        "steps": [
            "在主表选择任意显示范围（含 2024-09-24 之后的历史区间）或点击月份跳转，展开的情绪面板只展示该范围内的交易日列。",
            "点击带手型光标的指数指标单元格打开指数 K 线，点击柱线展开当日个股明细；最近多板、昨日断板等明细在历史日期同样可用。",
            "点击明细个股名称，右侧弹窗首次打开时会读取该股所在的本地 K 线分块，之后同一分块内个股直接显示；两融余额等三项在已公布日期自动显示，未公布日期留空。",
        ],
    },
]
def _validate_changelog() -> None:
    """校验版本号符合 vYYYY.MM.DD.N：日期不倒退、同一天从 .1 连续递增。"""
    import re
    seen: dict[str, int] = {}
    prev_day = ""
    for entry in CHANGELOG:
        ver = str(entry.get("version") or "")
        m = re.fullmatch(r"v(\d{4})\.(\d{2})\.(\d{2})\.(\d+)", ver)
        if not m:
            raise ValueError(f"更新日志版本号格式错误：{ver}")
        day = f"{m.group(1)}.{m.group(2)}.{m.group(3)}"
        n = int(m.group(4))
        if day < prev_day:
            raise ValueError(f"更新日志日期倒退：{ver}")
        expected = seen.get(day, 0) + 1
        if n != expected:
            raise ValueError(f"更新日志版本号不连续：{ver}，应为 v{day}.{expected}")
        seen[day] = n
        prev_day = day
_validate_changelog()
DASHBOARD_VERSION = CHANGELOG[-1]["version"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="生成独立跟踪池看板（单文件 HTML，数据内联，双击即可打开）")
    p.add_argument("--input", type=Path, default=None, help="主日线按月分区目录")
    p.add_argument("--tracking-root", type=Path, default=DEFAULT_TRACKING_ROOT)
    p.add_argument("--reasons-dir", type=Path, default=DEFAULT_REASONS_DIR,
                   help="按日涨停原因 JSON 目录（src/fetch_limit_reasons.py 输出）")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--start-date", type=str, default=None,
                   help="只加载该日期及之后的跟踪周期与数据（默认全部；页面显示范围控件只影响展示）")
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
    start = args.start_date or None
    end = args.end_date or None
    full = load_daily(daily_path, start=start, end=end)
    full["date"] = pd.to_datetime(full["date"]).dt.strftime("%Y-%m-%d")
    start = start or full["date"].min()
    end = end or full["date"].max()
    df = full[(full["date"] >= start) & (full["date"] <= end)]
    dates = sorted(df["date"].unique())
    if not dates:
        raise RuntimeError(f"{start} 至 {end} 无日线数据")
    # ST 判定（最新交易日为准）：取每只股票最新一条日线的 isST 标记
    st_latest: dict[str, bool] = {}
    if "isST" in df.columns and not df.empty:
        last_isst = df.sort_values("date").groupby("code")["isST"].last()
        st_latest = {str(c): str(v).strip() in ("1", "1.0")
                     for c, v in last_isst.items()}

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

    # 为 K 线弹框准备跟踪个股的全量日线、均线（段内按 5/10/20/60/120 日，跨数据空档不连算）
    need_codes = set(summary["code"].astype(str))
    fullk = full[full["code"].isin(need_codes)].copy()
    fullk["_dt"] = pd.to_datetime(fullk["date"])
    fullk = fullk.sort_values(["code", "date"]).reset_index(drop=True)
    fullk["_seg"] = fullk.groupby("code")["_dt"].transform(
        lambda s: s.diff().gt(pd.Timedelta(days=15)).cumsum())
    for n in (5, 10, 20, 60, 120):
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

    # 非跟踪日期的日线形态/涨跌幅/配色（供多期合并补空档与手动延伸范围使用）
    daily_groups: dict = {}
    try:
        daily_src = full[full["code"].isin(need_codes)].copy()
        daily_src["date"] = pd.to_datetime(daily_src["date"])
        daily_src = daily_src[daily_src["date"].isin(pd.to_datetime(dates))].copy()
        daily_src = add_flag_columns(daily_src, 0.01, pd.Timestamp("2026-07-06"))
        daily_src = daily_src.sort_values(["code", "date"]).reset_index(drop=True)
        daily_src["_seg"] = daily_src.groupby("code")["date"].transform(
            lambda s: s.diff().gt(pd.Timedelta(days=15)).cumsum())
        daily_src["volume_ratio"] = daily_src.groupby(["code", "_seg"])["volume"].transform(
            lambda s: s / s.shift(1).rolling(5, min_periods=1).mean())
        ratio = daily_src["limit_ratio"] if "limit_ratio" in daily_src.columns else 0.10
        daily_src["limit_up_price"], daily_src["limit_down_price"] = limit_prices(
            daily_src["preClose"], ratio)
        daily_src["board_streak"] = daily_src.groupby(["code", "_seg"])["close_limit_up"].transform(
            lambda s: s.groupby((~s).cumsum()).cumsum())
        daily_src["date_s"] = daily_src["date"].dt.strftime("%Y-%m-%d")
        daily_groups = {c: g for c, g in daily_src.groupby("code", sort=False)}
    except Exception as exc:
        print(f"警告：日线补档计算失败（{exc}），合并空档与延伸范围可能无数据")
        daily_groups = {}

    by_code_dir = args.tracking_root / "by_code"
    records: dict[str, dict] = {}
    reason_hits = 0
    for _, s in summary.sort_values(["code", "pool_entry_date", "pool_id"]).iterrows():
        code = str(s["code"])
        fp = by_code_dir / str(s["file"])
        if not fp.exists():
            continue
        seg = pd.read_parquet(fp)
        # 入池时累计涨跌幅：首个触板日前收 → 入池日（第2次触板日）收盘，入池时定格，之后涨跌不再改变默认排序
        pe_date = str(s.get("pool_entry_date") or s["entry_date"])[:10]
        entry_cum = None
        try:
            seg_dates = pd.to_datetime(seg["date"]).dt.strftime("%Y-%m-%d")
            hit = seg[seg_dates == pe_date]
            if not hit.empty and "cum_pct_from_entry_prev" in seg.columns:
                entry_cum = _num(hit.iloc[0]["cum_pct_from_entry_prev"])
        except Exception:
            entry_cum = None
        if entry_cum is None:
            g_pe = full_by_code.get(code)
            idx = (pos_by_code.get(code) or {}).get(pe_date)
            prev_c = _num(s.get("entry_prev_close"))
            if g_pe is not None and idx is not None and prev_c:
                c_pe = _num(g_pe.at[idx, "close"])
                if c_pe:
                    entry_cum = round((c_pe / prev_c - 1) * 100, 3)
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
                        _num(getattr(r, "ma60", None)), _num(getattr(r, "ma120", None)),
                    ])
        # 正/负反馈：取本周期最近一次触板（涨停/跌停，含盘中触及），
        # 收盘涨停为正反馈；收盘跌停、盘中曾跌停或盘中曾涨停未封板（炸板）均为负反馈
        touch_mask = (
            seg["close_limit_up"].astype(bool) | seg["ever_limit_up"].astype(bool)
            | seg["close_limit_down"].astype(bool) | seg["ever_limit_down"].astype(bool)
        )
        touch_idx = int(seg.index[touch_mask][-1]) if touch_mask.any() else None
        feedback = "pos" if (touch_idx is not None and bool(seg.at[touch_idx, "close_limit_up"])) else "neg"
        cycle = {
            "pool_id": int(s["pool_id"]),
            "feedback": feedback,
            "entry_date": str(s["entry_date"])[:10],
            "pool_entry_date": str(s.get("pool_entry_date") or s["entry_date"])[:10],
            "exit_date": str(s["exit_date"])[:10],
            "last_signal_date": str(s.get("last_signal_date") or s["entry_date"])[:10],
            "entry_prev_close": _num(s.get("entry_prev_close")),
            "entry_cum_pct": entry_cum,
            "final_cum_pct": _num(s.get("final_cum_pct")),
            "max_cum_pct": _num(s.get("max_cum_pct")),
            "min_cum_pct": _num(s.get("min_cum_pct")),
            "exit_reason": str(s.get("exit_reason") or ""),
            "duration": int(s.get("duration") or len(days)),
            "days": days,
            "bars": bars,
        }
        records.setdefault(code, {"code": code, "name": code, "cycles": []})["cycles"].append(cycle)

    # K线弹框「智能显示60根」所需上下文日线（补齐跟踪周期两侧、未被周期K线覆盖的日期）
    KL_WINDOW = 60
    for code, rec in records.items():
        g = full_by_code.get(code)
        if g is None or g.empty:
            continue
        dates_g = g["date"].tolist()
        pos = pos_by_code.get(code, {})
        covered = set()
        for cyc in rec["cycles"]:
            for b in cyc.get("bars") or []:
                covered.add(b[0])
        need_idx = set()
        for cyc in rec["cycles"]:
            ei = pos.get(cyc["entry_date"])
            xi = pos.get(cyc["exit_date"])
            if ei is None or xi is None or xi < ei:
                continue
            span_len = xi - ei + 1
            if span_len >= KL_WINDOW:
                continue
            extra = KL_WINDOW - span_len
            before = min(extra // 2, ei)
            after = min(extra - before, len(dates_g) - 1 - xi)
            before = min(extra - after, ei)
            s0 = max(0, ei - before)
            e0 = min(len(dates_g) - 1, xi + after)
            for j in range(s0, e0 + 1):
                if dates_g[j] not in covered:
                    need_idx.add(j)
        # 多期合并时，各期之间断开跟踪的交易日也要有完整K线（OHLC+成交量），
        # 补齐为上下文日线，合并后可直接显示空档K线而不是仅有形态圆点
        ordered_cycles = sorted(rec["cycles"],
                                key=lambda x: (x["entry_date"], x["pool_id"]))
        for a_cy, b_cy in zip(ordered_cycles[:-1], ordered_cycles[1:]):
            xi = pos.get(a_cy["exit_date"])
            ei = pos.get(b_cy["entry_date"])
            if xi is None or ei is None or ei <= xi + 1:
                continue
            for j in range(xi + 1, ei):
                if dates_g[j] not in covered:
                    need_idx.add(j)
        if not need_idx:
            continue
        cols = {k: g[k].to_numpy() for k in
                ("date", "open", "high", "low", "close", "volume",
                 "ma5", "ma10", "ma20", "pctChg", "ma60", "ma120")}
        ctx = []
        for j in sorted(need_idx):
            vol = cols["volume"][j]
            vol = None if pd.isna(vol) else int(round(float(vol)))
            ctx.append([
                str(cols["date"][j]), _num(cols["open"][j]), _num(cols["high"][j]),
                _num(cols["low"][j]), _num(cols["close"][j]), vol,
                _num(cols["ma5"][j]), _num(cols["ma10"][j]), _num(cols["ma20"][j]),
                _num(cols["pctChg"][j]), _num(cols["ma60"][j]), _num(cols["ma120"][j]),
            ])
        rec["ctx"] = ctx

    for code, rec in records.items():
        g = daily_groups.get(code)
        if g is None or g.empty:
            continue
        covered = set()
        for cyc in rec["cycles"]:
            covered.update(cyc["days"].keys())
        dm = {}
        for r in g.itertuples(index=False):
            d = r.date_s
            if d in covered:
                continue
            try:
                desc = describe(
                    open=r.open, close=r.close, high=r.high, low=r.low,
                    prev_close=r.preClose, limit_up=r.limit_up_price,
                    limit_down=r.limit_down_price, volume_ratio=r.volume_ratio,
                    streak=int(r.board_streak or 1), board=None,
                    tradestatus=str(r.tradestatus),
                ).text
                color = color_of(
                    open=r.open, high=r.high, low=r.low, close=r.close,
                    prev_close=r.preClose, limit_up=r.limit_up_price,
                    limit_down=r.limit_down_price, tradestatus=str(r.tradestatus),
                ).code
            except Exception:
                continue
            arr = [desc, _num(r.pctChg), color]
            is_limit = bool(getattr(r, "close_limit_up", False)) or bool(getattr(r, "ever_limit_up", False))
            if is_limit and (d, code) in reasons:
                info = reasons[(d, code)]
                if info.get("reason") or info.get("hybk"):
                    arr.append({
                        k: info.get(k) for k in
                        ("reason", "hybk", "lbc", "zbc", "zttj_days", "zttj_ct", "zhangfu", "sources")
                        if info.get(k) not in (None, "", [])
                    })
            dm[d] = arr
        if dm:
            rec["daily"] = dm

    if not records:
        raise RuntimeError("没有可展示的跟踪明细，请检查 tracking_pool/by_code")

    # 个股默认排序：入池日（最早跟踪周期的 pool_entry_date）升序，
    # 同一入池日内按入池时累计涨跌幅（entry_cum_pct）从大到小，再按代码
    def _code_sort_key(c):
        cycles = records[c]["cycles"]
        d = min(x.get("pool_entry_date") or x["entry_date"] for x in cycles)
        vals = [x.get("entry_cum_pct") for x in cycles
                if (x.get("pool_entry_date") or x["entry_date"]) == d
                and x.get("entry_cum_pct") is not None]
        best = max(vals) if vals else None
        return (d, -(best if best is not None else -1e18), c)

    codes = sorted(records, key=_code_sort_key)
    names = {} if args.no_name else fetch_names(codes)
    for code in codes:
        nm = names.get(code, code)
        records[code]["name"] = nm
        # ST 判定（最新交易日为准）：优先日线 isST 标记，名称含 ST 作兜底
        records[code]["is_st"] = bool(st_latest.get(code)) or ("ST" in str(nm).upper())
        # 退市股判定：退市整理期 / 已退市名称（「退市XXX」或「XXX退」）
        records[code]["is_delisted"] = ("退" in str(nm))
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
     font-family:"PingFang SC","Microsoft YaHei",system-ui,sans-serif;font-size:var(--font-size);
     height:100vh;display:flex;flex-direction:column;overflow:hidden;padding-bottom:16px}
header{position:relative;flex:0 0 auto;z-index:20;background:#fff;border-bottom:1px solid var(--border);
       padding:10px 16px 6px;display:flex;flex-wrap:wrap;align-items:center;gap:10px 14px;
       box-shadow:0 1px 4px rgba(20,40,60,.06);max-width:100%;max-height:52vh;overflow-y:auto;overflow-x:hidden}
.hscroll{position:fixed;left:0;right:0;bottom:0;z-index:30;overflow-x:auto;overflow-y:hidden;
         height:16px;background:#e8eef5;border-top:1px solid #c8d4e0}
.hscroll::-webkit-scrollbar{height:13px}
.hscroll::-webkit-scrollbar-track{background:#e8eef5}
.hscroll::-webkit-scrollbar-thumb{background:#9fb2c6;border-radius:6px}
.hscroll-inner{height:1px}
header h1{font-size:17px;margin:0 8px 0 0;color:#1b2b3b}
.meta{color:#66788a;font-size:12px;max-width:100%;min-width:0;line-height:1.45}
.toolbar{margin-left:auto;display:flex;flex-wrap:wrap;justify-content:flex-end;align-items:center;
         gap:8px;font-size:12px;min-width:0;max-width:100%}
.toolbar input[type=range]{width:150px;accent-color:#3b6ea5}
.toolbar button{border:1px solid #c6d2de;background:#fff;border-radius:4px;padding:3px 9px;
                cursor:pointer;color:#22303e;white-space:nowrap}
.toolbar button:hover{background:#eef3f8}
.toolbar input[type=search]{border:1px solid #c6d2de;border-radius:4px;padding:4px 8px;width:150px}
#record-link{border-color:#7a97b3;color:#1b3a57;font-weight:600}
.record-status{flex-basis:100%;color:#66788a;font-size:11px;line-height:1.4;margin:-4px 0 -2px;text-align:right}
.date-range{display:flex;flex-wrap:wrap;align-items:center;gap:5px;font-size:12px;white-space:nowrap;
            min-width:0;max-width:100%}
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
.stock-sel{width:13px;height:13px;margin:0 2px 0 0;accent-color:#2d7fd4;cursor:pointer;vertical-align:middle;flex:none}
#sel-all{width:13px;height:13px;margin:0 4px 0 0;accent-color:#2d7fd4;cursor:pointer;vertical-align:middle}
#koverlay-btn.active{background:#dceaf7;border-color:#7fa5c9;font-weight:700}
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
.tag-btn.tag-pos{background:#fff7cc;color:#755a00;border-color:#e3ce7a}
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
.merge-btn{font-size:10px;line-height:1.2;padding:1px 5px;border-radius:8px;border:1px solid #9bb4cc;
           background:#eef5fc;color:#2b5a88;cursor:pointer;white-space:nowrap;font-weight:400}
.merge-btn:hover{background:#dfecf8}
.merge-btn.on{background:#d98a2b;border-color:#d98a2b;color:#fff;font-weight:700}
.merged-cycle-tags{display:flex;flex-direction:column;gap:2px;margin-top:3px;align-items:flex-start}
.merged-cycle-tags .tag-btn{font-size:9px;padding:0 4px}
.range-reset{color:#2b5a88;cursor:pointer;text-decoration:underline;font-size:10px;margin-left:4px}
td.cell.blank.ext-start,td.cell.blank.ext-end{cursor:pointer}
td.cell.blank.ext-start:hover,td.cell.blank.ext-end:hover{background:#f0f6fc!important;box-shadow:inset 0 0 0 1px #7fa5c9}
td.cell.span{width:auto;min-width:0;max-width:none}
.monthpop{min-width:230px}
.month-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:4px;max-height:240px;overflow:auto}
.month-grid button{border:1px solid #c6d2de;background:#fff;border-radius:3px;padding:2px 4px;
                   cursor:pointer;font-size:11px;color:#22303e}
.month-grid button:hover{background:#eef3f8}
.month-grid button.active{background:#d98a2b;color:#fff;border-color:#d98a2b}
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
#poolmodal{position:fixed;inset:0;z-index:93;display:none;background:rgba(20,35,50,.45);
           align-items:center;justify-content:center;padding:16px}
#poolmodal.open{display:flex}
.poolbox{background:#fff;border-radius:8px;box-shadow:0 12px 40px rgba(10,25,40,.35);
         width:min(500px,94vw);max-height:78vh;display:flex;flex-direction:column;overflow:hidden}
.poolhead{display:flex;align-items:center;gap:10px;padding:10px 14px;border-bottom:1px solid #dde4ec;
          font-size:13.5px;font-weight:700;color:#1b2b3b}
.poolhead button{margin-left:auto;border:1px solid #c6d2de;background:#fff;border-radius:4px;
                 width:28px;height:26px;cursor:pointer;color:#22303e;font-size:14px;line-height:1}
.poolhead button:hover{background:#eef3f8}
#pool-imgwrap{flex:1 1 auto;min-height:220px;overflow:auto;background:#fbfdff;padding:12px;
              display:flex;flex-direction:column;align-items:center;gap:14px}
.pool-section{width:100%;display:flex;flex-direction:column;align-items:center;gap:6px}
.pool-secbar{width:100%;display:flex;align-items:center;gap:8px;font-size:12px;font-weight:700;color:#1b2b3b}
.pool-secbar .pool-btns{margin-left:auto;display:flex;gap:6px}
.pool-secbar button{border:1px solid #c6d2de;background:#fff;color:#254762;border-radius:4px;
                    padding:3px 8px;cursor:pointer;font-size:11.5px;font-weight:600}
.pool-secbar button.primary{border-color:#1d6aa8;background:#1d6aa8;color:#fff}
.pool-secbar button:hover{background:#eef3f8}
.pool-secbar button.primary:hover{background:#16568a;border-color:#16568a}
#pool-canvas-pos,#pool-canvas-neg{display:block;background:#fff;border:1px solid #e3e9ef;border-radius:4px;
             max-width:100%;height:auto;box-shadow:0 1px 6px rgba(10,25,40,.06)}
.poolfoot{display:flex;align-items:center;gap:8px;padding:8px 14px;border-top:1px solid #dde4ec;
          color:#7b8b9c;font-size:11px}
.poolfoot .pool-btns{margin-left:auto;display:flex;gap:6px}
.poolfoot button{border:1px solid #c6d2de;background:#fff;color:#254762;border-radius:4px;
                 padding:4px 10px;cursor:pointer;font-size:12px;font-weight:600}
.poolfoot button.primary{border-color:#1d6aa8;background:#1d6aa8;color:#fff}
.poolfoot button:hover{background:#eef3f8}
.poolfoot button.primary:hover{background:#16568a;border-color:#16568a}
tr.sent-row>td{padding:0!important;border:0;background:#f6f9fc;
              position:sticky;top:var(--sent-top,44px);z-index:5}
#sent-panel{display:none;width:max-content;min-width:100%;position:sticky;left:0;
            background:#f6f9fc;border-bottom:2px solid #c9d9e8}
#sent-panel.open{display:block}
#sent-body{width:max-content;min-width:0}
table.sent-table{border-collapse:separate;border-spacing:0;table-layout:fixed;margin:0;min-width:0;
                 box-shadow:none;
                 width:calc(var(--name-w) + var(--sent-days,23) * var(--col-w));font-size:10.5px}
.sent-table tr{height:19px}
.sent-table th,.sent-table td{height:19px;padding:1px 5px;font-size:10.5px;line-height:1.2;
                              border-right:1px solid #dce5ee;
                              border-bottom:1px solid #e5edf5;white-space:nowrap;
                              overflow:hidden;text-overflow:ellipsis;box-sizing:border-box}
.sent-table th.st-metric{position:sticky;left:0;z-index:6;width:var(--name-w);min-width:var(--name-w);
                         background:#eaf2fa;color:#1b2b3b;text-align:left;font-weight:700}
.sent-table th.st-metric .st-bar{display:inline-block;width:3px;height:10px;margin-right:5px;
                                 vertical-align:middle;border-radius:1px}
.sent-table th.st-date{width:var(--col-w);min-width:var(--col-w);max-width:var(--col-w);
                       background:#eaf2fa;color:#254762;text-align:center;font-weight:700;cursor:pointer}
.sent-table th.st-date:hover{background:#d6e8fa}
.sent-table td.st-val{width:var(--col-w);min-width:var(--col-w);max-width:var(--col-w);
                      text-align:right;color:#1b2b3b;font-variant-numeric:tabular-nums}
.sent-table td.st-val .st-chg{font-size:9px;margin-left:3px}
.sent-table td.st-val.has-kline{cursor:pointer}
.sent-table td.st-val.has-kline:hover{background:#e4eef8;box-shadow:inset 0 0 0 1px #7fb0d8}
.sent-table .st-nodata{padding:8px 10px;color:#7b8b9c}
.mk-detail{display:none;margin:6px 8px 8px;background:#f6f9fc;border:1px solid #dce5ee;border-radius:6px;
           padding:7px 9px;max-height:140px;overflow:auto}
.mk-detail.open{display:block}
.mk-detail-title{font-size:11.5px;font-weight:700;color:#1b2b3b;margin-bottom:6px}
.mk-detail-names{display:flex;flex-wrap:wrap;gap:5px}
.sent-chip{font-size:11px;padding:2px 6px;border-radius:3px;background:#f1f5f9;color:#2b4359;
           border:1px solid #dce5ee;cursor:pointer}
.sent-chip:hover{background:#e4eef8;border-color:#7fb0d8}
.minkwin{position:fixed;z-index:88;display:none;width:min(700px,92vw);max-height:90vh;overflow:auto;
         background:#fff;border:1px solid #9fb8d0;border-radius:7px;box-shadow:0 12px 36px rgba(10,25,40,.28)}
.minkwin.open{display:block}
#stockmodal{z-index:89;width:min(540px,max(320px,38vw))}
.minkwin .mk-head{display:flex;align-items:center;gap:8px;padding:6px 10px;background:#eaf2fa;
                  border-bottom:1px solid #c9d9e8;cursor:move;user-select:none;
                  font-size:12.5px;font-weight:700;color:#1b2b3b}
.minkwin .mk-sub{font-size:11px;font-weight:400;color:#5a7085;margin-left:auto}
.minkwin .mk-close{border:1px solid #c6d2de;background:#fff;border-radius:4px;padding:1px 7px;
                   cursor:pointer;font-size:12px;color:#22303e}
.minkwin .mk-close:hover{background:#eef3f8}
.minkwin .mk-legend{display:flex;gap:10px;flex-wrap:wrap;padding:3px 10px;font-size:10.5px;
                    color:#5a7085;background:#f8fafc;border-bottom:1px solid #e3ebf3}
.minkwin .mk-body{position:relative;padding:4px 6px 6px}
.minkwin canvas{display:block;width:100%;height:330px}
#stockmodal canvas{height:270px}
.minkwin .mk-hover{position:absolute;display:none;pointer-events:none;z-index:2;
                   background:rgba(20,35,50,.9);color:#fff;border-radius:4px;padding:5px 8px;
                   font-size:11px;line-height:1.5;white-space:nowrap;box-shadow:0 3px 10px rgba(0,0,0,.2)}
thead th.col-date{cursor:pointer}
thead th.col-date:hover{background:#e8f1fa}
thead th.col-date.sent-active{background:#d6e8fa;color:#0f4c81}
.cl-ops{margin:0;padding-left:20px;color:#3d4d5d;font-size:12px;line-height:1.75}
.cl-ops li{margin:2px 0}
.kmodal{position:fixed;inset:0;z-index:80;display:none;background:rgba(20,35,50,.45);
        align-items:center;justify-content:center;padding:16px}
.kmodal.open{display:flex}
.kbox{background:#fff;border-radius:8px;box-shadow:0 12px 40px rgba(10,25,40,.35);
      width:min(1080px,96vw);max-height:94vh;display:flex;flex-direction:column;overflow:hidden}
.khead{display:flex;align-items:center;gap:10px;padding:9px 14px;border-bottom:1px solid #dde4ec;flex-wrap:wrap}
.khead h2{font-size:15px;margin:0;color:#1b2b3b;white-space:nowrap}
.khead .kinfo{color:#66788a;font-size:12px}
.ktools{margin-left:auto;display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.kstock-chip{display:inline-flex;align-items:center;gap:4px;font-size:11px;padding:2px 6px;
  border:1px solid #c6d2de;border-radius:10px;background:#fff;cursor:pointer;color:#22303e}
.kstock-chip:hover{background:#eef3f8}
.kstock-chip i{display:inline-block;width:9px;height:9px;border-radius:50%}
.kstock-chip.primary{font-weight:700;box-shadow:0 0 0 1px #7fa5c9}
.ktools select,.ktools button{font-size:12px;border:1px solid #c6d2de;background:#fff;
        border-radius:4px;padding:3px 7px;color:#22303e;cursor:pointer}
.ktools select:hover,.ktools button:hover{background:#eef3f8}
.ktools button.active{background:#dceaf7;border-color:#7fa5c9;font-weight:700}
.kmerge{display:inline-flex;align-items:center;gap:4px;flex-wrap:wrap}
.kmerge-label{font-size:12px;color:#66788a}
.kmerge-item{display:inline-flex;align-items:center;gap:3px;font-size:12px;padding:2px 8px;
        border:1px solid #c6d2de;border-radius:10px;background:#fff;cursor:pointer;color:#22303e;user-select:none}
.kmerge-item:hover{background:#eef3f8}
.kmerge-item.checked{background:#dceaf7;border-color:#7fa5c9;font-weight:700}
.kmerge-item input{margin:0;cursor:pointer}
.kclose{margin-left:0;border:1px solid #c6d2de;background:#fff;border-radius:4px;
        width:28px;height:26px;cursor:pointer;font-size:14px;line-height:1;color:#22303e}
.kclose:hover{background:#eef3f8}
.klegend{display:flex;gap:14px;flex-wrap:wrap;padding:6px 14px 0;font-size:11px;color:#4c5d6e}
.klegend i{display:inline-block;width:14px;height:2px;vertical-align:middle;margin-right:4px}
.kbody{position:relative;padding:4px 10px 10px}
#kcanvas{width:100%;height:min(62vh,520px);display:block}
#khover{position:fixed;display:none;pointer-events:none;background:rgba(255,255,255,.97);
        border:1px solid #c4d1de;border-radius:5px;padding:7px 9px;font-size:11px;
        line-height:1.55;box-shadow:0 4px 14px rgba(20,40,60,.18);z-index:90}

/* ===== 主题美化（不改动功能结构，仅覆盖视觉样式） ===== */
:root{
  --brand:#1f5c99; --brand-2:#2f7fc1; --brand-dark:#223a52;
  --accent:#e08a1e; --surface-2:#f3f7fb; --line:#dde5ee;
}
body{
  background:linear-gradient(180deg,#e9f0f8 0,#f6f8fb 240px,#f3f6fa 100%);
  color:#1f2d3d;
  -webkit-font-smoothing:antialiased;
}
header{
  background:linear-gradient(180deg,#ffffff 0%,#f8fbfe 100%);
  border-bottom:1px solid var(--line);
  box-shadow:0 2px 12px rgba(20,40,60,.08);
  padding:11px 18px 8px;
  gap:8px 10px;
}
header h1{
  font-size:19px;font-weight:800;letter-spacing:1.5px;color:#16344f;
  position:relative;padding-left:15px;margin-right:4px;
}
header h1::before{
  content:"";position:absolute;left:0;top:50%;width:5px;height:20px;
  transform:translateY(-50%);border-radius:3px;
  background:linear-gradient(180deg,#e9a13a,#c9492f);
}
.meta{
  background:var(--surface-2);border:1px solid #e2eaf3;border-radius:999px;
  padding:2px 10px;color:#66788a;font-size:11.5px;line-height:1.7;
}
.toolbar{margin-left:auto;display:flex;align-items:center;gap:6px;flex-wrap:wrap;font-size:12px}
.toolbar button,.date-range button,.changelog-btn,.refresh-btn{
  border:1px solid #cfdbe8;background:#fff;border-radius:999px;padding:4px 11px;
  cursor:pointer;color:#2a445e;font-size:12px;line-height:1.4;white-space:nowrap;
  transition:background .15s,border-color .15s,box-shadow .15s,color .15s;
}
.toolbar button:hover,.date-range button:hover,.changelog-btn:hover,.refresh-btn:hover{
  background:#eaf3fb;border-color:#9dbcd9;color:#153c5e;
  box-shadow:0 1px 4px rgba(30,70,110,.12);
}
.toolbar input[type=search]{
  border:1px solid #cfdbe8;border-radius:999px;padding:5px 12px;width:168px;
  background:#fff;outline:none;transition:border-color .15s,box-shadow .15s;
}
.toolbar input[type=search]:focus,.date-range input[type=date]:focus{
  border-color:#5c93c8;box-shadow:0 0 0 3px rgba(63,130,196,.15);
}
.toolbar input[type=range]{width:132px;accent-color:var(--brand-2);vertical-align:middle}
.date-range{
  display:flex;align-items:center;gap:5px;font-size:12px;white-space:nowrap;
  background:var(--surface-2);border:1px solid #dfe8f1;border-radius:999px;
  padding:3px 9px;color:#3f556c;
}
.date-range input[type=date]{
  border:1px solid #cfdbe8;border-radius:7px;padding:2px 6px;font-size:11.5px;
  background:#fff;color:#26394c;
}
.dr-sep{color:#9bafc2}
.refresh-btn{
  background:linear-gradient(180deg,#2f7fc1,#23639a);border-color:#1f5a8d;
  color:#fff!important;font-weight:700;box-shadow:0 1px 5px rgba(31,90,145,.28);
}
.refresh-btn:hover{background:linear-gradient(180deg,#3a8bd0,#286ca6);color:#fff;border-color:#1f5a8d}
.refresh-btn.loading{opacity:.82;cursor:progress}
.changelog-btn{background:#f7fafd}
.changelog-btn .cl-ver{color:#7b8b9c;font-size:11px;font-variant-numeric:tabular-nums}
.record-status{color:#7b8b9c}
#record-link{border-color:#7a97b3;color:#1b3a57;font-weight:600;background:#f2f8fe}
#koverlay-btn{background:#eef8f2;border-color:#8cc4a4;color:#19623f;font-weight:600}
#koverlay-btn.active{background:#1d7a4f;border-color:#1d7a4f;color:#fff}
#koverlay-btn:hover{border-color:#5fa77a;background:#e2f4e9}
#koverlay-btn.active:hover{background:#186a44;color:#fff}
#pool-btn{background:#eef5fc;border-color:#a8c6e2;color:#174b78;font-weight:600}
#pool-btn:hover{background:#dfeefb;border-color:#7fa9d0}
#pool-btn.active{background:#1d6aa8;border-color:#1d6aa8;color:#fff}
#st-toggle{background:#fdf3e7;border-color:#e0b07a;color:#8a4b0f;font-weight:600}
#st-toggle.active{background:#b45309;border-color:#b45309;color:#fff}
#st-toggle:hover{border-color:#d69a52;background:#fbe8d3}
#st-toggle.active:hover{background:#97440a;color:#fff}
.wrap{flex:1 1 auto;min-height:0;overflow:auto;max-height:none;padding:0 0 34px;background:#f5f7fa}
.wrap::-webkit-scrollbar,.hscroll::-webkit-scrollbar,.clbody::-webkit-scrollbar{height:12px;width:12px}
.wrap::-webkit-scrollbar-track,.hscroll::-webkit-scrollbar-track,.clbody::-webkit-scrollbar-track{background:#e8eef5}
.wrap::-webkit-scrollbar-thumb,.hscroll::-webkit-scrollbar-thumb,.clbody::-webkit-scrollbar-thumb{
  background:#a7b9cc;border-radius:8px;border:2px solid #e8eef5;
}
.wrap::-webkit-scrollbar-thumb:hover,.hscroll::-webkit-scrollbar-thumb:hover{background:#8aa1b8}
table{border-radius:10px;margin:10px 0 0 12px;box-shadow:0 4px 18px rgba(20,45,75,.10);background:#fff}
thead th{
  background:linear-gradient(180deg,#2b4763,#223a52);color:#eef4fb;
  height:46px;font-size:11.5px;letter-spacing:.2px;border-color:#3b5976;
}
th.col-date small{color:#b9cde0;font-size:10px}
th.col-date.is-entry{background:linear-gradient(180deg,#3a6d9c,#2f5d88)}
tbody tr{height:34px}
tbody td.col-name{
  background:linear-gradient(90deg,#f8fbfe,#eef4fa);
  border-right:1px solid #c3d2e1;padding-left:9px;
}
tbody tr.desc-row:hover td.col-name.clickable{background:linear-gradient(90deg,#e8f2fb,#e2eefa)}
tbody td.col-total{
  background:linear-gradient(270deg,#fbfdff,#f2f7fc);
  border-left:1px solid #c3d2e1;
}
tbody td.cell{transition:filter .1s}
tbody tr.desc-row:hover td.cell:not(.blank){filter:brightness(.985)}
td.blank{background:#fbfdff!important}
.stock-name{line-height:1.3;color:#16344f}
.merged-flag{
  font-size:10px;line-height:1.2;padding:1px 6px;border-radius:8px;
  background:#d98a2b;color:#fff;font-weight:600;white-space:nowrap;
}
.merge-hint{
  font-size:10px;line-height:1.2;padding:1px 5px;border-radius:8px;
  border:1px dashed #9bb4cc;background:#f2f8fe;color:#4a6d8f;font-weight:400;white-space:nowrap;
}
#tip{border-radius:10px;border-color:#c9d8e8;box-shadow:0 8px 24px rgba(15,35,60,.2);padding:10px 12px}
.tagpop{border-radius:10px;border-color:#c9d8e8;box-shadow:0 10px 28px rgba(15,35,60,.22)}
.hscroll{background:#e3ebf4;border-top:1px solid #cbd8e5}
.hscroll::-webkit-scrollbar-track{background:#e3ebf4}
#clmodal,.kmodal{background:rgba(15,30,48,.5);backdrop-filter:blur(3px)}
.clbox,.kbox{
  border-radius:14px;box-shadow:0 18px 50px rgba(8,22,40,.45);border:1px solid #d7e2ee;
}
.clhead{padding:12px 16px;background:linear-gradient(180deg,#f8fbfe,#eef4fa);border-bottom:1px solid #dbe5ef}
.clhead h2{font-size:16px;font-weight:800;color:#17344f}
.clclose,.kclose{border-radius:8px;border-color:#cfdbe8}
.clclose:hover,.kclose:hover{background:#eaf3fb;border-color:#9dbcd9}
.khead{
  padding:12px 16px;gap:8px 10px;flex-wrap:wrap;
  background:linear-gradient(180deg,#f8fbfe,#eef4fa);border-bottom:1px solid #dbe5ef;
}
.khead h2{font-size:16px;font-weight:800;color:#17344f}
.ktools select,.ktools button{
  border-radius:999px;padding:4px 10px;border-color:#c9d8e7;color:#28445e;font-size:12px;
}
.ktools select:hover,.ktools button:hover{background:#eaf3fb;border-color:#9dbcd9}
.ktools button.active{background:#1d6aa8;border-color:#1d6aa8;color:#fff;font-weight:700}
.kmerge-item{border-radius:999px;border-color:#c9d8e7;color:#28445e;padding:3px 9px}
.kmerge-item:hover{background:#eaf3fb;border-color:#9dbcd9}
.kmerge-item.checked{background:#1d6aa8;border-color:#1d6aa8;color:#fff;font-weight:700}
.klegend{padding:8px 16px 0;color:#4d6075;gap:8px 14px;font-size:11px}
.kbody{padding:6px 12px 12px}
#kcanvas{background:#fff;border:1px solid #e4ecf5;border-radius:10px}
#khover{
  border-radius:10px;border-color:#c9d8e8;box-shadow:0 8px 26px rgba(15,35,60,.22);
  padding:9px 12px;font-size:11.5px;line-height:1.6;max-width:520px;
}
.ktip-note{font-size:11px;color:#8a6a3a}
.ktip-reason{color:#9a4d00;font-weight:600}
.kstock-chip{border-radius:999px;border-color:#cbd9e7;background:#fff;padding:2px 8px}
.kstock-chip:hover{background:#eaf3fb;border-color:#9dbcd9}
.kstock-chip.primary{box-shadow:0 0 0 1.5px #7fa5c9;background:#f3f9ff}
#kstock-bar{margin-left:0;padding:6px 16px 0;gap:6px}
#kstock-bar select{
  font-size:12px;border:1px solid #cfdbe8;border-radius:999px;padding:3px 9px;
  background:#fff;color:#28445e;cursor:pointer;max-width:220px;
}
#toast{
  position:fixed;left:50%;bottom:34px;transform:translate(-50%,14px);z-index:120;
  max-width:82vw;background:rgba(22,40,60,.94);color:#f2f7fc;font-size:12.5px;
  padding:9px 18px;border-radius:999px;box-shadow:0 8px 24px rgba(10,25,40,.3);
  opacity:0;pointer-events:none;transition:opacity .2s,transform .2s;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}
#toast.show{opacity:1;transform:translate(-50%,0)}
#upd-progress{
  position:fixed;left:50%;bottom:82px;transform:translate(-50%,14px);z-index:130;
  width:min(430px,86vw);background:rgba(18,36,55,.96);color:#f2f7fc;
  padding:12px 16px 11px;border-radius:14px;box-shadow:0 10px 30px rgba(10,25,40,.35);
  opacity:0;pointer-events:none;transition:opacity .2s,transform .2s;
}
#upd-progress.show{opacity:1;transform:translate(-50%,0)}
.upd-head{display:flex;justify-content:space-between;align-items:center;gap:10px;
  font-size:12.5px;font-weight:700;margin-bottom:7px}
#upd-stage{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#upd-pct{font-variant-numeric:tabular-nums;color:#9fd0ff;flex:none}
.upd-track{height:8px;border-radius:999px;background:rgba(255,255,255,.16);overflow:hidden}
#upd-fill{height:100%;width:0;border-radius:999px;
  background:linear-gradient(90deg,#3a96e0,#6fd0a0);transition:width .4s ease}
#upd-msg{margin-top:6px;font-size:11.5px;color:#cfe0f0;white-space:nowrap;
  overflow:hidden;text-overflow:ellipsis}
</style>
</head>
<body>
<header>
  <h1>龙图腾</h1>
  <button id="refresh-btn" class="refresh-btn" title="手动更新：调用本地更新服务补齐日线/涨停原因/跟踪池/看板，完成后自动刷新">⟳ 更新</button>
  <button id="changelog-btn" class="changelog-btn" title="查看更新日志">更新日志 <span class="cl-ver" id="cl-ver"></span></button>
  <div class="meta" id="meta"></div>
  <div class="meta" id="cutoff-meta"></div>
  <div class="toolbar">
    <div class="date-range" title="仅调整表格显示的日期范围，不改变股票与跟踪数据">显示范围
      <input type="date" id="start-date" title="显示范围的起始日期">
      <span class="dr-sep">~</span>
      <input type="date" id="end-date" title="显示范围的终止日期">
      <button data-range="30" title="从显示终止日往前共30个交易日">近30日</button>
      <button data-range="month" title="显示终止日所在月份的第一天">本月</button>
      <button id="month-btn" title="选择月份，显示范围自动调整为该月首日至最后一个交易日">月份 ▾</button>
    </div>
    <input type="search" id="filter" placeholder="筛选名称/代码">
    <label>列缩放 <input type="range" id="zoom" min="70" max="220" step="5" value="100">
      <span id="zoom-val">100%</span></label>
    <button id="zoom-out" title="缩小">−</button>
    <button id="zoom-in" title="放大">＋</button>
    <button id="zoom-reset">重置</button>
    <button id="koverlay-btn" title="按勾选顺序叠加所选股票的K线（第一只为相对超额基准）">叠加K线 (0)</button>
    <button id="st-toggle" title="一键隐藏所有 ST 与退市股（按最新交易日判定）">隐藏 ST/退市</button>
    <button id="pool-btn" title="弹出小窗口分别显示正反馈池/负反馈池两张「代码+名称」图片（可各自复制/下载，或复制仅名称文本）">在池股票</button>
    <button id="order-reset" title="清除自定义排序，恢复默认排序（入池日升序，同一入池日按入池时累计涨跌幅从大到小）">重置排序</button>
    <button id="record-link" title="关联 dashboard/操作记录.json，之后每次操作自动写回该文件（需 Chrome/Edge）">关联记录文件</button>
    <button id="record-export" title="下载操作记录.json，可用于备份或放到 dashboard/ 目录">导出记录</button>
    <button id="record-import" title="选择操作记录文件并应用其中全部设置">导入记录</button>
    <input type="file" id="record-file" accept=".json,application/json" hidden>
  </div>
  <div class="record-status" id="record-status"></div>
</header>
<div class="wrap" id="wrap"><div id="msg">加载数据中…</div></div>
<div id="sent-panel"><div id="sent-body"></div></div>
<div class="hscroll" id="hscroll" title="日期横向滚动"><div class="hscroll-inner" id="hscroll-inner"></div></div>
<div id="tip"></div>
<div id="toast"></div>
<div id="upd-progress" role="status" aria-live="polite">
  <div class="upd-head"><span id="upd-stage">正在更新…</span><span id="upd-pct">0%</span></div>
  <div class="upd-track"><div id="upd-fill"></div></div>
  <div id="upd-msg">正在连接本地更新服务…</div>
</div>
<div id="kdrop"></div>
<div id="kdrag"></div>
<div id="tagfilter-pop" class="tagpop"></div>
<div id="tagpick-pop" class="tagpop"></div>
<div id="month-pop" class="tagpop monthpop"></div>
__DATA_SCRIPTS__
<div id="kmodal" class="kmodal" role="dialog" aria-modal="true">
  <div class="kbox">
    <div class="khead">
      <h2 id="ktitle"></h2>
      <div class="kinfo" id="kinfo"></div>
      <div class="ktools" id="ktools"></div>
      <button class="kclose" id="kclose" title="关闭 (Esc)">✕</button>
    </div>
    <div class="klegend" id="klegend"></div>
    <div class="ktools" id="kstock-bar" style="margin-left:0;padding:5px 14px 0"></div>
    <div class="kbody"><canvas id="kcanvas"></canvas><div id="khover"></div></div>
  </div>
</div>
<div id="minkmodal" class="minkwin" role="dialog" aria-modal="false">
  <div class="mk-head" id="mk-drag"><span id="mk-title"></span>
    <span class="mk-sub" id="mk-sub"></span>
    <button class="mk-close" id="mk-close" title="关闭 (Esc)">✕</button></div>
  <div class="mk-legend" id="mk-legend"><span>红涨绿跌 · 成交量</span>
    <span><i style="display:inline-block;width:9px;height:2px;background:#d98a2b;vertical-align:middle;margin-right:3px"></i>MA5</span>
    <span><i style="display:inline-block;width:9px;height:2px;background:#3b82c4;vertical-align:middle;margin-right:3px"></i>MA10</span>
    <span><i style="display:inline-block;width:9px;height:2px;background:#8e5cc0;vertical-align:middle;margin-right:3px"></i>MA20</span>
    <span>虚线为所点日期 · 悬停查看日线详情</span></div>
  <div class="mk-body"><canvas id="mk-canvas"></canvas><div id="mk-hover"></div></div>
  <div class="mk-detail" id="mk-detail"></div>
</div>
<div id="stockmodal" class="minkwin" role="dialog" aria-modal="false">
  <div class="mk-head" id="sm-drag"><span id="sm-title"></span>
    <span class="mk-sub" id="sm-sub"></span>
    <button class="mk-close" id="sm-close" title="关闭 (Esc)">✕</button></div>
  <div class="mk-legend" id="sm-legend"><span>个股日线 · 红涨绿跌 · 成交量</span>
    <span><i style="display:inline-block;width:9px;height:2px;background:#d98a2b;vertical-align:middle;margin-right:3px"></i>MA5</span>
    <span><i style="display:inline-block;width:9px;height:2px;background:#3b82c4;vertical-align:middle;margin-right:3px"></i>MA10</span>
    <span><i style="display:inline-block;width:9px;height:2px;background:#8e5cc0;vertical-align:middle;margin-right:3px"></i>MA20</span>
    <span>虚线为明细日期 · 悬停查看日线详情</span></div>
  <div class="mk-body"><canvas id="sm-canvas"></canvas><div id="sm-hover"></div></div>
</div>
<div id="poolmodal" role="dialog" aria-modal="true">
  <div class="poolbox">
    <div class="poolhead"><span id="pool-title">最新日期在池股票</span><button id="pool-close" title="关闭">✕</button></div>
    <div id="pool-imgwrap">
      <div class="pool-section">
        <div class="pool-secbar"><span id="pool-pos-label">正反馈池</span>
          <span class="pool-btns"><button id="pool-pos-download">下载图片</button>
          <button id="pool-pos-copy" class="primary">复制图片</button></span></div>
        <canvas id="pool-canvas-pos"></canvas>
      </div>
      <div class="pool-section">
        <div class="pool-secbar"><span id="pool-neg-label">负反馈池</span>
          <span class="pool-btns"><button id="pool-neg-download">下载图片</button>
          <button id="pool-neg-copy" class="primary">复制图片</button></span></div>
        <canvas id="pool-canvas-neg"></canvas>
      </div>
    </div>
    <div class="poolfoot"><span id="pool-hint">正反馈池与负反馈池各为一张独立图片</span>
      <span class="pool-btns"><button id="pool-copy-text">复制文本</button></span></div>
  </div>
</div>
<div id="clmodal" role="dialog" aria-modal="true">
  <div class="clbox">
    <div class="clhead"><h2>龙图腾 · 更新日志</h2><span class="cl-cur" id="clcur"></span><button class="clclose" id="clclose" title="关闭 (Esc)">✕</button></div>
    <div class="clbody" id="clbody"></div>
  </div>
</div>
<script>
let DATA=null, REASON={};
// 日线数据由同目录 data/daily_*.js 分块加载，HTML 本身不内嵌日线
const INLINE_DATA=(function(){
  const chunks=window.__DASH_CHUNKS__||[];
  const out=Object.assign({},chunks[0]||{});
  out.stocks=[];
  chunks.forEach(c=>{if(c&&Array.isArray(c.stocks)) out.stocks=out.stocks.concat(c.stocks);});
  return out;
})();
const DASHBOARD_VERSION=__VERSION__;
const CHANGELOG=__CHANGELOG__;
const INLINE_RECORD=__INLINE_RECORD__;
const HISTORY_KEY='longtutu_operation_history_v1';
const RECORD_CACHE_KEY='longtutu_record_v2';
const RECORD_FS_DB='longtutu_record_fs_v1';
const RECORD_HISTORY_LIMIT=300;
const RECORD_DEFAULT_DESC='龙图腾看板操作记录：保存排序、标签、自定义标签、标签筛选、搜索词、起止日期、多期合并与勾选合并方案、延伸范围、叠加K线勾选与纵轴口径、缩放等当前状态及最近操作历史；关联记录文件后由看板自动写回，也可导出/导入；生成/更新看板时自动读取。';
let OP_HISTORY=[], REPLAYING=false;
let MERGED=[], RANGE_EXT={}, MERGE_PLANS={}, OVERLAY_MODE='norm', HIDE_ST=false;
const SENTIMENT=window.__DASH_SENTIMENT__||{dates:[],items:{}};
const KLINES={dates:[],window:60,names:{},bars:{}};
let KLINE_CHUNK_STATE={loaded:0,loading:{}};
function absorbKlines(){
  const arr=window.__DASH_KLINES__||[];
  for(let i=KLINE_CHUNK_STATE.loaded;i<arr.length;i++){const p=arr[i]; if(!p)continue;
    if(!KLINES.dates.length&&p.dates)KLINES.dates=p.dates;
    if(p.window)KLINES.window=p.window;
    Object.assign(KLINES.names,p.names||{}); Object.assign(KLINES.bars,p.bars||{});}
  KLINE_CHUNK_STATE.loaded=arr.length;
}
function ensureKline(code){
  if(KLINES.bars[code]) return Promise.resolve(true);
  const file=(window.__KLINE_MANIFEST__||{})[code];
  if(!file) return Promise.resolve(false);
  if(!KLINE_CHUNK_STATE.loading[file]){
    KLINE_CHUNK_STATE.loading[file]=new Promise(resolve=>{
      const s=document.createElement('script');
      s.src=file; s.async=true;
      s.onload=()=>{absorbKlines(); resolve(true);};
      s.onerror=()=>resolve(false);
      document.head.appendChild(s);
    });
  }
  return KLINE_CHUNK_STATE.loading[file].then(()=>!!KLINES.bars[code]);
}
const IDXKLINES=(()=>{const out={dates:[],window:60,names:{},bars:{}};
  (window.__DASH_INDEX_KLINES__||[]).forEach(p=>{if(!p)return;
    if(!out.dates.length&&p.dates)out.dates=p.dates;
    if(p.window)out.window=p.window;
    Object.assign(out.names,p.names||{}); Object.assign(out.bars,p.bars||{});});
  return out;})();
const SENT_METRIC_INDEX={sh_index:'000001',avg_price:'880003',all_a:'880008',
  prev_zt:'880863',prev_lb:'880812',multi_board:'880785',prev_zb:'880874',
  prev_db:'880963',new_high:'880865',up_count:'880005',down_count:'880005',
  zt_count:'880006',dt_count:'880006',amount:'880001'};
const SENT_METRIC_DETAIL={prev_zt:'prev_zt',prev_lb:'prev_lb',prev_zb:'prev_zb',
  prev_db:'prev_db',multi_board:'multi_board',new_high:'new_high',zt_count:'zt',dt_count:'dt'};
const SENT_DETAIL_LABEL={zt:'当日涨停',dt:'当日跌停',zb:'当日炸板（曾涨停未封）',
  big_dd:'当日大幅回撤（≥7%）',new_high:'百日新高',prev_zt:'昨日涨停股今日表现',
  prev_lb:'昨日连板股今日表现',prev_zb:'昨日炸板股今日表现',
  prev_db:'昨日断板（昨日连板今日未涨停）',
  multi_board:'最近多板（近20个交易日涨停≥3次）',
  pool_pos:'在池正反馈',pool_neg:'在池负反馈'};
let SENT_OPEN=false, SENT_DATE='', SENT_FOLLOW_RANGE=true, SENT_DETAIL=null;
let MK=null, SMK=null;
const MK_UI={modal:'minkmodal',title:'mk-title',sub:'mk-sub',legend:'mk-legend',
  canvas:'mk-canvas',hover:'mk-hover',close:'mk-close',drag:'mk-drag'};
const SM_UI={modal:'stockmodal',title:'sm-title',sub:'sm-sub',legend:'sm-legend',
  canvas:'sm-canvas',hover:'sm-hover',close:'sm-close',drag:'sm-drag'};
let CURRENT_RECORD=null, FILE_HANDLE=null, FILE_PERMISSION='none';
let FILE_SAVE_TIMER=null, LAST_SAVE_ISO=null, LAST_FILE_SAVE_ISO=null;
const WD=['日','一','二','三','四','五','六'];
const HEX=__HEX__, FG=__FG__, BOLD=new Set(__BOLD__);
(function(){
  const s=document.createElement('style'); let css='';
  Object.keys(HEX).forEach(k=>{
    css+='td.c-'+k+'{background:'+HEX[k]+';color:'+FG[k]+'}';
    if(BOLD.has(k)) css+='td.c-'+k+'{font-weight:700}';
  });
  s.textContent=css; document.head.appendChild(s);
})();
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=p=>(p===null||p===undefined||Number.isNaN(p))?'':(p>0?'+':'')+Number(p).toFixed(2)+'%';

function nowStr(){
  const d=new Date(), p=n=>String(n).padStart(2,'0');
  return d.getFullYear()+'-'+p(d.getMonth()+1)+'-'+p(d.getDate())+' '+
    p(d.getHours())+':'+p(d.getMinutes())+':'+p(d.getSeconds());
}
function nowIso(){return new Date().toISOString();}
function nextUpdatedAt(){
  const now=Date.now();
  const prev=Date.parse((CURRENT_RECORD&&CURRENT_RECORD.updated_at)||'')||0;
  return new Date(now>prev?now:prev+1).toISOString();
}
function fmtClock(iso){
  const d=iso?new Date(iso):new Date();
  if(Number.isNaN(d.getTime())) return '';
  const p=n=>String(n).padStart(2,'0');
  return p(d.getHours())+':'+p(d.getMinutes())+':'+p(d.getSeconds());
}
function saveHistory(){try{localStorage.setItem(HISTORY_KEY,JSON.stringify(OP_HISTORY));}catch(e){}}
function normalizeHistory(arr){
  if(!Array.isArray(arr)) return [];
  return arr.filter(x=>x&&typeof x==='object'&&!Array.isArray(x));
}
function normalizeStringList(arr){
  return Array.isArray(arr)?arr.filter(x=>typeof x==='string'):[];
}
function defaultState(){
  return {order:[],tags:{},custom_tags:[],tag_filter:[],name_filter:'',start_date:null,end_date:null,data_end:null,
          merged:[],merge_plans:{},range_ext:{},zoom:100,selected_stocks:[],overlay_mode:'norm',hide_st:false};
}
function normalizeRangeExt(v){
  const out={};
  if(!v||typeof v!=='object'||Array.isArray(v)) return out;
  Object.keys(v).forEach(k=>{
    const item=v[k];
    if(!item||typeof item!=='object'||Array.isArray(item)) return;
    const rec={};
    if(typeof item.start==='string'&&item.start) rec.start=item.start;
    if(typeof item.end==='string'&&item.end) rec.end=item.end;
    if(rec.start||rec.end) out[k]=rec;
  });
  return out;
}
function normalizeMergePlans(v){
  const out={};
  if(!v||typeof v!=='object'||Array.isArray(v)) return out;
  Object.keys(v).forEach(code=>{
    const p=v[code];
    if(!p||typeof p!=='object'||Array.isArray(p)||!Array.isArray(p.ids)) return;
    const ids=Array.from(new Set(p.ids.filter(x=>Number.isInteger(x)&&x>0))).sort((a,b)=>a-b);
    if(ids.length<2) return;
    out[code]={ids, gap:'fill'};
  });
  return out;
}
function latestCycle(s){
  if(!s||!s.cycles||!s.cycles.length) return null;
  return s.cycles.slice().sort((a,b)=>a.entry_date.localeCompare(b.entry_date)||
    (a.pool_id-b.pool_id))[s.cycles.length-1];
}
function selectionStock(sel){
  if(!DATA) return null;
  const parts=String(sel||'').split('|');
  const s=DATA.stocks.find(x=>x.code===parts[0]);
  if(!s) return null;
  const c=(parts.length>1)?(s.cycles.find(x=>x.pool_id===Number(parts[1]))||latestCycle(s)):latestCycle(s);
  if(!c) return null;
  return {s,c,key:s.code+'|'+c.pool_id};
}
function normalizeSelection(arr){
  const out=[];
  if(!Array.isArray(arr)) return out;
  arr.forEach(item=>{
    const hit=selectionStock(item);
    if(hit&&!out.includes(hit.key)) out.push(hit.key);
  });
  return out;
}
function normalizeState(s){
  const out=defaultState();
  if(!s||typeof s!=='object'||Array.isArray(s)) return out;
  out.order=normalizeStringList(s.order);
  if(s.tags&&typeof s.tags==='object'&&!Array.isArray(s.tags)){
    Object.keys(s.tags).forEach(k=>{
      const v=s.tags[k];
      if(typeof v==='string'&&v) out.tags[k]=v.slice(0,10);
    });
  }
  out.custom_tags=normalizeStringList(s.custom_tags).filter(x=>x);
  out.tag_filter=normalizeStringList(s.tag_filter);
  out.name_filter=typeof s.name_filter==='string'?s.name_filter:'';
  out.start_date=(typeof s.start_date==='string'&&s.start_date)?s.start_date:null;
  out.end_date=(typeof s.end_date==='string'&&s.end_date)?s.end_date:null;
  out.data_end=(typeof s.data_end==='string'&&s.data_end)?s.data_end:null;
  out.merged=[];
  if(Array.isArray(s.merged)){
    s.merged.forEach(c=>{if(typeof c==='string'&&c&&!out.merged.includes(c)) out.merged.push(c);});
  }
  out.merge_plans=normalizeMergePlans(s.merge_plans);
  out.range_ext=normalizeRangeExt(s.range_ext);
  out.selected_stocks=normalizeSelection(s.selected_stocks);
  out.overlay_mode=s.overlay_mode==='price'?'price':'norm';
  out.hide_st=!!s.hide_st;
  const z=Number(s.zoom);
  out.zoom=(Number.isFinite(z)&&z>0)?Math.max(70,Math.min(220,Math.round(z/5)*5)):100;
  return out;
}
function defaultStartDate(){
  if(!DATA||!DATA.meta) return null;
  const ds=DATA.meta.dates||[];
  return ds.length?ds[Math.max(0,ds.length-30)]:null;
}
function defaultEndDate(){
  if(!DATA||!DATA.meta) return null;
  const cut=effectiveCutoff();
  const ds=DATA.meta.dates||[];
  return cut||(ds.length?ds[ds.length-1]:null);
}
function meaningfulState(s){
  if(!s) return false;
  const ds=defaultStartDate();
  const sd=!!(s.start_date&&ds&&s.start_date!==ds);
  const de=!!(s.end_date&&s.end_date!==defaultEndDate());
  return !!(s.order.length||Object.keys(s.tags).length||s.custom_tags.length||
    s.tag_filter.length||s.name_filter||Number(s.zoom)!==100||sd||de||
    s.merged.length||Object.keys(s.merge_plans||{}).length||
    Object.keys(s.range_ext||{}).length||
    (s.selected_stocks&&s.selected_stocks.length)||(s.overlay_mode&&s.overlay_mode!=='norm')||
    !!s.hide_st);
}
function collectState(){
  const inp=document.getElementById('filter');
  const sd=document.getElementById('start-date');
  const ed=document.getElementById('end-date');
  const zm=document.getElementById('zoom');
  return normalizeState({
    order:CUSTOM_ORDER.slice(),
    tags:Object.assign({},TAGS),
    custom_tags:CUSTOM_TAGS.slice(),
    tag_filter:TAG_FILTER.slice(),
    name_filter:inp?(inp.value||''):'',
    start_date:sd?sd.value:null,
    end_date:ed?ed.value:null,
    data_end:(DATA&&DATA.meta&&DATA.meta.data_end)||null,
    merged:MERGED.slice(),
    merge_plans:MERGE_PLANS,
    range_ext:RANGE_EXT,
    selected_stocks:SELECTED.slice(),
    overlay_mode:OVERLAY_MODE,
    hide_st:HIDE_ST,
    zoom:zm?Number(zm.value):100
  });
}
function saveLegacyState(){
  try{saveOrder(); saveTags(); saveCustomTags(); saveTagFilter();}catch(e){}
  const inp=document.getElementById('filter');
  try{localStorage.setItem(NAME_FILTER_KEY,inp?(inp.value||''):'');}catch(e){}
}
function applyState(raw){
  const s=normalizeState(raw);
  CUSTOM_ORDER=s.order.slice();
  TAGS=Object.assign({},s.tags);
  CUSTOM_TAGS=s.custom_tags.slice();
  TAG_FILTER=s.tag_filter.slice();
  MERGED=s.merged.slice();
  MERGE_PLANS=normalizeMergePlans(s.merge_plans);
  RANGE_EXT=normalizeRangeExt(s.range_ext);
  SELECTED=normalizeSelection(s.selected_stocks);
  OVERLAY_MODE=s.overlay_mode==='price'?'price':'norm';
  HIDE_ST=!!s.hide_st;
  syncStToggle();
  if(KSTATE&&KSTATE.mode==='overlay'){
    KSTATE.yMode=OVERLAY_MODE;
    renderKlineTools(); drawKline();
  }
  syncOverlayBtn();
  const inp=document.getElementById('filter'); if(inp) inp.value=s.name_filter;
  const sd=document.getElementById('start-date'); if(sd) sd.value=s.start_date||defaultStartDate()||'';
  let endVal=s.end_date||defaultEndDate()||'';
  // 看板数据已更新（data_end 变新）时，显示范围自动扩展到最新日期
  const curEnd=DATA&&DATA.meta&&DATA.meta.data_end;
  if(s.end_date&&s.data_end&&curEnd&&s.data_end<curEnd){
    endVal=defaultEndDate()||curEnd;
  }
  const ed=document.getElementById('end-date'); if(ed) ed.value=endVal;
  if(sd&&ed&&sd.value&&ed.value&&sd.value>ed.value) ed.value=sd.value;
  setZoom(s.zoom);
  saveLegacyState();
}
function resetStateFromDefaults(){
  CUSTOM_ORDER=[]; TAGS={}; CUSTOM_TAGS=[]; TAG_FILTER=[];
  MERGED=[]; MERGE_PLANS={}; RANGE_EXT={}; SELECTED=[]; OVERLAY_MODE='norm'; HIDE_ST=false;
  syncStToggle();
  syncOverlayBtn();
  const inp=document.getElementById('filter'); if(inp) inp.value='';
  const sd=document.getElementById('start-date');
  if(DATA&&sd){const ds=DATA.meta.dates; sd.value=ds[Math.max(0,ds.length-30)];}
  const ed=document.getElementById('end-date');
  if(ed) ed.value=defaultEndDate()||'';
  setZoom(100);
}
function applyOp(op){
  if(!op||typeof op!=='object') return;
  switch(op.type){
    case 'order_move':
    case 'order_set':
      if(Array.isArray(op.order)) CUSTOM_ORDER=op.order.filter(x=>typeof x==='string');
      break;
    case 'order_reset': CUSTOM_ORDER=[]; break;
    case 'tag_set':
      if(typeof op.key==='string'){
        if(op.tag) TAGS[op.key]=String(op.tag).slice(0,10); else delete TAGS[op.key];
      }
      break;
    case 'tag_clear': if(typeof op.key==='string') delete TAGS[op.key]; break;
    case 'custom_tag_add':
      if(typeof op.tag==='string'&&op.tag&&!CUSTOM_TAGS.includes(op.tag)) CUSTOM_TAGS.push(op.tag);
      break;
    case 'tag_filter_set':
      if(Array.isArray(op.tags)) TAG_FILTER=op.tags.filter(x=>typeof x==='string');
      break;
    case 'name_filter_set': {
      const inp=document.getElementById('filter'); if(inp) inp.value=typeof op.value==='string'?op.value:'';
      break;
    }
    case 'start_date_set': {
      const sd=document.getElementById('start-date'); if(sd&&typeof op.value==='string') sd.value=op.value;
      break;
    }
    case 'end_date_set': {
      const ed=document.getElementById('end-date'); if(ed&&typeof op.value==='string') ed.value=op.value;
      break;
    }
    case 'merge_set':
      if(typeof op.code==='string'&&op.code){
        if(op.merged){if(!MERGED.includes(op.code)) MERGED.push(op.code); delete MERGE_PLANS[op.code];}
        else {MERGED=MERGED.filter(x=>x!==op.code); delete MERGE_PLANS[op.code];}
      }
      break;
    case 'merge_plan_set':
      if(typeof op.code==='string'&&op.code){
        MERGED=MERGED.filter(x=>x!==op.code);
        const pn=normalizeMergePlans({[op.code]:op.plan||{}});
        if(pn[op.code]) MERGE_PLANS[op.code]=pn[op.code]; else delete MERGE_PLANS[op.code];
      }
      break;
    case 'range_ext_set':
      if(typeof op.key==='string'){
        const rn=normalizeRangeExt({[op.key]:op.range||{}});
        if(rn[op.key]) RANGE_EXT[op.key]=rn[op.key]; else delete RANGE_EXT[op.key];
      }
      break;
    case 'stock_select_set':
    case 'overlay_kline_open':
      if(Array.isArray(op.codes)) SELECTED=normalizeSelection(op.codes);
      break;
    case 'overlay_mode_set':
      OVERLAY_MODE=op.value==='price'?'price':'norm';
      if(KSTATE&&KSTATE.mode==='overlay'){
        KSTATE.yMode=OVERLAY_MODE;
        renderKlineTools(); drawKline();
      }
      break;
    case 'range_reset':
      if(typeof op.key==='string') delete RANGE_EXT[op.key];
      break;
    case 'zoom_set': if(typeof op.value==='number') setZoom(op.value); break;
    case 'hide_st_set': HIDE_ST=!!op.value; syncStToggle(); break;
  }
}
function stateFromHistory(arr){
  const keep=collectState();
  resetStateFromDefaults();
  REPLAYING=true;
  try{normalizeHistory(arr).forEach(applyOp);}finally{REPLAYING=false;}
  constrainDates();
  const out=collectState();
  applyState(keep);
  constrainDates();
  return out;
}
function legacyStateOps(){
  const ops=[];
  if(CUSTOM_ORDER.length) ops.push({type:'order_set', order:CUSTOM_ORDER.slice()});
  CUSTOM_TAGS.forEach(t=>ops.push({type:'custom_tag_add', tag:t}));
  Object.keys(TAGS).forEach(k=>{if(TAGS[k]) ops.push({type:'tag_set', key:k, tag:TAGS[k]});});
  if(TAG_FILTER.length) ops.push({type:'tag_filter_set', tags:TAG_FILTER.slice()});
  const inp=document.getElementById('filter');
  if(inp&&inp.value) ops.push({type:'name_filter_set', value:inp.value});
  const t=nowStr();
  return ops.map(op=>Object.assign({time:t},op));
}
function buildRecordObj(state,history,updatedAt,description){
  return {
    version:2,
    description:(typeof description==='string'&&description)?description:RECORD_DEFAULT_DESC,
    updated_at:updatedAt||null,
    state:normalizeState(state),
    history:normalizeHistory(history).slice(-RECORD_HISTORY_LIMIT)
  };
}
function buildRecord(updatedAt){
  return buildRecordObj(collectState(), OP_HISTORY, updatedAt,
    (CURRENT_RECORD&&CURRENT_RECORD.description)||RECORD_DEFAULT_DESC);
}
function normalizeRecord(obj){
  if(Array.isArray(obj)) obj={history:obj};
  if(!obj||typeof obj!=='object') return null;
  const history=normalizeHistory(obj.history||[]).slice(-RECORD_HISTORY_LIMIT);
  let state=null;
  if(obj.state&&typeof obj.state==='object'&&!Array.isArray(obj.state)){
    state=normalizeState(obj.state);
  }else if(history.length){
    state=stateFromHistory(history);
  }
  if(!state) return null;
  return {
    version:2,
    description:(typeof obj.description==='string'&&obj.description)?obj.description:RECORD_DEFAULT_DESC,
    updated_at:(typeof obj.updated_at==='string'&&obj.updated_at)?obj.updated_at:null,
    state,
    history
  };
}
function cacheCurrentRecord(rec){
  CURRENT_RECORD=rec;
  try{localStorage.setItem(RECORD_CACHE_KEY,JSON.stringify(rec));}catch(e){}
}
function pushOp(op){
  if(REPLAYING) return;
  OP_HISTORY.push(Object.assign({time:nowStr()},op));
  if(OP_HISTORY.length>RECORD_HISTORY_LIMIT) OP_HISTORY=OP_HISTORY.slice(-RECORD_HISTORY_LIMIT);
  saveHistory();
  scheduleRecordSave();
}
function updateRecordStatus(extra){
  const el=document.getElementById('record-status'); if(!el) return;
  let msg;
  if(FILE_HANDLE&&FILE_PERMISSION==='granted'){
    msg='记录文件「'+(FILE_HANDLE.name||'操作记录.json')+'」已关联：每次操作后自动写回'+
      (LAST_FILE_SAVE_ISO?(' · 最近写入 '+fmtClock(LAST_FILE_SAVE_ISO)):'');
  }else if(FILE_HANDLE){
    msg='记录文件「'+(FILE_HANDLE.name||'操作记录.json')+'」尚未授权写入：点击「关联记录文件」确认授权后自动保存';
  }else{
    msg='记录文件未关联：当前修改保存在本浏览器'+(LAST_SAVE_ISO?('（最近保存 '+fmtClock(LAST_SAVE_ISO)+'）'):'')+
      '；点击「关联记录文件」可自动写回 dashboard/操作记录.json';
  }
  if(extra) msg+=' · '+extra;
  el.textContent=msg;
}
function scheduleRecordSave(){
  const rec=buildRecord(nextUpdatedAt());
  cacheCurrentRecord(rec);
  LAST_SAVE_ISO=rec.updated_at;
  saveLegacyState(); saveHistory();
  updateRecordStatus();
  if(FILE_HANDLE&&FILE_PERMISSION==='granted'){
    if(FILE_SAVE_TIMER) clearTimeout(FILE_SAVE_TIMER);
    FILE_SAVE_TIMER=setTimeout(()=>{
      FILE_SAVE_TIMER=null;
      if(FILE_HANDLE&&FILE_PERMISSION==='granted') writeRecordToHandle(FILE_HANDLE, CURRENT_RECORD);
    },500);
  }
}
function idbOpen(){
  return new Promise((resolve,reject)=>{
    if(!('indexedDB' in window)){reject(new Error('浏览器不支持 IndexedDB')); return;}
    let req;
    try{req=indexedDB.open(RECORD_FS_DB,1);}catch(e){reject(e); return;}
    req.onupgradeneeded=()=>{const db=req.result; if(!db.objectStoreNames.contains('kv')) db.createObjectStore('kv');};
    req.onsuccess=()=>resolve(req.result);
    req.onerror=()=>reject(req.error||new Error('IndexedDB 打开失败'));
  });
}
function idbGet(key){
  return idbOpen().then(db=>new Promise((resolve,reject)=>{
    try{
      const tx=db.transaction('kv','readonly');
      const r=tx.objectStore('kv').get(key);
      r.onsuccess=()=>resolve(r.result||null);
      r.onerror=()=>reject(r.error);
    }catch(e){reject(e);}
  }));
}
function idbPut(key,val){
  return idbOpen().then(db=>new Promise((resolve,reject)=>{
    try{
      const tx=db.transaction('kv','readwrite');
      tx.objectStore('kv').put(val,key);
      tx.oncomplete=()=>resolve(true);
      tx.onerror=()=>reject(tx.error);
    }catch(e){reject(e);}
  }));
}
async function checkWritePermission(handle,request){
  if(!handle||typeof handle.queryPermission!=='function') return 'granted';
  try{
    let p=await handle.queryPermission({mode:'readwrite'});
    if(p!=='granted'&&request&&typeof handle.requestPermission==='function'){
      p=await handle.requestPermission({mode:'readwrite'});
    }
    return p;
  }catch(e){ return request?'denied':'prompt'; }
}
async function writeRecordToHandle(handle, rec){
  try{
    const perm=await checkWritePermission(handle,false);
    if(perm!=='granted'){FILE_PERMISSION=perm||'prompt'; updateRecordStatus(); return false;}
    const w=await handle.createWritable();
    await w.write(JSON.stringify(rec,null,2)+String.fromCharCode(10));
    await w.close();
    FILE_PERMISSION='granted';
    LAST_FILE_SAVE_ISO=nowIso();
    updateRecordStatus();
    return true;
  }catch(err){
    FILE_PERMISSION=(err&&err.name==='NotAllowedError')?'prompt':'error';
    updateRecordStatus('自动写入记录文件失败：'+((err&&err.message)||err));
    return false;
  }
}
async function syncWithRecordFile(handle){
  let fileRec=null, readErr=null;
  try{
    const file=await handle.getFile();
    const text=await file.text();
    if(text.trim()){
      let obj;
      try{obj=JSON.parse(text);}catch(e){throw new Error('不是有效的 JSON：'+e.message);}
      fileRec=normalizeRecord(obj);
      if(!fileRec||!fileRec.state) throw new Error('缺少有效的 state 或 history 字段');
    }
  }catch(err){readErr=err;}
  if(readErr){
    updateRecordStatus('读取「'+(handle.name||'记录文件')+'」失败：'+((readErr&&readErr.message)||readErr));
    return false;
  }
  const cur=CURRENT_RECORD||buildRecord(null);
  if(fileRec&&fileRec.state){
    const tf=Date.parse(fileRec.updated_at||'')||0;
    const tc=Date.parse(cur.updated_at||'')||0;
    const fileWins=(tf>tc)||(tf===tc&&meaningfulState(fileRec.state)&&!meaningfulState(cur.state));
    if(fileWins){
      OP_HISTORY=(fileRec.history||[]).slice(-RECORD_HISTORY_LIMIT);
      applyState(fileRec.state);
      constrainDates();
      CURRENT_RECORD=buildRecordObj(collectState(), OP_HISTORY, fileRec.updated_at, fileRec.description);
      cacheCurrentRecord(CURRENT_RECORD);
      LAST_SAVE_ISO=CURRENT_RECORD.updated_at;
      LAST_FILE_SAVE_ISO=null;
      saveLegacyState(); saveHistory();
      updateRecordStatus('已载入文件中的状态');
      render();
      return true;
    }
  }
  const ts=nowIso();
  CURRENT_RECORD=buildRecordObj(collectState(), OP_HISTORY, cur.updated_at||ts, cur.description);
  cacheCurrentRecord(CURRENT_RECORD);
  LAST_SAVE_ISO=CURRENT_RECORD.updated_at;
  saveLegacyState(); saveHistory();
  return await writeRecordToHandle(handle, CURRENT_RECORD);
}
async function restoreLinkedRecordFile(){
  if(!('indexedDB' in window)) return;
  let handle=null;
  try{handle=await idbGet('record');}catch(e){return;}
  if(!handle) return;
  FILE_HANDLE=handle;
  FILE_PERMISSION=await checkWritePermission(handle,false);
  if(FILE_PERMISSION==='granted'){
    await syncWithRecordFile(handle);
  }else{
    updateRecordStatus();
  }
}
async function linkRecordFile(){
  if(!window.showOpenFilePicker){
    alert('当前浏览器不支持直接关联本地文件（File System Access API，建议使用 Chrome 或 Edge）；可继续使用「导出记录」「导入记录」手动保存。');
    return;
  }
  try{
    if(FILE_HANDLE&&FILE_PERMISSION!=='granted'){
      const p=await checkWritePermission(FILE_HANDLE,true);
      if(p==='granted'){
        FILE_PERMISSION='granted';
        await syncWithRecordFile(FILE_HANDLE);
        return;
      }
    }
    const picked=await window.showOpenFilePicker({
      multiple:false,
      types:[{description:'操作记录 JSON', accept:{'application/json':['.json']}}]
    });
    const handle=Array.isArray(picked)?picked[0]:picked;
    if(!handle) return;
    const perm=await checkWritePermission(handle,true);
    if(perm!=='granted'){
      updateRecordStatus('未获得写入授权，无法自动保存到所选文件');
      return;
    }
    FILE_HANDLE=handle; FILE_PERMISSION='granted';
    try{await idbPut('record', handle);}catch(e){}
    await syncWithRecordFile(handle);
  }catch(err){
    if(err&&err.name==='AbortError') return;
    alert('关联记录文件失败：'+((err&&err.message)||err));
  }
}
function initOperationHistory(){
  let embedded=null, local=null;
  try{embedded=INLINE_RECORD?normalizeRecord(INLINE_RECORD):null;}catch(e){embedded=null;}
  try{
    const raw=localStorage.getItem(RECORD_CACHE_KEY);
    if(raw) local=normalizeRecord(JSON.parse(raw));
  }catch(e){local=null;}
  let chosen=null;
  if(embedded&&local){
    const te=Date.parse(embedded.updated_at||'')||0;
    const tl=Date.parse(local.updated_at||'')||0;
    chosen=(tl>te)?local:embedded;
  }else{
    chosen=local||embedded||null;
  }
  const legacyState=collectState();
  const legacyOps=legacyStateOps();
  if(!chosen){
    chosen=buildRecordObj(legacyState, [], null, RECORD_DEFAULT_DESC);
    OP_HISTORY=legacyOps;
  }else{
    OP_HISTORY=(chosen.history||[]).slice();
    if(!chosen.updated_at&&!meaningfulState(chosen.state)&&meaningfulState(legacyState)){
      chosen=buildRecordObj(legacyState, OP_HISTORY, null, chosen.description);
      if(!OP_HISTORY.length) OP_HISTORY=legacyOps;
    }
  }
  applyState(chosen.state);
  constrainDates();
  OP_HISTORY=normalizeHistory(OP_HISTORY).slice(-RECORD_HISTORY_LIMIT);
  CURRENT_RECORD=buildRecordObj(collectState(), OP_HISTORY, chosen.updated_at, chosen.description);
  LAST_SAVE_ISO=CURRENT_RECORD.updated_at;
  cacheCurrentRecord(CURRENT_RECORD);
  saveLegacyState(); saveHistory();
  updateRecordStatus();
  render();
  restoreLinkedRecordFile();
}

function syncHScroll(){
  const wrap=document.getElementById('wrap'), hs=document.getElementById('hscroll');
  document.getElementById('hscroll-inner').style.width=wrap.scrollWidth+'px';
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
function effectiveCutoff(){return clientCutoffDate();}
function activeDates(){
  const start=document.getElementById('start-date').value;
  const end=document.getElementById('end-date').value;
  const cut=effectiveCutoff();
  return DATA.meta.dates.filter(d=>(!start||d>=start)&&(!end||d<=end)&&(!cut||d<=cut));
}
function constrainDates(changed){
  if(!DATA) return;
  const ds=DATA.meta.dates;
  const first=ds[0];
  const cut=effectiveCutoff();
  const last=cut||ds[ds.length-1];
  const sd=document.getElementById('start-date'), ed=document.getElementById('end-date');
  let s=sd.value||first, e=ed.value||last;
  if(s<first) s=first;
  if(s>last) s=last;
  if(e<first) e=first;
  if(e>last) e=last;
  if(s>e){
    if(changed==='start') e=s;
    else s=e;
  }
  sd.value=s; ed.value=e;
  // 起止日期只限制在数据范围内，互不锁定，避免终止日期无法选择更早日期
  sd.min=first; sd.max=last;
  ed.min=first; ed.max=last;
}
function cycleEffRange(s,c){
  const key=cycleKey(s,c);
  const ext=RANGE_EXT[key]||{};
  let start=c.entry_date, end=c.exit_date;
  if(ext.start&&ext.start<start) start=ext.start;
  if(ext.end&&ext.end>end) end=ext.end;
  return {key,start,end,ext,hasExt:!!(ext.start||ext.end)};
}
function mergeInfo(s){
  if(!s||s.cycles.length<2) return null;
  const validIds=new Set(s.cycles.map(c=>c.pool_id));
  const clean=p=>{
    if(!p||!Array.isArray(p.ids)) return null;
    const ids=p.ids.filter(i=>validIds.has(i)).sort((a,b)=>a-b);
    return ids.length>=2?{ids,gap:'fill'}:null;
  };
  if(MERGE_PLANS[s.code]){
    const plan=clean(MERGE_PLANS[s.code]);
    if(plan) return plan;
  }
  if(MERGED.includes(s.code)) return {ids:s.cycles.map(c=>c.pool_id).sort((a,b)=>a-b),gap:'fill'};
  return null;
}
function pctOfDate(s,d,dayMap){
  const cell=dayMap&&dayMap[d];
  if(cell&&cell.pct!==null&&cell.pct!==undefined&&!Number.isNaN(Number(cell.pct))) return Number(cell.pct);
  const arr=s.daily&&s.daily[d];
  if(arr&&arr[1]!==null&&arr[1]!==undefined&&!Number.isNaN(Number(arr[1]))) return Number(arr[1]);
  return null;
}
function compoundPct(s,start,end,dayMap){
  if(!DATA||!start||!end) return null;
  let f=1, seen=0;
  DATA.meta.dates.forEach(d=>{
    if(d<start||d>end) return;
    const p=pctOfDate(s,d,dayMap);
    if(p!==null){f*=1+p/100;seen++;}
  });
  return seen?(f-1)*100:null;
}
function effectiveTotal(s,c,eff,dayMap){
  if(!eff||!eff.hasExt) return c.final_cum_pct;
  return compoundPct(s,eff.start,eff.end,dayMap||c.days);
}
function baseCloseFor(s,eff,dayMap,c){
  const dates=DATA.meta.dates, idx=dates.indexOf(eff.start);
  const baseDate=idx>0?dates[idx-1]:null;
  const bc=c.entry_prev_close;
  if(!baseDate||bc===null||bc===undefined) return bc;
  const bar=(c.bars||[]).find(b=>b[0]===baseDate);
  if(bar&&bar[4]!==null&&bar[4]!==undefined) return Math.round(bar[4]*100)/100;
  let f=1;
  if(eff.start<c.entry_date){
    dates.forEach(d=>{if(d>baseDate&&d<c.entry_date){
      const p=pctOfDate(s,d,dayMap); if(p!==null) f*=1+p/100;
    }});
    return Math.round(bc/f*100)/100;
  }
  dates.forEach(d=>{if(d>=c.entry_date&&d<=baseDate){
    const p=pctOfDate(s,d,dayMap); if(p!==null) f*=1+p/100;
  }});
  return Math.round(bc*f*100)/100;
}
function setMergePlan(code,ids,gap){
  if(!DATA||!code) return;
  const s=DATA.stocks.find(x=>x.code===code); if(!s) return;
  const pn=normalizeMergePlans({[code]:{ids:ids||[],gap:'fill'}});
  MERGED=MERGED.filter(x=>x!==code);
  if(pn[code]) MERGE_PLANS[code]=pn[code]; else delete MERGE_PLANS[code];
  hideTip();
  pushOp({type:'merge_plan_set', code, plan:pn[code]||null});
  render();
  if(KSTATE&&KSTATE.s.code===code){
    if(KSTATE.mode==='overlay') openKlineOverlay(KSTATE.selKeys||KSTATE.stocks.map(x=>x.code),KSTATE.yMode);
    else openKline(code,KSTATE.poolId);
  }
}
function dailyCell(s,d){
  const arr=s.daily&&s.daily[d];
  if(!arr) return null;
  const cell={desc:arr[0]||'',pct:arr[1],color:arr[2]||'n'};
  if(arr[3]) cell.reason=arr[3];
  return cell;
}
function cellTd(cell,kind,mark,s,d){
  const markCls=mark==='entry'?' is-entry':(mark==='exit'?' is-exit':'');
  const reasonAttr=(cell.reason?' data-code="'+esc(s.code)+'" data-date="'+esc(d)+'"':'');
  return '<td class="cell '+kind+' c-'+(cell.color||'n')+markCls+
    (cell.reason&&kind==='desc'?' has-reason':'')+'"'+reasonAttr+'>'+
    (kind==='desc'?esc(cell.desc):fmt(cell.pct))+'</td>';
}
function emitCells(cells,kind,s,dates){
  let html='', i=0;
  const n=cells.length;
  while(i<n){
    const x=cells[i];
    if(x.cell){
      html+=cellTd(x.cell,kind,x.mark,s,dates[i]);
      i++;
      continue;
    }
    const cls=x.ext?(' ext-'+x.ext.side):'';
    let j=i+1;
    while(j<n && !cells[j].cell){
      const c2=cells[j].ext?(' ext-'+cells[j].ext.side):'';
      if(c2!==cls) break;
      j++;
    }
    const span=j-i;
    html+='<td class="cell '+kind+' blank'+cls+(span>1?' span':'')+'"'+
      (span>1?' colspan="'+span+'"':'')+'></td>';
    i=j;
  }
  return html;
}

function syncOverlayBtn(){
  const b=document.getElementById('koverlay-btn');
  if(b){b.textContent='叠加K线 ('+SELECTED.length+')'; b.classList.toggle('active',SELECTED.length>0);}
}
function toggleStockSelection(code,checked,poolId){
  const s=DATA&&DATA.stocks.find(x=>x.code===code);
  const c=s&&(poolId?s.cycles.find(x=>x.pool_id===Number(poolId)):latestCycle(s));
  if(!c) return;
  const key=code+'|'+c.pool_id;
  SELECTED=SELECTED.filter(k=>k!==key);
  if(checked) SELECTED.push(key);
  syncOverlayBtn(); pushOp({type:'stock_select_set',codes:SELECTED.slice()});
}
function selCheckbox(s,poolId){
  const on=SELECTED.includes(s.code+'|'+poolId);
  return '<input type="checkbox" class="stock-sel" data-sel-code="'+esc(s.code)+
    '" data-sel-pool="'+poolId+'" data-sel-key="'+esc(s.code+'|'+poolId)+'"'+
    (on?' checked':'')+' title="勾选该期参与多股K线叠加（只叠加所选当期，按勾选顺序）">';
}
// ST/退市判定：最新交易日 isST 标记或退市标记，名称含 ST / 退兜底
function isStStock(s){
  const nm=String((s&&s.name)||'');
  return !!(s&&(s.is_st||s.is_delisted||/ST/i.test(nm)||/退/.test(nm)));
}
function syncStToggle(){
  const b=document.getElementById('st-toggle'); if(!b) return;
  b.textContent=HIDE_ST?'显示 ST/退市':'隐藏 ST/退市';
  b.classList.toggle('active',HIDE_ST);
  b.title=HIDE_ST?'当前已隐藏所有 ST 与退市股，点击恢复显示':'一键隐藏所有 ST 与退市股（按最新交易日判定）';
  syncPoolBtn();
}
function sortPctVal(r){
  const v=r.sort_pct;
  return (v===null||v===undefined||Number.isNaN(Number(v)))?-Infinity:Number(v);
}
// 默认排序：入池日升序；同一入池日按入池时累计涨跌幅从大到小（入池后涨跌不影响排序）
function defaultRowSort(a,b){
  return (a.sort_date||a.entry_date||'').localeCompare(b.sort_date||b.entry_date||'') ||
    (sortPctVal(b)-sortPctVal(a)) || String(a.s.code).localeCompare(String(b.s.code)) ||
    ((a.pool_id||0)-(b.pool_id||0));
}
// 最新日期仍在跟踪池的周期（不受搜索、标签、日期范围影响，仅跟随隐藏 ST/退市 开关）
function activePoolRows(){
  if(!DATA) return [];
  const end=DATA.meta.data_end||'';
  const out=[];
  DATA.stocks.forEach(s=>{
    s.cycles.forEach(c=>{
      if(c.entry_date<=end && c.exit_date>=end){
        out.push({s,c,sort_date:c.pool_entry_date||c.entry_date,sort_pct:c.entry_cum_pct,
                  pool_id:c.pool_id});
      }
    });
  });
  out.sort(defaultRowSort);
  return HIDE_ST?out.filter(r=>!isStStock(r.s)):out;
}
function syncPoolBtn(){
  const b=document.getElementById('pool-btn'); if(!b) return;
  const n=activePoolRows().length;
  b.textContent='在池股票 ('+n+')';
  b.title='最新日期仍在跟踪池的股票共 '+n+' 只（点击弹出正反馈池/负反馈池两张「代码+名称」图片，可分别复制/下载）';
}
function poolSections(){
  const rows=activePoolRows();
  return {
    pos:rows.filter(r=>r.c.feedback==='pos').map(r=>r.s.name),
    neg:rows.filter(r=>r.c.feedback!=='pos').map(r=>r.s.name),
  };
}
function poolNamesText(){
  const sec=poolSections(), nl=String.fromCharCode(10);
  return '正反馈池（'+sec.pos.length+' 只）'+nl+sec.pos.join(nl)+nl+nl+
         '负反馈池（'+sec.neg.length+' 只）'+nl+sec.neg.join(nl);
}
// 图片条目：6 位数字代码 + 名称（文本复制仍只用 poolSections 的纯名称）
function poolImageLabel(r){
  const digits=String(r.s.code||'').split('.').pop();
  return digits+' '+r.s.name;
}
function poolImageSections(){
  const rows=activePoolRows();
  return {
    pos:rows.filter(r=>r.c.feedback==='pos').map(poolImageLabel),
    neg:rows.filter(r=>r.c.feedback!=='pos').map(poolImageLabel),
  };
}
function drawPoolCanvas(cv,title,color,arr){
  const pad=12, cols=3, colW=156, rowH=26, titleH=30, top=10, bottom=10;
  const rows=Math.max(1,Math.ceil(arr.length/cols));
  const w=pad*2+cols*colW, h=top+bottom+titleH+rows*rowH;
  const scale=2;
  cv.style.width=w+'px'; cv.style.height=h+'px';
  cv.width=w*scale; cv.height=h*scale;
  const ctx=cv.getContext('2d');
  ctx.scale(scale,scale);
  ctx.fillStyle='#ffffff'; ctx.fillRect(0,0,w,h);
  ctx.textBaseline='middle';
  ctx.fillStyle=color; ctx.font='bold 14px "Microsoft YaHei","PingFang SC",sans-serif';
  ctx.fillText(title,pad+4,top+titleH/2);
  ctx.fillStyle='#d9e3ed'; ctx.fillRect(pad,top+titleH-2,w-pad*2,1);
  ctx.fillStyle='#1f3548'; ctx.font='14px "Microsoft YaHei","PingFang SC",sans-serif';
  if(!arr.length){ctx.fillText('（无）',pad+4,top+titleH+rowH/2);return;}
  arr.forEach((nm,i)=>{
    const col=i%cols, row=Math.floor(i/cols);
    ctx.fillText(String(nm),pad+col*colW+4,top+titleH+row*rowH+rowH/2);
  });
}
function renderPoolModal(){
  const sec=poolImageSections();
  const end=DATA&&DATA.meta?DATA.meta.data_end:'';
  document.getElementById('pool-title').textContent='最新在池股票 · '+end+
    ' · 正反馈 '+sec.pos.length+' / 负反馈 '+sec.neg.length+(HIDE_ST?'（已隐藏 ST/退市）':'');
  const posTitle='正反馈池（'+sec.pos.length+' 只 · 最近一次触板收盘涨停）';
  const negTitle='负反馈池（'+sec.neg.length+' 只 · 跌停/曾跌停/曾涨停炸板）';
  document.getElementById('pool-pos-label').textContent=posTitle;
  document.getElementById('pool-neg-label').textContent=negTitle;
  drawPoolCanvas(document.getElementById('pool-canvas-pos'),posTitle,'#a3342c',sec.pos);
  drawPoolCanvas(document.getElementById('pool-canvas-neg'),negTitle,'#2f6a1c',sec.neg);
}
function openPoolModal(){
  if(!DATA) return;
  renderPoolModal();
  document.getElementById('poolmodal').classList.add('open');
}
function closePoolModal(){document.getElementById('poolmodal').classList.remove('open');}

function render(){
  const wrap=document.getElementById('wrap');
  if(!DATA) return;
  const dates=activeDates(), stocks=DATA.stocks;
  const sd=document.getElementById('start-date'), ed=document.getElementById('end-date');
  const start=sd.value, end=ed.value;
  const kw=(document.getElementById('filter').value||'').trim().toLowerCase();
  const tfPass=tag=>TAG_FILTER.length?TAG_FILTER.includes(tag):tag!=='跟风';
  const shown=stocks.filter(s=>(!kw||s.name.toLowerCase().includes(kw)||s.code.toLowerCase().includes(kw)) &&
    !(HIDE_ST&&isStStock(s)));
  // 周期按起止日期隐藏：出池日早于起始日或入池日晚于终止日的周期不显示
  const rows=[];
  shown.forEach(s=>{
    const inc=[];
    s.cycles.forEach(c=>{
      if(start && c.exit_date < start) return;
      if(end && c.entry_date > end) return;
      const key=cycleKey(s,c);
      const cycleTag=TAGS[key]||'';
      // 未选择标签筛选时自动隐藏「跟风」；选择后按 OR 规则匹配所选标签
      if(!tfPass(cycleTag)) return;
      inc.push({s,c,key,cycleTag,entry_date:c.entry_date,sort_date:c.pool_entry_date||c.entry_date,
                sort_pct:c.entry_cum_pct,pool_id:c.pool_id});
    });
    if(!inc.length) return;
    const plan=mergeInfo(s);
    const picked=plan?inc.filter(it=>plan.ids.includes(it.c.pool_id)):[];
    if(picked.length>1){
      const rep=picked.slice().sort((a,b)=>a.c.entry_date.localeCompare(b.c.entry_date)||
        (a.c.pool_id-b.c.pool_id))[0];
      rows.push({kind:'merged',s,items:picked,plan,key:rep.key,
                 entry_date:rep.c.entry_date,sort_date:rep.c.pool_entry_date||rep.c.entry_date,
                 sort_pct:rep.c.entry_cum_pct,pool_id:rep.c.pool_id});
    }
    inc.forEach(it=>{
      if(!picked.some(x=>x.key===it.key)) rows.push(Object.assign({kind:'cycle'},it));
    });
  });
  const rank={}; CUSTOM_ORDER.forEach((k,i)=>{rank[k]=i;});
  rows.sort((a,b)=>{
    const ra=rank[a.key], rb=rank[b.key];
    if(ra!==undefined && rb!==undefined) return ra-rb;
    if(ra!==undefined) return -1;
    if(rb!==undefined) return 1;
    return defaultRowSort(a,b);
  });
  const tfLabel='标签筛选'+(TAG_FILTER.length?'('+TAG_FILTER.length+')':'')+' ▾';
  const latestByCode={};
  rows.forEach(r=>{latestByCode[r.s.code]=r.pool_id;});
  const allShownSel=Object.keys(latestByCode).length>0&&
    Object.keys(latestByCode).every(c=>SELECTED.includes(c+'|'+latestByCode[c]));
  const head=['<table><thead><tr><th class="col-name"><div class="th-name">'+
    '<div style="display:flex;align-items:center;justify-content:center"><input type="checkbox" id="sel-all"'+
    ' title="全选/取消当前筛选出的股票（用于叠加K线）"'+(allShownSel?' checked':'')+'><span>股票名称 / 代码</span></div>'+
    '<button id="tag-filter-btn" class="tag-filter-btn'+(TAG_FILTER.length?' active':'')+'" title="按标签筛选（可多选）">'+tfLabel+'</button></div></th>'];
  dates.forEach(d=>{
    const dt=new Date(d+'T00:00:00');
    head.push('<th class="col-date" data-sent-date="'+d+'" title="点击查看 '+d+' 的每日短线情绪数据">'+d+'<small>周'+WD[dt.getDay()]+'</small></th>');
  });
  head.push('<th class="col-total">自首个涨停起累计涨跌幅<br><small style="font-weight:400;color:#b9c8d8">（至最后在池交易日）</small></th></tr></thead><tbody>');
  const body=[];
  if(!rows.length){
    body.push('<tr><td id="msg" colspan="'+(dates.length+2)+'">没有匹配的股票（可调整名称搜索、点击表头「标签筛选」修改/清空筛选'+
      (HIDE_ST?'，或点击工具栏「显示 ST/退市」恢复 ST/退市股':'')+'）</td></tr>');
  }
  rows.forEach(row=>{
    const s=row.s;
    if(row.kind==='merged'){
      const items=row.items, plan=row.plan;
      const effs=items.map(it=>({it,eff:cycleEffRange(s,it.c)}));
      let spanStart=effs[0].eff.start, spanEnd=effs[0].eff.end;
      effs.forEach(x=>{
        if(x.eff.start<spanStart) spanStart=x.eff.start;
        if(x.eff.end>spanEnd) spanEnd=x.eff.end;
      });
      const dayMap={}, markMap={};
      items.forEach(it=>{
        Object.keys(it.c.days).forEach(d=>{
          dayMap[d]=it.c.days[d];
          if(d===it.c.entry_date) markMap[d]='entry';
          if(d===it.c.exit_date) markMap[d]='exit';
        });
      });
      const leftKey=effs.reduce((a,b)=>a.eff.start<=b.eff.start?a:b).it.key;
      const rightKey=effs.reduce((a,b)=>a.eff.end>=b.eff.end?a:b).it.key;
      // 合并块：各期有数据日用原跟踪明细，中间空档用日线补齐
      const cells=dates.map(d=>{
        let cell=dayMap[d];
        let mark=markMap[d]||'';
        if(!cell && d>=spanStart && d<=spanEnd) cell=dailyCell(s,d);
        if(!cell){
          let ext=null;
          if(s.daily&&s.daily[d]){
            if(d<spanStart) ext={side:'start'};
            else if(d>spanEnd) ext={side:'end'};
          }
          return {cell:null,mark:'',ext};
        }
        return {cell,mark,ext:null};
      });
      const tagBtns=items.map(it=>{
        const t=it.cycleTag||'';
        const cls='tag-btn'+(t?' has-tag '+tagClass(t):'');
        return '<button class="'+cls+'" data-code="'+esc(s.code)+'" data-pool="'+it.c.pool_id+
          '" title="设置第'+it.c.pool_id+'期标签（当前：'+(t?esc(t):'未设置')+'）">第'+it.c.pool_id+'期·'+
          esc(t||'标签')+'</button>';
      }).join('');
      const resetBtns=effs.filter(x=>x.eff.hasExt).map(x=>'<span class="range-reset" data-reset-key="'+
        esc(x.it.key)+'" title="恢复第'+x.it.c.pool_id+'期原始起止范围">第'+x.it.c.pool_id+'期还原范围</span>').join('');
      const ids=items.map(it=>it.c.pool_id);
      body.push('<tr class="desc-row" data-key="'+esc(row.key)+'" data-xstart="'+esc(leftKey)+
        '" data-xend="'+esc(rightKey)+'"><td class="col-name clickable" rowspan="2" title="点击查看第'+
        row.pool_id+'期K线，按住上下拖动调整顺序" data-code="'+esc(s.code)+'" data-pool="'+row.pool_id+'">'+
        '<span class="name-line">'+selCheckbox(s,row.pool_id)+'<span class="stock-name">'+esc(s.name)+'</span>'+
        '<span class="merged-flag" title="已合并为一行；点击股票名打开K线弹框，用期数多选框取消勾选即可拆分">合并</span></span>'+
        '<div class="merged-cycle-tags">'+tagBtns+resetBtns+'</div>'+
        '<small>'+esc(s.code)+' · 合并 '+items.length+' 期（第'+ids.join('、')+'期 · 空档补齐K线）</small></td>');
      body.push(emitCells(cells,'desc',s,dates));
      const mergedTotal=compoundPct(s,spanStart,spanEnd,dayMap);
      const totalLines=items.map(it=>{
        const eff=cycleEffRange(s,it.c);
        return '第'+it.c.pool_id+'期 '+esc(eff.start)+'→'+esc(eff.end)+
          ' '+fmt(effectiveTotal(s,it.c,eff,dayMap));
      }).join('<br>');
      body.push('<td class="col-total" rowspan="2"><span class="total-pct" style="color:'+
        (mergedTotal===null?'#888':(mergedTotal>=0?'#9c3029':'#2f6a1c'))+'">'+
        fmt(mergedTotal)+'</span><span class="total-meta">合并区间 '+esc(spanStart)+' → '+
        esc(spanEnd)+'（空档补齐K线）<br>'+
        totalLines+'</span></td></tr>');
      body.push('<tr class="pct-row" data-key="'+esc(row.key)+'" data-xstart="'+esc(leftKey)+
        '" data-xend="'+esc(rightKey)+'">');
      body.push(emitCells(cells,'pct',s,dates));
      body.push('</tr>');
      return;
    }
    // 每个跟踪周期独立占两行（形态描述行 + 涨跌幅行）
    const {c,key,cycleTag}=row;
    const eff=cycleEffRange(s,c);
    const total=effectiveTotal(s,c,eff,c.days);
    const periodTag=s.cycles.length>1?' · 第'+c.pool_id+'期':'';
    const tagCls='tag-btn'+(cycleTag?' has-tag '+tagClass(cycleTag):'');
    const tagBtn='<button class="'+tagCls+'" data-code="'+esc(s.code)+'" data-pool="'+c.pool_id+
      '" title="设置标签（当前：'+(cycleTag?esc(cycleTag):'未设置')+'）">'+
      esc(cycleTag||'标签')+'</button>';
    const mergeHint=s.cycles.length>1?'<span class="merge-hint" title="多期合并请点击股票名打开K线弹框操作">多期</span>':'';
    const resetBtn=eff.hasExt?'<span class="range-reset" data-reset-key="'+esc(key)+
      '" title="恢复该期原始起止范围">还原范围</span>':'';
    const cells=dates.map(d=>{
      let cell=c.days[d];
      let mark=cell?(d===c.entry_date?'entry':(d===c.exit_date?'exit':'')):'';
      if(!cell && d>=eff.start && d<=eff.end) cell=dailyCell(s,d);
      if(!cell){
        let ext=null;
        if(s.daily&&s.daily[d]){
          if(d<eff.start) ext={side:'start'};
          else if(d>eff.end) ext={side:'end'};
        }
        return {cell:null,mark:'',ext};
      }
      return {cell,mark,ext:null};
    });
    body.push('<tr class="desc-row" data-key="'+esc(key)+'"><td class="col-name clickable" rowspan="2" title="点击查看该跟踪期K线，按住上下拖动调整顺序" data-code="'+esc(s.code)+'" data-pool="'+c.pool_id+'"><span class="name-line">'+selCheckbox(s,c.pool_id)+'<span class="stock-name">'+esc(s.name)+'</span>'+tagBtn+mergeHint+'</span>'+
      '<small>'+esc(s.code)+periodTag+resetBtn+'</small></td>');
    body.push(emitCells(cells,'desc',s,dates));
    body.push('<td class="col-total" rowspan="2"><span class="total-pct" style="color:'+
      (total===null||total===undefined?'#888':(total>=0?'#9c3029':'#2f6a1c'))+'">'+
      fmt(total)+'</span><span class="total-meta">'+esc(eff.start)+' → '+esc(eff.end)+
      (eff.hasExt?'<br>已延伸范围 · 累计按新区间重算':'')+
      '<br>基准前收 '+esc(eff.hasExt?baseCloseFor(s,eff,c.days,c):c.entry_prev_close)+
      '</span></td></tr>');
    body.push('<tr class="pct-row" data-key="'+esc(key)+'">');
    body.push(emitCells(cells,'pct',s,dates));
    body.push('</tr>');
  });
  const st=wrap.scrollTop, sl=wrap.scrollLeft;
  const panelEl=document.getElementById('sent-panel');
  if(panelEl&&panelEl.parentNode) panelEl.parentNode.removeChild(panelEl);
  wrap.innerHTML=head.join('')+
    (SENT_OPEN?'<tr class="sent-row"><td colspan="999"><div class="sent-slot"></div></td></tr>':'')+
    body.join('')+'</tbody></table>';
  if(panelEl){const slot=SENT_OPEN?wrap.querySelector('.sent-slot'):null;
    (slot||document.body).appendChild(panelEl);}
  wrap.scrollTop=st; wrap.scrollLeft=sl;
  syncHScroll();
  const newStart=document.getElementById('start-date').value,
        newEnd=document.getElementById('end-date').value;
  const rangeChanged=!RENDERED_RANGE||RENDERED_RANGE.start!==newStart||RENDERED_RANGE.end!==newEnd;
  RENDERED_RANGE={start:newStart,end:newEnd};
  if(SENT_OPEN&&(rangeChanged||SENT_FOLLOW_RANGE)){SENT_FOLLOW_RANGE=true;SENT_DATE=newEnd;}
  renderSentiment();
}

const SENT_GROUPS=[
  ['市场量能与大盘',[
    ['amount','全A成交额(亿)','amt',null,'amount',null],
    ['amount_chg','成交额环比','pct',null,'amount',null],
    ['sh_index','上证指数','num','sh_index_pct','sh_index',null],
    ['avg_price','平均股价','num2','avg_price_pct','avg_price',null],
    ['all_a','全A等权','num','all_a_pct','all_a',null],
  ]],
  ['短线情绪指数（通达信官方）',[
    ['prev_zt','昨日涨停','num','prev_zt_pct','prev_zt','prev_zt'],
    ['prev_lb','昨日连板','num','prev_lb_pct','prev_lb','prev_lb'],
    ['multi_board','最近多板','num','multi_board_pct','multi_board',null],
    ['prev_zb','昨曾涨停','num','prev_zb_pct','prev_zb','prev_zb'],
    ['prev_db','昨日断板','num','prev_db_pct','prev_db',null],
    ['new_high','近期新高','num','new_high_pct','new_high','new_high'],
  ]],
  ['涨跌停与市场广度',[
    ['up_count','上涨家数','int',null,null,null],
    ['down_count','下跌家数','int',null,null,null],
    ['zt_count','涨停家数','int',null,'zt_count','zt'],
    ['dt_count','跌停家数','int',null,'dt_count','dt'],
    ['max_board','最高连板','int',null,null,'prev_lb'],
    ['big_dd_count','当日大幅回撤数','int',null,null,'big_dd'],
  ]],
  ['在池反馈与资金',[
    ['pool_pos','在池正反馈','int',null,null,'pool_pos'],
    ['pool_neg','在池负反馈','int',null,null,'pool_neg'],
    ['margin_balance','两融余额(亿)','amt',null,'margin_balance',null],
    ['float_mv','大盘流通市值(亿)','amt',null,'float_mv',null],
    ['margin_ratio','两融占流通市值(%)','pct2',null,'margin_ratio',null],
  ]],
];
function sentValFmt(kind,v){
  if(v===null||v===undefined||Number.isNaN(Number(v))) return '—';
  const n=Number(v);
  if(kind==='amt') return n.toLocaleString('zh-CN',{maximumFractionDigits:2});
  if(kind==='int') return Math.round(n).toLocaleString('zh-CN');
  if(kind==='num2') return n.toFixed(2);
  if(kind==='num') return n.toLocaleString('zh-CN',{maximumFractionDigits:2});
  if(kind==='pct') return (n>0?'+':'')+n.toFixed(2)+'%';
  if(kind==='pct2') return n.toFixed(3)+'%';
  return String(n);
}
function renderSentiment(){
  const panel=document.getElementById('sent-panel'); if(!panel) return;
  panel.classList.toggle('open',SENT_OPEN);
  document.querySelectorAll('th.col-date.sent-active').forEach(el=>el.classList.remove('sent-active'));
  if(!SENT_OPEN) return;
  const allDates=SENTIMENT.dates||[], GRP_COLORS=['#3b82c4','#d98a2b','#2f9e5a','#8e5cc0'];
  const rs=RENDERED_RANGE.start, re=RENDERED_RANGE.end;
  const dates=allDates.filter(d=>(!rs||d>=rs)&&(!re||d<=re));
  if(dates.length&&dates.indexOf(SENT_DATE)<0) SENT_DATE=dates[dates.length-1];
  const multiYr=new Set(dates.map(d=>d.slice(0,4))).size>1;
  document.documentElement.style.setProperty('--sent-days',String(dates.length));
  let h='<table class="sent-table"><thead><tr><th class="st-metric" title="'+
    esc((SENTIMENT.meta&&SENTIMENT.meta.source)||'通达信官方板块指数日线')+
    '">每日短线情绪</th>';
  dates.forEach(d=>{h+='<th class="st-date" data-sent-date="'+d+'" title="'+d+'">'+
    (multiYr?d.slice(2):d.slice(5))+'</th>';});
  h+='</tr></thead><tbody>';
  SENT_GROUPS.forEach((g,gi)=>{
    g[1].forEach(spec=>{
      const key=spec[0],label=spec[1],kind=spec[2],pctKey=spec[3],idxCode=SENT_METRIC_INDEX[key];
      h+='<tr><th class="st-metric" title="'+esc(g[0])+'">'+
         '<span class="st-bar" style="background:'+GRP_COLORS[gi]+'"></span>'+label+'</th>';
      dates.forEach(d=>{
        const v=(SENTIMENT.items[d]&&SENTIMENT.items[d].values)||{};
        let chg='';
        if(key!=='amount_chg'&&pctKey&&v[pctKey]!==null&&v[pctKey]!==undefined){
          const p=Number(v[pctKey]);
          chg='<span class="st-chg" style="color:'+(p>0?'#c0392b':p<0?'#2f9e5a':'#7b8b9c')+'">'+
              (p>0?'+':'')+p.toFixed(1)+'%</span>';
        }
        const tip=idxCode?('点击查看 '+esc(IDXKLINES.names[idxCode]||idxCode)+' 指数K线'):'该指标无对应指数K线';
        h+='<td class="st-val'+(idxCode?' has-kline':'')+'" data-metric="'+key+'" data-date="'+d+'"'+
           (idxCode?' data-index="'+idxCode+'"':'')+' title="'+esc(label+' '+d+'：'+sentValFmt(kind,v[key])+' · '+tip)+'">'+
           sentValFmt(kind,v[key])+chg+'</td>';
      });
      h+='</tr>';
    });
  });
  h+='</tbody></table>';
  if(!dates.length) h='<div class="st-nodata">当前显示范围内无情绪数据。</div>';
  document.getElementById('sent-body').innerHTML=h;
  const th=document.querySelector('th.col-date[data-sent-date="'+SENT_DATE+'"]');
  if(th) th.classList.add('sent-active');
  const head=document.querySelector('thead');
  if(head) document.documentElement.style.setProperty('--sent-top',Math.round(head.getBoundingClientRect().height)+'px');
}
function renderSentDetail(detailKey,date){
  const box=document.getElementById('mk-detail'); if(!box) return;
  const item=SENTIMENT.items[date];
  if(!detailKey||!item||!item.details||!item.details[detailKey]){
    box.classList.remove('open'); box.innerHTML=''; return;
  }
  const list=item.details[detailKey]||[];
  const total=(item.details_total&&item.details_total[detailKey]!==undefined)?item.details_total[detailKey]:list.length;
  const label=SENT_DETAIL_LABEL[detailKey]||detailKey;
  let h='<div class="mk-detail-title">'+label+' · '+date+'（'+total+' 只'+
    (total>list.length?'，显示前 '+list.length+' 只':'')+'）</div><div class="mk-detail-names">';
  if(!list.length) h+='<span class="sc-nodata">（无）</span>';
  list.forEach(r=>{
    const pct=(r[2]===null||r[2]===undefined)?'':(' <span style="color:'+(r[2]>0?'#c0392b':r[2]<0?'#2f9e5a':'#7b8b9c')+'">'+(r[2]>0?'+':'')+Number(r[2]).toFixed(2)+'%</span>');
    h+='<span class="sent-chip" data-code="'+esc(r[0])+'" data-date="'+esc(date)+
       '" title="'+esc(r[0])+' · 点击查看个股K线">'+esc(r[1])+pct+'</span>';
  });
  box.innerHTML=h+'</div>'; box.classList.add('open');
}
const MK_LEGEND_STOCK=document.getElementById('mk-legend').innerHTML;
function placeMiniModal(ui,side){
  const modal=document.getElementById(ui.modal);
  modal.classList.add('open');
  if(!modal.dataset.placed){
    const r=modal.getBoundingClientRect(), w=r.width||560;
    if(side==='right'){
      modal.style.left=Math.max(12,Math.round(innerWidth-w-16))+'px';
      modal.style.top='64px';
    }else{
      modal.style.left=Math.max(12,Math.round((innerWidth-w)/2))+'px';
      modal.style.top=Math.max(60,Math.round((innerHeight-r.height)/2))+'px';
    }
    modal.dataset.placed='1';
  }
}
function miniWindow(src,date){
  const all=src.dates,win=src.window||60,di=all.indexOf(date);
  let s=di<0?Math.max(0,all.length-win):Math.max(0,Math.min(di-Math.floor(win/2),all.length-win));
  const e=Math.min(all.length,s+win); s=Math.max(0,e-win);
  return {start:s,end:e};
}
function openMiniKline(code,date){
  const seq=(window.__SMK_SEQ=(window.__SMK_SEQ||0)+1);
  const show=()=>{
    if(seq!==window.__SMK_SEQ) return;
    const rows=KLINES.bars[code], all=KLINES.dates;
    if(!rows||!all||!all.length){showToast('该股无日线数据',2500);return;}
    const w=miniWindow(KLINES,date);
    placeMiniModal(SM_UI,'right');
    SMK={ui:SM_UI,kind:'stock',code,name:KLINES.names[code]||code,date,start:w.start,end:w.end,hover:-1};
    document.getElementById('sm-legend').innerHTML=MK_LEGEND_STOCK;
    document.getElementById('sm-title').textContent=SMK.name+'（'+String(code).split('.').pop()+'）';
    document.getElementById('sm-sub').textContent='明细日期 '+date+' · 近 '+(w.end-w.start)+' 根日线';
    const smr=document.getElementById('stockmodal').getBoundingClientRect();
    const im=document.getElementById('minkmodal');
    if(im.classList.contains('open')){
      const ir=im.getBoundingClientRect();
      if(ir.right>smr.left-10) im.style.left=Math.max(8,Math.round(smr.left-12-ir.width))+'px';
    }
    requestAnimationFrame(()=>drawMiniKline(SMK));
  };
  if(KLINES.bars[code]){show();return;}
  ensureKline(code).then(ok=>{
    if(!ok){if(seq===window.__SMK_SEQ) showToast('该股无日线数据',2500);return;}
    show();
  });
}
function openIndexKline(metric,date){
  const code=SENT_METRIC_INDEX[metric];
  if(!code)return;
  const rows=IDXKLINES.bars[code], all=IDXKLINES.dates;
  if(!rows||!all||!all.length){showToast('该指数无日线数据',2500);return;}
  const w=miniWindow(IDXKLINES,date);
  placeMiniModal(MK_UI,'center');
  MK={ui:MK_UI,kind:'index',code,metric,name:IDXKLINES.names[code]||code,date,selDate:date,
      start:w.start,end:w.end,hover:-1};
  document.getElementById('mk-legend').innerHTML=
    '<span>通达信官方指数日线 · 红涨绿跌 · 成交量</span><span>点击某日柱线展开该指数当日个股明细</span>';
  document.getElementById('mk-title').textContent=MK.name+'（'+code+'）';
  document.getElementById('mk-sub').textContent='点击柱线查看当日个股 · 近 '+(w.end-w.start)+' 根日线';
  renderSentDetail(null,date);
  requestAnimationFrame(()=>drawMiniKline(MK));
}
function closeMiniKline(){
  MK=null; document.getElementById('minkmodal').classList.remove('open');
  document.getElementById('mk-hover').style.display='none';
  renderSentDetail(null,'');
}
function closeStockKline(){
  SMK=null; document.getElementById('stockmodal').classList.remove('open');
  document.getElementById('sm-hover').style.display='none';
}
function drawMiniKline(st){
  if(!st)return;
  const c=document.getElementById(st.ui.canvas);
  const W=c.clientWidth||660,H=c.clientHeight||330,dpr=window.devicePixelRatio||1;
  c.width=Math.round(W*dpr);c.height=Math.round(H*dpr);
  const g=c.getContext('2d');g.setTransform(dpr,0,0,dpr,0,0);
  g.clearRect(0,0,W,H);
  const src=st.kind==='index'?IDXKLINES:KLINES;
  const dates=src.dates.slice(st.start,st.end), rows=src.bars[st.code].slice(st.start,st.end);
  const padL=46,padR=10,padT=10,padB=12,volH=Math.round(H*0.18);
  const volTop=H-padB-14-volH, priceH=Math.max(60,volTop-padT-8);
  const slot=(W-padL-padR)/Math.max(1,dates.length);
  let mn=Infinity,mx=-Infinity,vmx=0;
  rows.forEach(r=>{if(!r)return;
    [1,2,3,6,7,8].forEach(i=>{const v=r[i];if(v!==null&&v!==undefined){if(v<mn)mn=v;if(v>mx)mx=v;}});
    if(r[4]!==null&&r[4]!==undefined&&r[4]>vmx)vmx=r[4];});
  if(!isFinite(mn)||!isFinite(mx)){mn=0;mx=1;}
  const pad=(mx-mn)*0.06||1;mn-=pad;mx+=pad;
  const py=v=>padT+(mx-v)/(mx-mn)*priceH;
  const vy=v=>volTop+volH-(vmx?v/vmx*volH:0);
  g.strokeStyle='#e6edf4';g.lineWidth=1;
  for(let i=0;i<=4;i++){const y=padT+priceH*i/4;g.beginPath();g.moveTo(padL,y);g.lineTo(W-padR,y);g.stroke();
    g.fillStyle='#7b8b9c';g.font='10px sans-serif';g.textAlign='right';
    g.fillText((mx-(mx-mn)*i/4).toFixed(2),padL-4,y+3);}
  g.strokeStyle='#d3dde7';g.beginPath();g.moveTo(padL,volTop);g.lineTo(W-padR,volTop);g.stroke();
  const di=dates.indexOf(st.kind==='index'?st.selDate:st.date);
  if(di>=0){g.save();g.setLineDash([4,3]);g.strokeStyle='#d98a2b';g.lineWidth=1;
    const x=padL+(di+0.5)*slot;g.beginPath();g.moveTo(x,padT);g.lineTo(x,volTop+volH);g.stroke();g.restore();}
  const bw=Math.max(2,Math.min(10,slot*0.62));
  rows.forEach((r,i)=>{if(!r)return;
    const x=padL+(i+0.5)*slot, up=r[3]>=r[0], col=up?'#d94f3d':'#2f9e5a';
    if(r[4]!==null&&r[4]!==undefined){g.fillStyle=col;g.globalAlpha=0.55;
      g.fillRect(x-bw/2,vy(r[4]),bw,volTop+volH-vy(r[4]));g.globalAlpha=1;}
    g.strokeStyle=col;g.fillStyle=col;g.lineWidth=1;
    g.beginPath();g.moveTo(x,py(r[1]));g.lineTo(x,py(r[2]));g.stroke();
    const y1=py(r[0]),y2=py(r[3]);g.fillRect(x-bw/2,Math.min(y1,y2),bw,Math.max(1.5,Math.abs(y2-y1)));
  });
  if(st.kind!=='index') [[6,'#d98a2b'],[7,'#3b82c4'],[8,'#8e5cc0']].forEach(([idx,col])=>{
    g.strokeStyle=col;g.lineWidth=1.2;g.beginPath();let started=false;
    rows.forEach((r,i)=>{const v=r&&r[idx];
      if(v===null||v===undefined){started=false;return;}
      const x=padL+(i+0.5)*slot,y=py(v);
      if(!started){g.moveTo(x,y);started=true;}else g.lineTo(x,y);});
    g.stroke();
  });
  g.fillStyle='#7b8b9c';g.font='10px sans-serif';g.textAlign='center';
  const step=Math.max(1,Math.ceil(dates.length/8));
  dates.forEach((d,i)=>{if(i%step!==0&&i!==dates.length-1)return;
    g.fillText(d.slice(5),padL+(i+0.5)*slot,H-padB);});
  if(st.hover>=0&&st.hover<dates.length){
    const x=padL+(st.hover+0.5)*slot;g.save();g.setLineDash([3,3]);g.strokeStyle='#5a7085';
    g.beginPath();g.moveTo(x,padT);g.lineTo(x,volTop+volH);g.stroke();g.restore();
  }
  st.geom={padL,padR,slot,W,H,dates,rows};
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
let SELECTED=[];
let RENDERED_RANGE={start:null,end:null};
const MA_COLORS={5:'#e09a2b',10:'#357fb8',20:'#9b59b6',60:'#199e77',120:'#d1495b'};
const MA_SPECS=[[5,6],[10,7],[20,8],[60,10],[120,11]];
const KLINE_WINDOW=60;
const STOCK_COLORS=['#d94f3d','#2d7fd4','#2f9e5a','#8a54c7','#e08a1e',
                    '#00a0a8','#c94d91','#6b7f1e','#3d5a9c','#b85c38'];
const stockColor=i=>STOCK_COLORS[i%STOCK_COLORS.length];
function randomStockColors(n){
  const pool=STOCK_COLORS.slice();
  for(let i=pool.length-1;i>0;i--){
    const j=Math.floor(Math.random()*(i+1)); const t=pool[i]; pool[i]=pool[j]; pool[j]=t;
  }
  const out=pool.slice(0,n);
  while(out.length<n){
    const h=Math.floor(Math.random()*360), s=55+Math.floor(Math.random()*30), l=38+Math.floor(Math.random()*18);
    const a=s/100*Math.min(l/100,1-l/100);
    const f=k=>{
      const t=(k+h/30)%12;
      const v=l/100-a*Math.max(-1,Math.min(t-3,9-t,1));
      return Math.round(255*v).toString(16).padStart(2,'0');
    };
    out.push('#'+f(0)+f(8)+f(4));
  }
  return out;
}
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
function recomputeMergedMA(bars){
  let seg=0, prev=null;
  bars.forEach(b=>{
    const dt=new Date(b[0]+'T00:00:00').getTime();
    if(prev!==null&&(dt-prev)>15*86400000) seg++;
    prev=dt; b._seg=seg;
  });
  MA_SPECS.forEach(([n,idx])=>{
    let win=[], curSeg=-1;
    bars.forEach(b=>{
      if(b._seg!==curSeg){win=[];curSeg=b._seg;}
      if(b[4]!==null&&b[4]!==undefined&&!Number.isNaN(b[4])) win.push(b[4]);
      if(win.length>n) win.shift();
      b[idx]=(win.length===n)?win.reduce((a,v)=>a+v,0)/n:null;
    });
  });
}
function stockBarMap(s){
  const map={};
  (s.ctx||[]).forEach(b=>{map[b[0]]=b;});
  (s.cycles||[]).forEach(cy=>{
    (cy.bars||[]).forEach(b=>{
      const prev=map[b[0]];
      if(!prev||((prev[1]===null||prev[1]===undefined)&&b[1]!==null&&b[1]!==undefined))
        map[b[0]]=b.slice();
    });
  });
  return map;
}
function stockDayMap(s){
  const dm={};
  Object.keys(s.daily||{}).forEach(d=>{const cell=dailyCell(s,d); if(cell) dm[d]=cell;});
  (s.cycles||[]).forEach(cy=>{
    Object.keys(cy.days||{}).forEach(d=>{dm[d]=cy.days[d];});
  });
  return dm;
}
function smartKlineWindow(bars, marks, target){
  target=target||KLINE_WINDOW;
  if(bars.length<=target) return bars;
  const idx={};
  bars.forEach((b,i)=>{idx[b[0]]=i;});
  const req=marks.map(m=>idx[m.date]).filter(i=>i!==undefined);
  if(!req.length) return bars.slice(-target);
  const rs=Math.min.apply(null,req), re=Math.max.apply(null,req);
  if(re-rs+1>=target) return bars.slice(rs,re+1);
  const extra=target-(re-rs+1);
  let before=Math.floor(extra/2), after=extra-before;
  let start=rs-before, end=re+after;
  if(start<0){end+=-start; start=0;}
  if(end>bars.length-1){start-=end-(bars.length-1); end=bars.length-1;}
  if(start<0) start=0;
  return bars.slice(start,end+1);
}
function marksInBars(marks,bars){
  const seen={};
  bars.forEach(b=>{seen[b[0]]=1;});
  return marks.filter(m=>seen[m.date]);
}
function buildKlineState(s,poolId){
  const c=s.cycles.find(x=>x.pool_id===poolId)||s.cycles[0];
  const info=mergeInfo(s);
  const active=info&&info.ids.includes(c.pool_id)?info:null;
  let bars, dayMap, marks, title, infoText, trackingCount=0;
  if(active){
    const cycles=s.cycles.filter(x=>active.ids.includes(x.pool_id))
      .sort((a,b)=>a.entry_date.localeCompare(b.entry_date)||(a.pool_id-b.pool_id));
    const barMap={}; const selDayMap={}; marks=[];
    let fillCount=0;
    cycles.forEach((cy,idx)=>{
      (cy.bars||[]).forEach(b=>{
        const prev=barMap[b[0]];
        if(!prev||((prev[1]===null||prev[1]===undefined)&&b[1]!==null&&b[1]!==undefined))
          barMap[b[0]]=b.slice();
      });
      Object.keys(cy.days).forEach(d=>{selDayMap[d]=cy.days[d];});
      marks.push({date:cy.entry_date,color:'#d98a2b',label:'入池'+idx});
      marks.push({date:cy.exit_date,color:'#5b8dbd',label:'出池'+idx});
    });
    let spanStart=cycles[0].entry_date, spanEnd=cycles[0].exit_date;
    cycles.forEach(cy=>{
      const eff=cycleEffRange(s,cy);
      if(eff.start<spanStart) spanStart=eff.start;
      if(eff.end>spanEnd) spanEnd=eff.end;
    });
    const fullMap=stockBarMap(s);
    DATA.meta.dates.forEach(d=>{
      if(d<spanStart||d>spanEnd||barMap[d]) return;
      const arr=s.daily&&s.daily[d];
      if(!arr) return;
      // 断开跟踪的空档日使用完整日线K线（开高低收+成交量），合并后一并显示
      const fb=fullMap[d];
      barMap[d]=(fb&&fb[1]!==null&&fb[1]!==undefined)?fb.slice():
        [d,null,null,null,null,null,null,null,null,arr[1],null,null];
      selDayMap[d]={desc:arr[0]||'',pct:arr[1],color:arr[2]||'n',reason:arr[3]||undefined,gap:true};
      fillCount++;
    });
    const mergedBars=Object.keys(barMap).sort().map(k=>barMap[k]);
    recomputeMergedMA(mergedBars);
    trackingCount=mergedBars.length;
    const cand={};
    Object.keys(fullMap).forEach(d=>{if(d<spanStart||d>spanEnd) cand[d]=fullMap[d];});
    mergedBars.forEach(b=>{cand[b[0]]=b;});
    const allBars=Object.keys(cand).sort().map(k=>cand[k]);
    const total=compoundPct(s,spanStart,spanEnd,selDayMap);
    dayMap=stockDayMap(s);
    Object.keys(selDayMap).forEach(d=>{
      if(selDayMap[d].gap&&dayMap[d]) dayMap[d]=Object.assign({},dayMap[d],{gap:true});
    });
    bars=smartKlineWindow(allBars,marks,KLINE_WINDOW);
    marks=marksInBars(marks,bars);
    title=s.name+'（'+s.code+'） · 合并K线（第'+active.ids.join('、')+'期）';
    infoText='合并区间 '+spanStart+' → '+spanEnd+' · 累计涨跌 '+fmt(total)+
      ' · 空档补齐完整K线'+
      ' · 共 '+trackingCount+' 根'+(fillCount?'（含空档 '+fillCount+' 根）':'')+
      ' · 智能窗口 '+bars.length+' 根';
  }else{
    const bmap=stockBarMap(s);
    const all=Object.keys(bmap).sort().map(k=>bmap[k]);
    trackingCount=(c.bars||[]).length;
    dayMap=stockDayMap(s);
    const eff=cycleEffRange(s,c);
    marks=[{date:c.entry_date,color:'#d98a2b',label:'入池'},
           {date:c.exit_date,color:'#5b8dbd',label:'出池'}];
    bars=smartKlineWindow(all,marks,KLINE_WINDOW);
    marks=marksInBars(marks,bars);
    title=s.name+'（'+s.code+'） · 第'+c.pool_id+'期 K线';
    infoText='跟踪期 '+eff.start+' → '+eff.end+
      (eff.hasExt?'（含手动延伸，K线为原跟踪期）':'')+
      ' · 区间涨跌 '+fmt(effectiveTotal(s,c,eff,c.days))+
      ' · 基准前收 '+c.entry_prev_close+
      ' · 共 '+trackingCount+' 根（含起始日前一交易日）'+
      ' · 智能窗口 '+bars.length+' 根';
  }
  return {mode:'single',s,stocks:[s],poolId:c.pool_id,bars,dayMap,marks,title,infoText,
          merged:!!active,plan:active||null,hover:-1,yMode:'price'};
}

function overlaySeries(s,cy,axisDates){
  // 只叠加所选当期（含该期延伸范围），不混入该股票其他周期
  const eff=cycleEffRange(s,cy);
  const barMap={}, dayMap={};
  (cy.bars||[]).forEach(b=>{
    const prev=barMap[b[0]];
    if(!prev||((prev[1]===null||prev[1]===undefined)&&b[1]!==null&&b[1]!==undefined))
      barMap[b[0]]=b.slice();
  });
  Object.keys(cy.days||{}).forEach(d=>{dayMap[d]=cy.days[d];});
  axisDates.forEach(d=>{
    if(d<eff.start||d>eff.end||barMap[d]) return;
    const arr=s.daily&&s.daily[d];
    if(!arr) return;
    barMap[d]=[d,null,null,null,null,null,null,null,null,arr[1],null,null];
    if(!dayMap[d]) dayMap[d]={desc:arr[0]||'',pct:arr[1],color:arr[2]||'n',reason:arr[3]||undefined,gap:true};
  });
  const marks=[
    {date:cy.entry_date,color:'#d98a2b',label:'入池'+cy.pool_id},
    {date:cy.exit_date,color:'#5b8dbd',label:'出池'+cy.pool_id}
  ];
  return {s,cy,barMap,dayMap,marks};
}
function buildOverlayState(keys){
  const requested=normalizeSelection(keys||[]).map(k=>selectionStock(k)).filter(Boolean);
  const list=requested.slice(0,STOCK_COLORS.length);
  if(!list.length) return null;
  const spans=list.map(it=>cycleEffRange(it.s,it.c));
  let baseIdx=0;
  for(let i=1;i<list.length;i++){
    const a=spans[i], b=spans[baseIdx];
    const aDays=Date.parse(a.end)-Date.parse(a.start), bDays=Date.parse(b.end)-Date.parse(b.start);
    if(a.count>b.count || (a.count===b.count && aDays>bDays)) baseIdx=i;
  }
  const base=spans[baseIdx];
  const allDates=DATA.meta.dates||[];
  // 叠加窗口保持最多 60 根 K 线：围绕所选各期入/出池标记智能取窗
  const marksAll=[];
  list.forEach(it=>{marksAll.push({date:it.c.entry_date},{date:it.c.exit_date});});
  const axisDates=smartKlineWindow(allDates.map(d=>[d]),marksAll,KLINE_WINDOW).map(b=>b[0]);
  const colors=randomStockColors(list.length);
  const series=list.map((it,i)=>{
    const sr=Object.assign({color:colors[i],index:i},overlaySeries(it.s,it.c,axisDates));
    let base=null;
    axisDates.forEach(d=>{const b=sr.barMap[d];
      if(base===null&&b&&b[4]!==null&&b[4]!==undefined) base=b[4];});
    sr.base=base||1;
    return sr;
  });
  // 相对超额基准：第一只选中股票自身首日收盘=100 的累计涨幅（缺失日沿用前值）
  const benchRet={}; let lastBench=0;
  axisDates.forEach(d=>{
    const b=series[0].barMap[d];
    if(b&&b[4]!==null&&b[4]!==undefined) lastBench=(b[4]/series[0].base-1)*100;
    benchRet[d]=lastBench;
  });
  const baseName=list[baseIdx].s.name+'（'+list[baseIdx].s.code+' 第'+list[baseIdx].c.pool_id+'期）';
  const title='多股K线叠加 · '+list.map(it=>it.s.name+'第'+it.c.pool_id+'期').join(' / ');
  let infoText='相对超额基准：第一只 '+list[0].s.name+'（第'+list[0].c.pool_id+'期，恒为 0 线，允许负值）'+
    ' · 智能窗口 '+axisDates.length+' 根（最多 '+KLINE_WINDOW+
    ' 根，'+axisDates[0]+' → '+axisDates[axisDates.length-1]+'） · 不显示均线 · 悬停或点击显示日线详情';
  const truncated=requested.length>list.length;
  if(truncated) infoText+=' · 已选 '+requested.length+' 期，仅叠加前 '+list.length+' 期（颜色可区分上限）';
  return {mode:'overlay',stocks:list.map(it=>it.s),selKeys:list.map(it=>it.key),
          cycles:list.map(it=>it.c),colors,series,baseIdx,axisDates,bars:axisDates,
          s:list[0].s,dayMap:series[0].dayMap,marks:series[0].marks,benchRet,
          title,infoText,merged:false,plan:null,hover:-1,yMode:'norm',truncated};
}
function renderKlineLegend(){
  const el=document.getElementById('klegend'); if(!el||!KSTATE) return;
  let h=Object.keys(K_NAMES).map(k=>'<span><span style="display:inline-block;width:10px;height:9px;'+
      'border:1px solid '+FG[k]+';border-radius:2px;vertical-align:middle;margin-right:4px;background:'+
      HEX[k]+'"></span>'+K_NAMES[k]+'</span>').join('');
  if(KSTATE.mode!=='overlay') MA_SPECS.forEach(([n])=>{h+='<span><i style="background:'+MA_COLORS[n]+'"></i>MA'+n+'</span>';});
  h+='<span><i style="background:#d98a2b"></i>入池日</span>'+
    '<span><i style="background:#5b8dbd"></i>出池日</span>'+
    (KSTATE.mode==='overlay'?'<span>成交量：按个股随机颜色</span>':'<span>成交量：红涨绿跌</span>');
  if(KSTATE.mode==='overlay'){
    h+='<span>仅叠加所选当期 · 同日稍微错位 · 单股单色随机配色（不区分形态状态）</span>'+
      '<span>相对超额(%)：各股首日收盘=100 后减去第一只同日累计涨幅，允许负值</span>'+
      '<span>不显示均线 · 悬停或点击显示日线详情</span>';
  }else{
    h+=(KSTATE.merged?'<span>合并K线均线按合并序列重算，空档日补齐完整K线</span>':'');
  }
  el.innerHTML=h;
}
function renderKlineStockBar(){
  const el=document.getElementById('kstock-bar'); if(!el) return;
  if(!KSTATE||!DATA){el.innerHTML='';return;}
  const multi=KSTATE.stocks.length>1;
  let h=KSTATE.stocks.map((s,i)=>{
    const c=KSTATE.mode==='overlay'&&KSTATE.cycles?KSTATE.cycles[i]:null;
    const label=esc(s.name)+(c?' 第'+c.pool_id+'期':'')+' ('+esc(s.code)+')';
    const col=(KSTATE.mode==='overlay'&&KSTATE.colors)?KSTATE.colors[i]:stockColor(i);
    return '<span class="kstock-chip'+(i===0?' primary':'')+
      '" data-remove-key="'+esc(KSTATE.selKeys?KSTATE.selKeys[i]:(s.code+'|'+(c?c.pool_id:'')))+
      '" title="'+(i===0&&KSTATE.mode==='overlay'?'第一只（相对超额基准）；':'')+
      (multi?'点击移除该期':'点击股票名上方菜单可添加叠加股票')+'">'+
      '<i style="background:'+col+'"></i>'+label+(multi?' ✕':'')+'</span>';
  }).join('');
  if(KSTATE.stocks.length<STOCK_COLORS.length){
    h+='<select id="kstock-add" title="添加股票当期到叠加图（按添加顺序排在其后）">'+
      '<option value="">'+(KSTATE.mode==='single'?'＋ 叠加其他股票...':'＋ 添加股票...')+'</option>'+
      DATA.stocks.filter(s=>!KSTATE.stocks.some(x=>x.code===s.code))
        .map(s=>{const c=latestCycle(s); return c?'<option value="'+esc(s.code+'|'+c.pool_id)+
          '">'+esc(s.name)+' 第'+c.pool_id+'期 ('+esc(s.code)+')</option>':'';}).join('')+
      '</select>';
  }else{
    h+='<span class="ktip-note">已达 '+STOCK_COLORS.length+' 只上限（保证颜色可区分）</span>';
  }
  el.innerHTML=h;
}
function renderKlineTools(){
  const el=document.getElementById('ktools'); if(!el) return;
  if(!KSTATE){el.innerHTML='';return;}
  let h='';
  if(KSTATE.mode==='overlay'){
    h+='<button id="kymode" class="'+(KSTATE.yMode==='norm'?'active':'')+
      '" title="切换相对超额（以第一只选中股票为基准，允许负值）与原始价格">'+
      (KSTATE.yMode==='norm'?'相对超额(%)':'原始价格')+'</button>';
    el.innerHTML=h; return;
  }
  const s=KSTATE.stocks[0];
  if(s.cycles.length<2){el.innerHTML=h;return;}
  const info=mergeInfo(s);
  const selected=info?info.ids:(KSTATE.pendingMergeIds||[]);
  const sorted=s.cycles.slice().sort((a,b)=>a.entry_date.localeCompare(b.entry_date)||
    (a.pool_id-b.pool_id));
  h+='<span class="kmerge" title="勾选期段合并：勾选第1期仅作待选（不提示），勾选2期及以上即合并；取消勾选可拆分，空档自动补齐完整K线">'+
    '<span class="kmerge-label">合并</span>';
  sorted.forEach(c=>{
    const on=selected.includes(c.pool_id);
    h+='<label class="kmerge-item'+(on?' checked':'')+'" title="第'+c.pool_id+'期 '+
      esc(c.entry_date)+' ~ '+esc(c.exit_date)+'（勾选/取消勾选以合并或拆分）"><input type="checkbox" class="kmerge-chk" data-pool="'+
      c.pool_id+'"'+(on?' checked':'')+'>第'+c.pool_id+'期</label>';
  });
  h+='</span>';
  h+='<button id="kmerge-toggle" class="'+(info?'active':'')+
    '" title="一键合并/取消合并第一只股票的全部周期">'+(info?'取消合并':'合并全部')+'</button>';
  el.innerHTML=h;
}
function openKline(code,poolId){
  if(!DATA) return;
  const s=DATA.stocks.find(x=>x.code===code);
  if(!s) return;
  KSTATE=buildKlineState(s,poolId);
  document.getElementById('ktitle').textContent=KSTATE.title;
  document.getElementById('kinfo').textContent=KSTATE.infoText;
  renderKlineLegend(); renderKlineStockBar(); renderKlineTools();
  document.getElementById('kmodal').classList.add('open');
  hideKTip();
  requestAnimationFrame(drawKline);
}
function openKlineOverlay(codes,yMode){
  if(!DATA) return;
  KSTATE=buildOverlayState(codes);
  if(!KSTATE){showToast('没有可叠加的有效股票',3000); return;}
  KSTATE.yMode=(yMode==='price'||yMode==='norm')?yMode:OVERLAY_MODE;
  OVERLAY_MODE=KSTATE.yMode;
  if(KSTATE.truncated) showToast('最多叠加 '+STOCK_COLORS.length+' 只（颜色可区分上限），已取前 '+STOCK_COLORS.length+' 只',4200);
  document.getElementById('ktitle').textContent=KSTATE.title;
  document.getElementById('kinfo').textContent=KSTATE.infoText;
  renderKlineLegend(); renderKlineStockBar(); renderKlineTools();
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
  if(KSTATE.mode==='overlay'){drawKlineOverlay();return;}
  const bars=KSTATE.bars, dayMap=KSTATE.dayMap;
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
  const yIdx=[2,3,...MA_SPECS.map(([,i])=>i)];
  bars.forEach(b=>{
    yIdx.forEach(idx=>{
      const v=b[idx];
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
  const maxTicks=Math.max(3, Math.floor(g.plotW/66));
  const step=Math.max(1, Math.ceil(bars.length/maxTicks));
  const lastIdx=bars.length-1;
  ctx.textAlign='center'; ctx.fillStyle='#7b8b9c'; ctx.textBaseline='top';
  ctx.font='10px sans-serif';
  bars.forEach((b,i)=>{
    if(i===lastIdx || (i%step===0 && lastIdx-i>=Math.max(2,Math.floor(step*0.6)))){
      const tx=Math.min(Math.max(px(i), g.padL+26), g.W-g.padR-26);
      ctx.fillText(step>=20?b[0].slice(0,7):b[0], tx, g.volBot+6);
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
    const cell=dayMap[b[0]];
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
  MA_SPECS.forEach(([n,idx])=>{
    ctx.strokeStyle=MA_COLORS[n]; ctx.lineWidth=1.4; ctx.beginPath();
    let started=false;
    bars.forEach((b,i)=>{
      const v=b[idx];
      if(v===null||v===undefined||Number.isNaN(v)) return;
      if(!started){ctx.moveTo(px(i),py(v));started=true;}else ctx.lineTo(px(i),py(v));
    });
    if(started) ctx.stroke();
  });
  let firstMark=null;
  KSTATE.marks.forEach(m=>{if(!firstMark||m.date<firstMark) firstMark=m.date;});
  const firstMarkIdx=firstMark?bars.findIndex(b=>b[0]===firstMark):-1;
  if(firstMarkIdx>0){
    const pv=px(firstMarkIdx-1);
    ctx.save(); ctx.strokeStyle='#b8c5d3'; ctx.setLineDash([2,3]); ctx.lineWidth=1;
    ctx.beginPath(); ctx.moveTo(pv,g.priceTop); ctx.lineTo(pv,g.volBot); ctx.stroke();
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
  KSTATE.marks.forEach(m=>mark(m.date,m.color,m.label));
  if(KSTATE.hover>=0 && KSTATE.hover<bars.length){
    const x=px(KSTATE.hover);
    ctx.save(); ctx.strokeStyle='rgba(60,80,100,.55)'; ctx.setLineDash([3,3]); ctx.lineWidth=1;
    ctx.beginPath(); ctx.moveTo(x,g.priceTop); ctx.lineTo(x,g.volBot); ctx.stroke();
    ctx.restore();
  }
}
// 相对超额：各股自身首日收盘归一后的累计涨幅 - 第一只选中股票同日累计涨幅（允许负值）
function overlayExcess(si,v,d){
  if(v===null||v===undefined||Number.isNaN(v)) return null;
  const sr=KSTATE.series[si];
  return (v/(sr.base||1)-1)*100-((KSTATE.benchRet&&KSTATE.benchRet[d])||0);
}
function drawKlineOverlay(){
  const canvas=document.getElementById('kcanvas');
  const S=KSTATE.series, dates=KSTATE.axisDates, n=S.length;
  const g=klineGeom(canvas,dates.length);
  const dpr=window.devicePixelRatio||1;
  canvas.width=Math.round(g.W*dpr); canvas.height=Math.round(g.H*dpr);
  const ctx=canvas.getContext('2d');
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,g.W,g.H);
  if(!dates.length||!n){
    ctx.fillStyle='#888'; ctx.font='13px sans-serif'; ctx.fillText('暂无K线数据',g.padL,g.H/2); return;
  }
  const norm=KSTATE.yMode==='norm';
  let vmaxAll=0;
  S.forEach((sr,si)=>{
    dates.forEach(d=>{const b=sr.barMap[d];if(b&&b[5])vmaxAll=Math.max(vmaxAll,b[5]);});
  });
  vmaxAll=vmaxAll||1;
  const val=(si,v,d)=>norm?overlayExcess(si,v,d):v;
  const vfrac=(si,v)=>v?Math.min(1,v/vmaxAll):0;
  let lo=Infinity, hi=-Infinity;
  S.forEach((sr,si)=>{
    dates.forEach(d=>{
      const b=sr.barMap[d]; if(!b) return;
      [b[2],b[3],b[4]].forEach(v=>{
        const sv=val(si,v,d);
        if(sv!==null){lo=Math.min(lo,sv);hi=Math.max(hi,sv);}
      });
    });
  });
  if(norm){lo=Math.min(lo,0);hi=Math.max(hi,0);}
  if(!isFinite(lo)||!isFinite(hi)){lo=0;hi=100;}
  const padP=(hi-lo||1)*0.06; lo-=padP; hi+=padP;
  const py=v=>g.priceTop+(hi-v)/(hi-lo)*(g.priceBot-g.priceTop);
  const vy=f=>g.volBot-f*(g.volBot-g.volTop);
  // 恢复同日稍微错位：按股票序号在日期槽内错开，避免完全重叠
  const cx=(i,si)=>g.padL+(i+(si+0.5)/n)*g.slot;
  const cw=Math.max(1.5,Math.min(8,(g.slot/n)*0.72));
  ctx.font='11px sans-serif'; ctx.textBaseline='middle';
  for(let k=0;k<=4;k++){
    const v=lo+(hi-lo)*k/4, y=py(v);
    ctx.strokeStyle='#eef2f6'; ctx.lineWidth=1;
    ctx.beginPath(); ctx.moveTo(g.padL,y); ctx.lineTo(g.W-g.padR,y); ctx.stroke();
    ctx.fillStyle='#7b8b9c'; ctx.textAlign='right';
    ctx.fillText(v.toFixed(norm?1:2),g.padL-6,y);
  }
  if(norm){
    const y0=py(0);
    ctx.save(); ctx.strokeStyle='#9db4c9'; ctx.setLineDash([5,3]); ctx.lineWidth=1;
    ctx.beginPath(); ctx.moveTo(g.padL,y0); ctx.lineTo(g.W-g.padR,y0); ctx.stroke(); ctx.restore();
  }
  ctx.textAlign='right'; ctx.fillStyle='#7b8b9c';
  ctx.fillText(norm?'超额(%) / 基准第一只':('量 '+(vmaxAll/10000).toFixed(1)+'万'),g.padL-6,g.volTop+8);
  ctx.strokeStyle='#e6ecf2';
  ctx.beginPath(); ctx.moveTo(g.padL,g.volTop); ctx.lineTo(g.W-g.padR,g.volTop); ctx.stroke();
  const maxTicks=Math.max(3,Math.floor(g.plotW/66));
  const step=Math.max(1,Math.ceil(dates.length/maxTicks));
  const lastIdx=dates.length-1;
  ctx.textAlign='center'; ctx.fillStyle='#7b8b9c'; ctx.textBaseline='top';
  ctx.font='10px sans-serif';
  dates.forEach((d,i)=>{
    if(i===lastIdx||(i%step===0&&lastIdx-i>=Math.max(2,Math.floor(step*0.6)))){
      const tx=Math.min(Math.max(g.padL+(i+0.5)*g.slot,g.padL+26),g.W-g.padR-26);
      ctx.fillText(step>=20?d.slice(0,7):d,tx,g.volBot+6);
    }
  });
  // 成交量：按股票错位分组
  dates.forEach((d,i)=>{
    S.forEach((sr,si)=>{
      const b=sr.barMap[d]; if(!b||!b[5]) return;
      const f=vfrac(si,b[5]); if(f<=0) return;
      const y=vy(f);
      ctx.fillStyle=sr.color+'40';
      ctx.fillRect(cx(i,si)-cw/2,y,cw,Math.max(1,g.volBot-y));
    });
  });
  // K线：形态底色 + 个股专属颜色描边/影线；非跟踪日仅显示形态圆点
  dates.forEach((d,i)=>{
    S.forEach((sr,si)=>{
      const b=sr.barMap[d]; if(!b) return;
      const x=cx(i,si), cell=sr.dayMap[d];
      if(b[1]===null||b[1]===undefined||b[4]===null||b[4]===undefined){
        ctx.fillStyle=sr.color;
        ctx.beginPath(); ctx.arc(x,g.priceBot-4,Math.max(1.4,cw*0.3),0,Math.PI*2); ctx.fill();
        return;
      }
      const o=val(si,b[1],d),h=val(si,b[2],d),l=val(si,b[3],d),cl=val(si,b[4],d);
      // 叠加模式不区分七色形态状态：同一只股票统一使用该股随机颜色
      ctx.strokeStyle=sr.color; ctx.lineWidth=1.5;
      ctx.beginPath(); ctx.moveTo(x,py(h)); ctx.lineTo(x,py(l)); ctx.stroke();
      const yo=py(o), yc=py(cl), top=Math.min(yo,yc), hgt=Math.max(2,Math.abs(yc-yo));
      ctx.fillStyle=sr.color; ctx.fillRect(x-cw/2,top,cw,hgt);
      ctx.strokeRect(x-cw/2+0.5,top+0.5,Math.max(1,cw-1),Math.max(1,hgt-1));
    });
  });
  // 叠加模式不绘制均线（仅单股K线显示均线）
  // 右上角按选中顺序纵向列出个股色标名称（不与K线重叠）
  ctx.font='bold 10px sans-serif'; ctx.textAlign='right'; ctx.textBaseline='middle';
  S.slice(0,6).forEach((sr,si)=>{
    const y=g.priceTop+9+si*16, x=g.W-g.padR-3;
    const tw=ctx.measureText(sr.s.name).width;
    ctx.fillStyle='rgba(255,255,255,.92)';
    ctx.fillRect(x-tw-4,y-7,tw+6,15);
    ctx.fillStyle=sr.color;
    ctx.fillText(sr.s.name,x,y);
  });
  // 第一只个股的入池/出池标记（交替纵向错开标签避免重叠）
  const seenMark=new Set();
  const marks=KSTATE.marks.filter(m=>{
    if(seenMark.has(m.date)||m.date<dates[0]||m.date>dates[dates.length-1]) return false;
    seenMark.add(m.date); return true;
  });
  marks.forEach((m,mi)=>{
    const i=dates.indexOf(m.date); if(i<0) return;
    const x=g.padL+(i+0.5)*g.slot;
    ctx.save(); ctx.strokeStyle=m.color; ctx.setLineDash([4,3]); ctx.lineWidth=1.1;
    ctx.beginPath(); ctx.moveTo(x,g.priceTop); ctx.lineTo(x,g.volBot); ctx.stroke(); ctx.restore();
    ctx.fillStyle=m.color; ctx.font='bold 10px sans-serif';
    ctx.textAlign='center'; ctx.textBaseline='top';
    ctx.fillText(m.label.replace('入池','入').replace('出池','出'),
      Math.min(Math.max(x,g.padL+16),g.W-g.padR-16),g.priceTop+1+(mi%2)*12);
  });
  if(KSTATE.hover>=0&&KSTATE.hover<dates.length){
    const x=g.padL+(KSTATE.hover+0.5)*g.slot;
    ctx.save(); ctx.strokeStyle='rgba(60,80,100,.55)'; ctx.setLineDash([3,3]); ctx.lineWidth=1;
    ctx.beginPath(); ctx.moveTo(x,g.priceTop); ctx.lineTo(x,g.volBot); ctx.stroke(); ctx.restore();
  }
}
function reasonHtml(r){
  if(!r) return '';
  const parts=[];
  if(r.reason) parts.push(esc(r.reason));
  if(r.hybk) parts.push('行业：'+esc(r.hybk));
  const extra=[];
  if(r.lbc!==undefined&&r.lbc!==null) extra.push('连板 '+esc(r.lbc));
  if(r.zbc!==undefined&&r.zbc!==null) extra.push('炸板 '+esc(r.zbc));
  if(r.zttj_days!==undefined&&r.zttj_ct!==undefined) extra.push(esc(r.zttj_days)+'天'+esc(r.zttj_ct)+'板');
  if(extra.length) parts.push(extra.join(' · '));
  return parts.length?'<span class="ktip-reason">涨停原因：'+parts.join(' ｜ ')+'</span>':'';
}
function klineOverlayHover(ev){
  if(!KSTATE||KSTATE.mode!=='overlay') return;
  const canvas=document.getElementById('kcanvas');
  const dates=KSTATE.axisDates, g=klineGeom(canvas,dates.length);
  const rect=canvas.getBoundingClientRect();
  const idx=Math.floor((ev.clientX-rect.left-g.padL)/g.slot);
  if(idx<0||idx>=dates.length){KSTATE.hover=-1;hideKTip();drawKline();return;}
  KSTATE.hover=idx;
  const d=dates[idx];
  const norm=KSTATE.yMode==='norm';
  const lines=['<b>'+esc(d)+'</b>'+
    (norm?'（相对超额模式，基准：第一只选中股票，允许负值；开高低收与涨跌幅为原始值）':'')];
  KSTATE.series.forEach((sr,si)=>{
    const b=sr.barMap[d], cell=sr.dayMap[d];
    const pct=b?b[9]:(cell?cell.pct:null);
    const pctS=(pct===null||pct===undefined)?'--':((pct>0?'+':'')+fmtNum(pct)+'%');
    const vol=(b&&b[5])?(b[5]/10000).toFixed(1)+'万':'--';
    const exc=norm?overlayExcess(si,b?b[4]:null,d):null;
    const excS=exc===null?'':('　相对超额 '+(exc>0?'+':'')+fmtNum(exc)+'%');
    const head='<span style="color:'+sr.color+'">■</span> '+esc(sr.s.name)+' ('+esc(sr.s.code)+')'+
      (cell&&cell.gap?'（非跟踪日形态）':'');
    let body;
    if(b&&b[1]!==null&&b[1]!==undefined){
      body='开 '+fmtNum(b[1])+'　高 '+fmtNum(b[2])+'　低 '+fmtNum(b[3])+'　收 '+fmtNum(b[4])+
        '　涨跌 '+pctS+'　量 '+vol+excS;
    }else{
      body='涨跌 '+pctS+excS+(cell&&cell.desc?'　形态：'+esc(cell.desc).split(String.fromCharCode(10)).join(' / '):'');
    }
    lines.push(head+'<br>'+body+
      (cell&&cell.desc&&b&&b[1]!==null?'<br>形态：'+esc(cell.desc).split(String.fromCharCode(10)).join(' / '):'')+
      (cell&&cell.reason?'<br>'+reasonHtml(cell.reason):''));
  });
  const tip=document.getElementById('khover');
  tip.innerHTML=lines.join('<br>'); tip.style.display='block';
  const w=tip.offsetWidth, h=tip.offsetHeight;
  let tx=ev.clientX+14, ty=ev.clientY+14;
  if(tx+w>innerWidth-8) tx=ev.clientX-w-14;
  if(ty+h>innerHeight-8) ty=ev.clientY-h-14;
  tip.style.left=Math.max(6,tx)+'px'; tip.style.top=Math.max(6,ty)+'px';
  drawKline();
}
function klineHover(ev){
  if(!KSTATE) return;
  if(KSTATE.mode==='overlay'){klineOverlayHover(ev);return;}
  const canvas=document.getElementById('kcanvas');
  const bars=KSTATE.bars;
  const g=klineGeom(canvas,bars.length);
  const rect=canvas.getBoundingClientRect();
  const idx=Math.floor((ev.clientX-rect.left-g.padL)/g.slot);
  if(idx<0||idx>=bars.length){KSTATE.hover=-1;hideKTip();drawKline();return;}
  KSTATE.hover=idx;
  const b=bars[idx], cell=KSTATE.dayMap[b[0]];
  const pct=b[9];
  const mk=KSTATE.marks.filter(m=>m.date===b[0]).map(m=>m.label).join(' / ');
  const lines=[
    '<b>'+esc(b[0])+'</b>'+(mk?'（'+esc(mk)+'）':'')+
      (cell&&cell.gap?'（空档补齐K线）':
        (idx===0&&KSTATE.marks.length&&b[0]<KSTATE.marks[0].date?'（跟踪起始日前一交易日）':'')),
    '开 '+fmtNum(b[1])+'　高 '+fmtNum(b[2])+'　低 '+fmtNum(b[3])+'　收 '+fmtNum(b[4]),
    '涨跌 '+((pct===null||pct===undefined)?'--':((pct>0?'+':'')+fmtNum(pct)+'%'))+
      '　量 '+((b[5]===null||b[5]===undefined)?'--':(b[5]/10000).toFixed(1)+'万'),
    MA_SPECS.map(([mt,idx])=>'MA'+mt+' '+fmtNum(b[idx])).join('　')
  ];
  if(cell&&cell.desc) lines.push('形态：'+esc(cell.desc).split(String.fromCharCode(10)).join(' / '));
  if(cell&&cell.reason) lines.push(reasonHtml(cell.reason));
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
  const defSort=(a,b)=>(a.c.pool_entry_date||a.c.entry_date).localeCompare(b.c.pool_entry_date||b.c.entry_date) ||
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
  pushOp({type:'order_move', key:dragKey, target:targetKey, after:!!after, order:CUSTOM_ORDER.slice()});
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
  if(e.target.closest('.tag-btn,.range-reset,.stock-sel')) return;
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

const PRESET_TAGS=['先于','补涨','切换','跟风','套利','卡位'];
const TAGS_KEY='longtutu_cycle_tags_v1';
const CUSTOM_TAGS_KEY='longtutu_custom_tags_v1';
const TAG_FILTER_KEY='longtutu_tag_filter_v1';
const NAME_FILTER_KEY='longtutu_name_filter_v1';
let TAGS={}, CUSTOM_TAGS=[], TAG_FILTER=[], TAG_PICK_KEY=null;

function tagClass(t){
  return ({'先于':'tag-pre','补涨':'tag-add','切换':'tag-switch','跟风':'tag-follow','套利':'tag-arb','卡位':'tag-pos'})[t]||'tag-custom';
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
  ['tagfilter-pop','tagpick-pop','month-pop'].forEach(id=>{const el=document.getElementById(id); if(el) el.style.display='none';});
  TAG_PICK_KEY=null;
}
function openTagFilter(anchor){
  const pop=document.getElementById('tagfilter-pop');
  if(pop.style.display==='block'){pop.style.display='none'; return;}
  closeTagPops();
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
  const prev=TAGS[key]||'';
  tag=tag||'';
  if(tag===prev){closeTagPick(); return;}
  if(tag) TAGS[key]=tag; else delete TAGS[key];
  saveTags();
  if(tag) pushOp({type:'tag_set', key, tag, prev});
  else pushOp({type:'tag_clear', key, prev});
  closeTagPick(); render();
}
function addCustomTag(raw){
  const t=String(raw||'').trim().slice(0,10);
  if(!t) return '';
  if(!PRESET_TAGS.includes(t)&&!CUSTOM_TAGS.includes(t)){
    CUSTOM_TAGS.push(t); saveCustomTags();
    pushOp({type:'custom_tag_add', tag:t});
  }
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
function updateCutoffMeta(){
  const el=document.getElementById('cutoff-meta');
  if(!el) return;
  const cut=effectiveCutoff();
  el.textContent=cut?('按本机时间与每日 16:00 规则，当前显示截至 '+cut+' 的数据'):'';
}

function initData(d){
  DATA=d; REASON={};
  d.stocks.forEach(s=>{
    s.cycles.forEach(c=>Object.keys(c.days).forEach(dt=>{
      const cell=c.days[dt];
      if(cell.reason) REASON[s.code+'|'+dt]=Object.assign({date:dt,name:s.name,code:s.code},cell.reason);
    }));
    const dl=s.daily||{};
    Object.keys(dl).forEach(dt=>{
      const arr=dl[dt];
      if(arr&&arr[3]) REASON[s.code+'|'+dt]=Object.assign({date:dt,name:s.name,code:s.code},arr[3]);
    });
  });
  const sd=document.getElementById('start-date'), ed=document.getElementById('end-date');
  const first=d.meta.dates[0], last=d.meta.dates[d.meta.dates.length-1];
  if(sd){sd.min=first; sd.max=last; sd.value=defaultStartDate()||'';}
  if(ed){ed.min=first; ed.max=last; ed.value=defaultEndDate()||'';}
  constrainDates();
  document.getElementById('meta').textContent=
    '区间 '+d.meta.data_start+' ~ '+d.meta.data_end+' · '+d.meta.stock_count+' 只股票 · '+
    d.meta.cycle_count+' 个跟踪周期 · 涨停归因 '+d.meta.reason_hits+' 处 · 生成于 '+d.meta.generated_at;
  updateCutoffMeta();
  render();
  syncPoolBtn();
}

loadOrder();
loadTagState();
initData(INLINE_DATA);
initOperationHistory();

function setStartDate(v){
  if(!DATA) return;
  if(typeof v!=='string'||!v) return;
  const sd=document.getElementById('start-date'), ed=document.getElementById('end-date');
  const beforeS=RENDERED_RANGE.start, beforeE=RENDERED_RANGE.end;
  sd.value=v;
  constrainDates('start');
  if(sd.value===beforeS && ed.value===beforeE) return;
  hideTip();
  if(sd.value!==beforeS) pushOp({type:'start_date_set', value:sd.value});
  if(ed.value!==beforeE) pushOp({type:'end_date_set', value:ed.value});
  render();
}
function setEndDate(v){
  if(!DATA) return;
  if(typeof v!=='string'||!v) return;
  const sd=document.getElementById('start-date'), ed=document.getElementById('end-date');
  const beforeS=RENDERED_RANGE.start, beforeE=RENDERED_RANGE.end;
  ed.value=v;
  constrainDates('end');
  if(sd.value===beforeS && ed.value===beforeE) return;
  hideTip();
  if(sd.value!==beforeS) pushOp({type:'start_date_set', value:sd.value});
  if(ed.value!==beforeE) pushOp({type:'end_date_set', value:ed.value});
  render();
}
function toggleMerge(code){
  if(!DATA||!code) return;
  const s=DATA.stocks.find(x=>x.code===code); if(!s) return;
  const info=mergeInfo(s);
  setMergePlan(code,info?[]:s.cycles.map(c=>c.pool_id),'fill');
}
function resetRange(key){
  if(!DATA||!key||!RANGE_EXT[key]) return;
  delete RANGE_EXT[key];
  hideTip();
  pushOp({type:'range_reset', key});
  render();
}
function extendRange(key,date,side){
  if(!DATA||!key||!date||(side!=='start'&&side!=='end')) return;
  const parts=key.split('|');
  const s=DATA.stocks.find(x=>x.code===parts[0]);
  const c=s&&s.cycles.find(x=>x.pool_id===Number(parts[1]));
  if(!s||!c) return;
  const eff=cycleEffRange(s,c);
  if(side==='start'){
    if(date>=eff.start) return;
    RANGE_EXT[key]=Object.assign({},RANGE_EXT[key]||{},{start:date});
  }else{
    if(date<=eff.end) return;
    RANGE_EXT[key]=Object.assign({},RANGE_EXT[key]||{},{end:date});
  }
  hideTip();
  pushOp({type:'range_ext_set', key, range:Object.assign({},RANGE_EXT[key])});
  render();
}
function onExtCellClick(ev,td){
  const tr=td.closest('tr'); if(!tr||!DATA) return;
  const dates=activeDates();
  const lead=(tr.firstElementChild&&tr.firstElementChild.classList.contains('col-name'))?1:0;
  const startCol=td.cellIndex-lead;
  const span=td.colSpan||1;
  let off=0;
  if(span>1){
    const rect=td.getBoundingClientRect();
    const frac=(ev.clientX-rect.left)/Math.max(1,rect.width);
    off=Math.max(0,Math.min(span-1,Math.floor(frac*span)));
  }
  const date=dates[startCol+off];
  if(!date) return;
  const side=td.classList.contains('ext-start')?'start':'end';
  const key=(side==='start'?tr.dataset.xstart:tr.dataset.xend)||tr.dataset.key;
  extendRange(key,date,side);
}
function openMonthPop(anchor){
  const pop=document.getElementById('month-pop');
  if(pop.style.display==='block'){pop.style.display='none'; return;}
  closeTagPops();
  if(!DATA) return;
  const cut=effectiveCutoff();
  const months=[];
  DATA.meta.dates.forEach(d=>{
    if(cut&&d>cut) return;
    const m=d.slice(0,7);
    if(!months.includes(m)) months.push(m);
  });
  const cur=(document.getElementById('start-date').value||'').slice(0,7);
  pop.innerHTML='<div class="tagpop-title">选择月份（显示范围跳转到该月）</div>'+
    '<div class="month-grid">'+months.map(m=>'<button data-month="'+m+'"'+
      (m===cur?' class="active"':'')+' title="'+m+'-01">'+m+'</button>').join('')+'</div>';
  placeTagPop(pop,anchor);
}
function setMonthRange(m){
  if(!DATA) return;
  const cut=effectiveCutoff();
  const ds=DATA.meta.dates.filter(d=>(!cut||d<=cut)&&d.slice(0,7)===m);
  if(!ds.length) return;
  const sd=document.getElementById('start-date'), ed=document.getElementById('end-date');
  const beforeS=sd.value, beforeE=ed.value;
  sd.value=ds[0]; ed.value=ds[ds.length-1];
  constrainDates();
  if(sd.value===beforeS && ed.value===beforeE) return;
  hideTip();
  if(sd.value!==beforeS) pushOp({type:'start_date_set', value:sd.value});
  if(ed.value!==beforeE) pushOp({type:'end_date_set', value:ed.value});
  render();
}
document.getElementById('start-date').addEventListener('change',e=>setStartDate(e.target.value));
document.getElementById('end-date').addEventListener('change',e=>setEndDate(e.target.value));
document.getElementById('month-btn').addEventListener('click',e=>openMonthPop(e.currentTarget));
document.getElementById('month-pop').addEventListener('click',e=>{
  const b=e.target.closest('button[data-month]'); if(!b) return;
  closeTagPops();
  setMonthRange(b.dataset.month);
});
document.querySelectorAll('.date-range button[data-range]').forEach(b=>b.addEventListener('click',()=>{
  if(!DATA)return;
  const cut=effectiveCutoff();
  const edv=document.getElementById('end-date').value;
  const ds=DATA.meta.dates.filter(d=>(!cut||d<=cut)&&(!edv||d<=edv));
  if(!ds.length) return;
  const latest=ds[ds.length-1];
  let v;
  if(b.dataset.range==='30') v=ds[Math.max(0,ds.length-30)];
  else v=latest.slice(0,7)+'-01';
  setStartDate(v);
}));
let NAME_FILTER_TIMER=null;
function logNameFilter(value){
  if(NAME_FILTER_TIMER){clearTimeout(NAME_FILTER_TIMER); NAME_FILTER_TIMER=null;}
  NAME_FILTER_TIMER=setTimeout(()=>{
    NAME_FILTER_TIMER=null;
    const inp=document.getElementById('filter');
    const v=inp?(inp.value||''):'';
    if(v===value) pushOp({type:'name_filter_set', value:v});
  },500);
}
function flushNameFilter(){
  if(!NAME_FILTER_TIMER) return;
  clearTimeout(NAME_FILTER_TIMER); NAME_FILTER_TIMER=null;
  const inp=document.getElementById('filter');
  pushOp({type:'name_filter_set', value:inp?(inp.value||''):''});
}
document.getElementById('filter').addEventListener('input',e=>{
  const v=e.target.value||'';
  try{localStorage.setItem(NAME_FILTER_KEY,v);}catch(err){}
  logNameFilter(v);
  if(DATA) render();
});
function setZoomLogged(pct){setZoom(pct); pushOp({type:'zoom_set', value:Number(document.getElementById('zoom').value)});}
document.getElementById('zoom').addEventListener('input',e=>setZoom(Number(e.target.value)));
document.getElementById('zoom').addEventListener('change',e=>pushOp({type:'zoom_set', value:Number(e.target.value)}));
document.getElementById('zoom-in').addEventListener('click',()=>setZoomLogged(Number(document.getElementById('zoom').value)+15));
document.getElementById('zoom-out').addEventListener('click',()=>setZoomLogged(Number(document.getElementById('zoom').value)-15));
document.getElementById('zoom-reset').addEventListener('click',()=>setZoomLogged(100));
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
  if(e.target.id==='sel-all'){
    const cb=e.target, boxes=Array.from(document.querySelectorAll('.stock-sel'));
    // 每只股票只选当前可见的最后一期（最近一期），避免叠加同一股票的多期
    const byCode={};
    boxes.forEach(x=>{byCode[x.dataset.selCode]=x.dataset.selKey;});
    const keys=Object.keys(byCode).map(c=>byCode[c]);
    let next=SELECTED.slice();
    if(cb.checked){
      keys.forEach(k=>{if(!next.includes(k)) next.push(k);});
    }else{
      next=next.filter(k=>!keys.includes(k));
    }
    SELECTED=normalizeSelection(next); syncOverlayBtn();
    pushOp({type:'stock_select_set',codes:SELECTED.slice()});
    render(); return;
  }
  const sel=e.target.closest('.stock-sel');
  if(sel){
    toggleStockSelection(sel.dataset.selCode,sel.checked,sel.dataset.selPool);
    document.querySelectorAll('.stock-sel').forEach(x=>{x.checked=SELECTED.includes(x.dataset.selKey);});
    const allCb=document.getElementById('sel-all');
    if(allCb) allCb.checked=Array.from(document.querySelectorAll('.stock-sel')).every(x=>x.checked);
    return;
  }
  const rBtn=e.target.closest('.range-reset');
  if(rBtn){resetRange(rBtn.dataset.resetKey); return;}
  const extTd=e.target.closest('td.ext-start,td.ext-end');
  if(extTd){onExtCellClick(e,extTd); return;}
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
  saveTagFilter(); pushOp({type:'tag_filter_set', tags:TAG_FILTER.slice()}); render();
});
document.getElementById('tagfilter-pop').addEventListener('click',e=>{
  if(e.target.id!=='tagfilter-clear') return;
  TAG_FILTER=[]; saveTagFilter(); pushOp({type:'tag_filter_set', tags:[]});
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
  const mp=document.getElementById('month-pop');
  if(mp&&mp.style.display==='block'&&!e.target.closest('#month-pop')&&!e.target.closest('#month-btn')) mp.style.display='none';
});
document.addEventListener('mousedown',onNameMouseDown);
document.addEventListener('mousemove',onDocMouseMove);
document.addEventListener('mouseup',onDocMouseUp);
document.getElementById('st-toggle').addEventListener('click',()=>{
  if(!DATA) return;
  HIDE_ST=!HIDE_ST;
  syncStToggle();
  pushOp({type:'hide_st_set', value:HIDE_ST});
  render();
  if(document.getElementById('poolmodal').classList.contains('open')) renderPoolModal();
});
function toggleSentiment(date){
  if(SENT_OPEN&&SENT_DATE===date){
    SENT_OPEN=false; SENT_FOLLOW_RANGE=true; closeStockKline(); closeMiniKline(); render(); return;
  }
  SENT_DATE=date; SENT_FOLLOW_RANGE=false; SENT_OPEN=true; SENT_DETAIL=null;
  render();
  document.getElementById('wrap').scrollTop=0;
}
document.getElementById('wrap').addEventListener('click',e=>{
  const th=e.target.closest('th.col-date'); if(!th) return;
  const d=th.dataset.sentDate; if(!d) return;
  toggleSentiment(d);
});
document.getElementById('sent-panel').addEventListener('click',e=>{
  const dt=e.target.closest('th.st-date');
  if(dt){
    const d=dt.dataset.sentDate;
    if(d===SENT_DATE){SENT_OPEN=false;SENT_FOLLOW_RANGE=true;closeStockKline();closeMiniKline();render();return;}
    SENT_DATE=d;SENT_FOLLOW_RANGE=false;renderSentiment();return;
  }
  const td=e.target.closest('td.st-val.has-kline'); if(!td) return;
  openIndexKline(td.dataset.metric,td.dataset.date);
});
document.getElementById('mk-detail').addEventListener('click',e=>{
  const chip=e.target.closest('.sent-chip'); if(!chip||!chip.dataset.code) return;
  openMiniKline(chip.dataset.code,chip.dataset.date||SENT_DATE);
});
document.getElementById('mk-close').addEventListener('click',closeMiniKline);
document.getElementById('sm-close').addEventListener('click',closeStockKline);
function bindModalDrag(modalId,headId){
  const modal=document.getElementById(modalId),head=document.getElementById(headId);
  let drag=null;
  head.addEventListener('mousedown',e=>{
    if(e.target.closest('.mk-close')) return;
    const r=modal.getBoundingClientRect();
    drag={x:e.clientX,y:e.clientY,l:r.left,t:r.top}; e.preventDefault();
  });
  document.addEventListener('mousemove',e=>{
    if(!drag) return;
    modal.style.left=Math.max(0,Math.min(innerWidth-120,drag.l+e.clientX-drag.x))+'px';
    modal.style.top=Math.max(0,Math.min(innerHeight-40,drag.t+e.clientY-drag.y))+'px';
  });
  document.addEventListener('mouseup',()=>{drag=null;});
}
bindModalDrag('minkmodal','mk-drag');
bindModalDrag('stockmodal','sm-drag');
document.getElementById('mk-canvas').addEventListener('click',e=>{
  if(!MK||MK.kind!=='index'||!MK.geom) return;
  const G=MK.geom,r=e.currentTarget.getBoundingClientRect(),x=e.clientX-r.left;
  const idx=Math.floor((x-G.padL)/G.slot);
  if(idx<0||idx>=G.dates.length) return;
  MK.selDate=G.dates[idx];
  renderSentDetail(SENT_METRIC_DETAIL[MK.metric],MK.selDate);
  drawMiniKline(MK);
});
function bindMiniHover(canvasId,getState){
  const cv=document.getElementById(canvasId);
  cv.addEventListener('mousemove',e=>{
    const st=getState(); if(!st||!st.geom) return;
    const G=st.geom,r=e.currentTarget.getBoundingClientRect(),x=e.clientX-r.left;
    const idx=Math.floor((x-G.padL)/G.slot),tip=document.getElementById(st.ui.hover);
    if(idx<0||idx>=G.dates.length){st.hover=-1;tip.style.display='none';drawMiniKline(st);return;}
    st.hover=idx;const b=G.rows[idx];
    if(!b){tip.style.display='none';drawMiniKline(st);return;}
    const f=v=>(v===null||v===undefined)?'—':Number(v).toFixed(2);
    let body=G.dates[idx]+' 开'+f(b[0])+' 高'+f(b[1])+' 低'+f(b[2])+' 收'+f(b[3]);
    if(st.kind==='index'){
      body+='<br>量'+((b[4]===null||b[4]===undefined)?'—':b[4].toLocaleString('zh-CN'))+' · 点击展开当日个股';
    }else{
      const pct=(b[5]===null||b[5]===undefined)?'':(' <b style="color:'+(b[5]>0?'#ff9c8f':b[5]<0?'#8be0a5':'#cbd5e1')+'">'+(b[5]>0?'+':'')+Number(b[5]).toFixed(2)+'%</b>');
      body+=pct+'<br>量'+((b[4]===null||b[4]===undefined)?'—':b[4].toLocaleString('zh-CN'))+
        ' · MA5 '+f(b[6])+' MA10 '+f(b[7])+' MA20 '+f(b[8]);
    }
    tip.innerHTML=body;
    tip.style.display='block';
    tip.style.left=Math.min(Math.max(6,G.W-280),Math.max(6,x+10))+'px'; tip.style.top='34px';
    drawMiniKline(st);
  });
  cv.addEventListener('mouseleave',()=>{
    const st=getState(); if(!st) return;
    st.hover=-1; document.getElementById(st.ui.hover).style.display='none'; drawMiniKline(st);
  });
}
bindMiniHover('mk-canvas',()=>MK);
bindMiniHover('sm-canvas',()=>SMK);
document.getElementById('pool-btn').addEventListener('click',openPoolModal);
document.getElementById('pool-close').addEventListener('click',closePoolModal);
document.getElementById('poolmodal').addEventListener('mousedown',e=>{
  if(e.target.id==='poolmodal') closePoolModal();
});
[['pos','正反馈池'],['neg','负反馈池']].forEach(pair=>{
  const key=pair[0], label=pair[1];
  document.getElementById('pool-'+key+'-copy').addEventListener('click',async()=>{
    const cv=document.getElementById('pool-canvas-'+key);
    try{
      if(!navigator.clipboard||!navigator.clipboard.write||typeof ClipboardItem==='undefined') throw new Error('unsupported');
      const blob=await new Promise(res=>cv.toBlob(res,'image/png'));
      if(!blob) throw new Error('no blob');
      await navigator.clipboard.write([new ClipboardItem({'image/png':blob})]);
      showToast('已复制'+label+'图片');
    }catch(e){
      showToast('当前环境不支持直接复制图片，请点「下载图片」或右键另存图片',4800);
    }
  });
  document.getElementById('pool-'+key+'-download').addEventListener('click',()=>{
    const cv=document.getElementById('pool-canvas-'+key);
    const a=document.createElement('a');
    a.download='在池股票_'+label+'_'+(DATA&&DATA.meta?DATA.meta.data_end:'')+'.png';
    a.href=cv.toDataURL('image/png');
    document.body.appendChild(a); a.click(); a.remove();
    showToast('已下载'+label+'图片');
  });
});
document.getElementById('pool-copy-text').addEventListener('click',async()=>{
  const sec=poolSections();
  const txt=poolNamesText();
  let ok=false;
  try{
    if(navigator.clipboard&&navigator.clipboard.writeText){
      await navigator.clipboard.writeText(txt); ok=true;
    }
  }catch(e){}
  if(!ok){
    const ta=document.createElement('textarea');
    ta.value=txt; ta.style.position='fixed'; ta.style.left='-9999px';
    document.body.appendChild(ta); ta.focus(); ta.select();
    try{ok=document.execCommand('copy');}catch(e){ok=false;}
    ta.remove();
  }
  showToast(ok?('已复制正反馈 '+sec.pos.length+' 只、负反馈 '+sec.neg.length+' 只股票名称'):'复制失败，请使用对应池的「复制图片」或「下载图片」',ok?2600:4500);
});
document.getElementById('order-reset').addEventListener('click',()=>{
  if(!DATA) return;
  CUSTOM_ORDER=[];
  try{localStorage.removeItem(ORDER_KEY);}catch(e){}
  pushOp({type:'order_reset', order:[]});
  render();
});
document.getElementById('ktools').addEventListener('change',e=>{
  if(!KSTATE) return;
  if(e.target.classList&&e.target.classList.contains('kmerge-chk')){
    const ids=Array.from(e.currentTarget.querySelectorAll('.kmerge-chk:checked'))
      .map(x=>Number(x.dataset.pool)).sort((a,b)=>a-b);
    const curInfo=mergeInfo(KSTATE.s);
    if(ids.length<2){
      // 勾选第1期仅是待选状态，不提示也不回退；已有合并时取消勾选即拆分
      KSTATE.pendingMergeIds=curInfo?[]:ids;
      if(curInfo) setMergePlan(KSTATE.s.code,ids,'fill');
      return;
    }
    KSTATE.pendingMergeIds=[];
    setMergePlan(KSTATE.s.code,ids,'fill');
  }
});
document.getElementById('ktools').addEventListener('click',e=>{
  if(e.target.id==='kmerge-toggle'&&KSTATE) toggleMerge(KSTATE.s.code);
  else if(e.target.id==='kymode'&&KSTATE){
    KSTATE.yMode=KSTATE.yMode==='norm'?'price':'norm';
    OVERLAY_MODE=KSTATE.yMode;
    pushOp({type:'overlay_mode_set', value:KSTATE.yMode});
    renderKlineTools(); drawKline();
  }
});
document.getElementById('koverlay-btn').addEventListener('click',()=>{
  if(!DATA) return;
  if(!SELECTED.length){
    const b=document.getElementById('koverlay-btn');
    b.textContent='请先勾选股票'; setTimeout(syncOverlayBtn,1200); return;
  }
  pushOp({type:'overlay_kline_open',codes:SELECTED.slice()});
  openKlineOverlay(SELECTED);
});
document.getElementById('kstock-bar').addEventListener('change',e=>{
  if(e.target.id!=='kstock-add'||!e.target.value||!KSTATE) return;
  const key=e.target.value;
  const base=(KSTATE.mode==='single'&&KSTATE.poolId)
    ?[KSTATE.s.code+'|'+KSTATE.poolId]
    :(KSTATE.selKeys||KSTATE.stocks.map(x=>x.code));
  if(base.length>=STOCK_COLORS.length){showToast('最多叠加 '+STOCK_COLORS.length+' 只',3000); return;}
  SELECTED=normalizeSelection(base);
  const hit=selectionStock(key);
  if(hit&&!SELECTED.includes(hit.key)) SELECTED.push(hit.key);
  syncOverlayBtn(); pushOp({type:'stock_select_set',codes:SELECTED.slice()});
  openKlineOverlay(SELECTED,KSTATE.mode==='overlay'?KSTATE.yMode:OVERLAY_MODE);
});
document.getElementById('kstock-bar').addEventListener('click',e=>{
  const chip=e.target.closest('.kstock-chip');
  if(!chip||!KSTATE) return;
  const key=chip.dataset.removeKey;
  if(KSTATE.selKeys&&KSTATE.selKeys.length<=1) return;
  SELECTED=(KSTATE.selKeys||KSTATE.stocks.map(x=>x.code)).filter(k=>k!==key);
  syncOverlayBtn(); pushOp({type:'stock_select_set',codes:SELECTED.slice()});
  openKlineOverlay(SELECTED,KSTATE.yMode);
});
document.getElementById('kclose').addEventListener('click',closeKline);
document.getElementById('kmodal').addEventListener('mousedown',e=>{if(e.target.id==='kmodal')closeKline();});
document.getElementById('kcanvas').addEventListener('mousemove',klineHover);
document.getElementById('kcanvas').addEventListener('click',klineHover);
document.getElementById('kcanvas').addEventListener('mouseleave',()=>{
  if(KSTATE){KSTATE.hover=-1;} hideKTip(); drawKline();
});
document.addEventListener('click',e=>{if(!e.target.closest('td.desc.has-reason'))hideTip();});
document.addEventListener('keydown',e=>{if(e.key==='Escape'){hideTip();if(KSTATE)closeKline();if(SMK)closeStockKline();if(MK)closeMiniKline();closeChangelog();closePoolModal();closeTagPops();}});
document.getElementById('wrap').addEventListener('scroll',hideTip);
window.addEventListener('resize',()=>{hideTip();closeTagPops();if(KSTATE)drawKline();if(MK)drawMiniKline(MK);if(SMK)drawMiniKline(SMK);});
renderChangelog();
function scheduleFileWrite(){
  if(FILE_HANDLE&&FILE_PERMISSION==='granted'){
    if(FILE_SAVE_TIMER) clearTimeout(FILE_SAVE_TIMER);
    FILE_SAVE_TIMER=setTimeout(()=>{
      FILE_SAVE_TIMER=null;
      if(FILE_HANDLE&&FILE_PERMISSION==='granted') writeRecordToHandle(FILE_HANDLE, CURRENT_RECORD);
    },500);
  }
}
function exportRecord(){
  flushNameFilter();
  const rec=buildRecordObj(collectState(), OP_HISTORY, nextUpdatedAt(),
    (CURRENT_RECORD&&CURRENT_RECORD.description)||RECORD_DEFAULT_DESC);
  cacheCurrentRecord(rec);
  LAST_SAVE_ISO=rec.updated_at;
  saveLegacyState(); saveHistory(); updateRecordStatus();
  const blob=new Blob([JSON.stringify(rec,null,2)+String.fromCharCode(10)],{type:'application/json'});
  const a=document.createElement('a');
  const url=URL.createObjectURL(blob);
  a.href=url; a.download='操作记录.json';
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function applyExternalRecord(rec){
  OP_HISTORY=(rec.history||[]).slice(-RECORD_HISTORY_LIMIT);
  applyState(rec.state);
  constrainDates();
  CURRENT_RECORD=buildRecordObj(collectState(), OP_HISTORY, nextUpdatedAt(), rec.description);
  cacheCurrentRecord(CURRENT_RECORD);
  LAST_SAVE_ISO=CURRENT_RECORD.updated_at;
  saveLegacyState(); saveHistory(); updateRecordStatus();
  render();
  scheduleFileWrite();
}
function importRecordText(text){
  let obj;
  try{obj=JSON.parse(text);}catch(e){alert('记录文件不是有效的 JSON：'+e.message); return false;}
  let rec=null;
  try{rec=normalizeRecord(obj);}catch(e){rec=null;}
  if(!rec||!rec.state){alert('记录文件格式无效：缺少 state 或可解析的 history'); return false;}
  applyExternalRecord(rec);
  alert('已导入操作记录并应用全部设置'+(rec.history.length?('（含历史 '+rec.history.length+' 条）'):'（状态快照）')+'。');
  return true;
}
document.getElementById('record-link').addEventListener('click',linkRecordFile);
document.getElementById('record-export').addEventListener('click',exportRecord);
document.getElementById('record-import').addEventListener('click',()=>{const f=document.getElementById('record-file'); if(f) f.click();});
document.getElementById('record-file').addEventListener('change',e=>{
  const file=e.target.files&&e.target.files[0];
  if(!file) return;
  const reader=new FileReader();
  reader.onload=()=>{try{importRecordText(String(reader.result||''));}finally{e.target.value='';}};
  reader.onerror=()=>{alert('读取记录文件失败'); e.target.value='';};
  reader.readAsText(file,'utf-8');
});
document.getElementById('filter').addEventListener('blur',flushNameFilter);
window.addEventListener('pagehide',()=>{try{flushNameFilter();}catch(e){}});
document.addEventListener('visibilitychange',()=>{if(document.visibilityState==='hidden'){try{flushNameFilter();}catch(e){}}});
const UPDATE_SERVICE='http://127.0.0.1:8766';
let UPDATE_POLL_TIMER=null, TOAST_TIMER=null;
function showToast(msg,ms){
  const el=document.getElementById('toast'); if(!el) return;
  el.textContent=msg; el.classList.add('show');
  if(TOAST_TIMER) clearTimeout(TOAST_TIMER);
  TOAST_TIMER=setTimeout(()=>el.classList.remove('show'),ms||2800);
}
function fetchControl(path,timeoutMs){
  const ctl=new AbortController();
  const timer=setTimeout(()=>ctl.abort(),timeoutMs||5000);
  return fetch(UPDATE_SERVICE+path,{cache:'no-store',signal:ctl.signal})
    .then(r=>{if(!r.ok) throw new Error('HTTP '+r.status); return r.json();})
    .finally(()=>clearTimeout(timer));
}
function updProgressShow(){
  const el=document.getElementById('upd-progress'); if(!el) return;
  el.classList.add('show');
  updProgressRender({percent:0,stage:'正在更新',message:'正在连接本地更新服务…'});
}
function updProgressRender(p){
  const el=document.getElementById('upd-progress'); if(!el) return;
  const pct=Math.max(0,Math.min(100, Number(p&&p.percent)||0));
  const stageEl=document.getElementById('upd-stage');
  const pctEl=document.getElementById('upd-pct');
  const fillEl=document.getElementById('upd-fill');
  const msgEl=document.getElementById('upd-msg');
  if(stageEl) stageEl.textContent=(p&&p.stage)||'正在更新';
  if(pctEl) pctEl.textContent=pct.toFixed(0)+'%';
  if(fillEl) fillEl.style.width=pct+'%';
  if(msgEl) msgEl.textContent=(p&&p.message)||'';
}
function updProgressHide(){
  const el=document.getElementById('upd-progress'); if(el) el.classList.remove('show');
}
function resetUpdateBtn(){
  const btn=document.getElementById('refresh-btn'); if(!btn) return;
  btn.disabled=false; btn.classList.remove('loading'); btn.textContent='⟳ 更新';
}
function startManualUpdate(){
  const btn=document.getElementById('refresh-btn');
  if(!btn||btn.disabled) return;
  btn.disabled=true; btn.classList.add('loading'); btn.textContent='⟳ 更新中…';
  updProgressShow();
  fetchControl('/update?force=0',6000).then(res=>{
    if(!res||!res.ok) throw new Error('bad response');
    if(!res.started) showToast('已有更新任务在运行，等待完成…',4000);
    pollManualUpdate(Date.now());
  }).catch(()=>{
    resetUpdateBtn();
    updProgressHide();
    showToast('未连接到本地更新服务：请先运行 auto_update_watch.bat（登录后会自动启动）',6000);
  });
}
function pollManualUpdate(){
  if(UPDATE_POLL_TIMER) clearTimeout(UPDATE_POLL_TIMER);
  UPDATE_POLL_TIMER=setTimeout(()=>{
    fetchControl('/status',5000).then(st=>{
      if(st&&st.busy){
        updProgressRender(st.progress||{percent:0,stage:'正在更新',
          message:'正在检查交易日历与本地数据…'});
        pollManualUpdate(); return;
      }
      updProgressRender({percent:100,stage:'更新完成',
        message:'正在刷新页面…'});
      resetUpdateBtn();
      if(st&&st.error){
        updProgressHide();
        showToast('更新失败：'+st.error,6000); return;
      }
      const last=(st&&st.last)||{};
      const n=(last.downloaded||[]).length;
      const r=(last.repaired||[]).length;
      let msg='更新完成，正在刷新页面…';
      if(last.ok){
        if(n>0) msg='更新完成：新增 '+n+' 个交易日，正在刷新页面…';
        else if(r>0) msg='更新完成：已修复 '+r+' 个异常交易日，正在刷新页面…';
        else msg='数据已是最新，正在刷新页面…';
      }
      // 更新完毕：显示范围终止日期自动扩展到最新交易日
      const newEnd=(st&&st.master_max)||last.master_max_after||'';
      const edEl=document.getElementById('end-date');
      if(newEnd&&edEl&&(!edEl.value||edEl.value<newEnd)){
        edEl.value=newEnd;
        pushOp({type:'end_date_set', value:newEnd});
      }
      showToast(msg,3500);
      setTimeout(()=>location.reload(),1800);
    }).catch(()=>{
      resetUpdateBtn();
      updProgressHide();
      showToast('查询更新状态失败：本地更新服务可能已退出',6000);
    });
  },1200);
}
document.getElementById('refresh-btn').addEventListener('click',startManualUpdate);
document.getElementById('changelog-btn').addEventListener('click',openChangelog);
document.getElementById('clclose').addEventListener('click',closeChangelog);
document.getElementById('clmodal').addEventListener('mousedown',e=>{if(e.target.id==='clmodal')closeChangelog();});
</script>
</body>
</html>
"""


def _js_json(obj) -> str:
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
            .replace("</", "<\\/")
            .replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029"))


def _write_data_chunks(payload: dict, out_dir: Path,
                       target_chars: int = 8_000_000) -> list[str]:
    """把日线数据按股票分块写成同目录 data/daily_*.js，HTML 通过 script 标签加载。

    使用普通 script 标签而非 fetch，保证双击打开 html（file:// 协议）时也能直接读取，
    不依赖端口服务或浏览器目录授权；同时避免单一 HTML 或单一数据文件过大。
    """
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for old in data_dir.glob("daily_*.js"):
        old.unlink()
    head = ('{"meta":' + _js_json(payload["meta"]) +
            ',"reason":' + _js_json(payload.get("reason") or {}) + ',"stocks":[')
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    idx = 0

    def flush():
        nonlocal idx, cur, cur_len
        if not cur and chunks:
            return
        idx += 1
        name = f"daily_{idx:03d}.js"
        (data_dir / name).write_text(
            "window.__DASH_CHUNKS__.push(" + head + ",".join(cur) + "]});\n",
            encoding="utf-8")
        chunks.append("data/" + name)
        cur, cur_len = [], 0

    for s in payload.get("stocks") or []:
        part = _js_json(s)
        cur.append(part)
        cur_len += len(part) + 1
        if cur_len >= target_chars:
            flush()
    flush()
    return chunks


def build_html(payload: dict, record: dict | None = None,
               data_scripts: list[str] | None = None) -> str:
    meta = payload["meta"]
    title = f"{meta['data_start']}_{meta['data_end']}"
    changelog_json = _js_json(CHANGELOG)
    record_json = _js_json(record or {})
    scripts = ("<script>window.__DASH_CHUNKS__=[];window.__DASH_KLINES__=[];"
               "window.__DASH_INDEX_KLINES__=[];</script>\n"
               + "\n".join(
                   f'<script src="{html.escape(p, quote=True)}"></script>'
                   for p in (data_scripts or [])))
    return (HTML_TEMPLATE
            .replace("__DATA_SCRIPTS__", scripts)
            .replace("__TITLE__", html.escape(title))
            .replace("__HEX__", json.dumps(meta["color"]["HEX"], ensure_ascii=False))
            .replace("__FG__", json.dumps(meta["color"]["FG"], ensure_ascii=False))
            .replace("__BOLD__", json.dumps(meta["color"]["BOLD"], ensure_ascii=False))
            .replace("__VERSION__", json.dumps(DASHBOARD_VERSION, ensure_ascii=False))
            .replace("__CHANGELOG__", changelog_json)
            .replace("__INLINE_RECORD__", record_json))


def main() -> None:
    args = parse_args()
    payload = build_payload(args)
    out_dir: Path = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    record = load_or_create_record(out_dir)
    html_name = f"{args.stem}.html"
    # 旧版多文件输出（JSON + 单文件版）已废弃，存在时一并清理
    for legacy_name in (f"{args.stem}.json", f"{args.stem}_standalone.html",
                        f"{args.stem}_static.html"):
        legacy = out_dir / legacy_name
        if legacy.exists():
            legacy.unlink()
    chunks = _write_data_chunks(payload, out_dir)
    sentiment, daily_raw, idx_dates = build_sentiment(
        payload, start_date=payload["meta"]["data_start"],
        end_date=args.end_date or None, return_raw=True)
    write_sentiment_js(sentiment, out_dir / "data" / "daily_sentiment.js")
    detail_dates: dict[str, set[str]] = {}
    for d, it in sentiment["items"].items():
        for rows in it["details"].values():
            for r in rows:
                detail_dates.setdefault(r[0], set()).add(d)
    detail_codes = set(detail_dates)
    kline_data = build_mini_klines(daily_raw, idx_dates, sentiment["dates"],
                                   detail_codes, load_names(payload),
                                   detail_dates=detail_dates)
    kline_chunks = write_kline_chunks(kline_data, out_dir / "data")
    index_kline = build_index_klines(sentiment["dates"], idx_dates)
    write_index_kline_js(index_kline, out_dir / "data" / "index_kline.js")
    (out_dir / html_name).write_text(
        build_html(payload, record,
                   chunks + ["data/daily_sentiment.js", "data/kline_manifest.js",
                             "data/index_kline.js"]), encoding="utf-8")
    print(f"输出目录：{out_dir}")
    print(f"  HTML：{out_dir / html_name}（不含日线数据，双击即可打开）")
    print(f"  日线数据：{out_dir / 'data'}（{len(chunks)} 个主分块 + {len(kline_chunks)} 个明细K线分块（按需加载）+ 情绪数据与指数K线，打开 HTML 时按块加载）")
    rec_state = record.get("state") or {}
    print(f"  操作记录：{out_dir / RECORD_FILE_NAME}（已内嵌 {len(record.get('history') or [])} 条历史，"
          f"标签 {len(rec_state.get('tags') or {})} 个，排序 {len(rec_state.get('order') or [])} 条）")
    print(f"  区间 {payload['meta']['data_start']} ~ {payload['meta']['data_end']}，"
          f"交易日 {len(payload['meta']['dates'])}，"
          f"股票 {payload['meta']['stock_count']} 只，跟踪周期 {payload['meta']['cycle_count']} 个，"
          f"涨停归因 {payload['meta']['reason_hits']} 处")


if __name__ == "__main__":
    main()
