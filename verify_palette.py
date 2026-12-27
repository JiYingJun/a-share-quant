"""配色抽查核对：确认 kline_color / style_full_table / style_colors_js 三处一致。

检查项：
  1. 三处 HEX / FG 字典完全相同；
  2. 无数据底色显式为 #FFFFFF（非空字符串）；
  3. 抽查 color_of 优先级与形态描述样例输出。
"""
from __future__ import annotations

import sys

from src import kline_color as kc
import style_full_table as sft
import style_colors_js as scj


def check_dicts() -> list[str]:
    errs = []
    if kc.HEX != sft.HEX:
        errs.append(f"HEX 不一致: kline_color vs style_full_table\n  {kc.HEX}\n  {sft.HEX}")
    if kc.FG != sft.FG:
        errs.append("FG 不一致: kline_color vs style_full_table")
    if scj.HEX != sft.HEX:
        errs.append("HEX 不一致: style_colors_js vs style_full_table")
    if scj.FG != sft.FG:
        errs.append("FG 不一致: style_colors_js vs style_full_table")
    if sft.HEX.get("n") != "#FFFFFF":
        errs.append("无数据底色必须为 #FFFFFF")
    if kc.no_data().bg != "#FFFFFF":
        errs.append("kline_color.no_data() 必须返回白底 #FFFFFF")
    return errs


def check_color_priority() -> list[str]:
    errs = []
    cases = [
        # (open, high, low, close, prev_close, limit_up, limit_down, status, expect)
        (10.0, 11.0, 10.0, 11.0, 10.0, 11.0, 9.0, "1", "y"),   # 涨停
        (11.0, 11.0, 11.0, 11.0, 10.0, 11.0, 9.0, "1", "o"),   # 一字涨停
        (10.0, 11.0, 9.5, 10.5, 10.0, 11.0, 9.0, "1", "b"),    # 曾涨停
        (10.0, 10.5, 9.0, 9.0, 10.0, 11.0, 9.0, "1", "u"),     # 跌停
        (10.0, 10.0, 10.0, 10.0, 10.0, 11.0, 9.0, "0", "h"),   # 停牌
        (10.0, 10.3, 9.8, 10.2, 10.0, 11.0, 9.0, "1", "p"),    # 阳线
        (10.0, 10.2, 9.7, 9.8, 10.0, 11.0, 9.0, "1", "g"),     # 阴线
    ]
    for op, hi, lo, cl, pc, lu, ld, st, expect in cases:
        got = kc.color_of(op, hi, lo, cl, pc, lu, ld, st).code
        if got != expect:
            errs.append(f"color_of 期望 {expect} 实得 {got}: {op,hi,lo,cl,pc,lu,ld,st}")
    return errs


def check_desc_samples() -> list[str]:
    errs = []
    samples = [
        # 缩量长阳 + 首板（换行）
        ((10, 11, 11, 9.9, 10, 11, 9), 0.6, 1, None, "缩量长阳\n首板"),
        # 巨量T字 + 6板（换行）
        ((11, 11, 11, 10.2, 10, 11, 9), 3.0, 6, None, "巨量T字\n6板"),
        # 地量一字 + 跌停（换行）
        ((9, 9, 9, 9, 10, 11, 9), 0.3, 1, None, "地量一字\n跌停"),
        # 平量中阴：开10.5 收10 高10.6 低9.9 昨收10.6 量比1.0
        ((10.5, 10.0, 10.6, 9.9, 10.6, 11.6, 9.6), 1.0, 1, None, "平量中阴"),
        # 3天2板 + 曾跌停 各自换行
        ((10, 11, 11, 9, 10, 11, 9), 1.0, 2, "3天2板", "平量长阳\n3天2板\n曾跌停"),
        # 曾涨停 + 曾跌停 各自换行
        ((10, 10.5, 11, 9, 10, 11, 9), 1.0, 1, None, "平量中阳长下影\n曾涨停\n曾跌停"),
    ]
    from src.kline_desc import describe
    for args, vr, streak, board, expect in samples:
        got = describe(*args, vr, streak=streak, board=board).text
        if got != expect:
            errs.append(f"describe 期望「{expect}」实得「{got}」")
    return errs


def main() -> int:
    errs = check_dicts() + check_color_priority() + check_desc_samples()
    if errs:
        print("配色核对失败：")
        for e in errs:
            print("  -", e)
        return 1
    print("配色核对通过：三处 HEX/FG 一致，无数据白底，颜色优先级与形态样例正确。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
