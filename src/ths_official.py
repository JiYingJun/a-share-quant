"""官方指数量能形态（昨日涨停 / 昨日连板 / 昨日炸板，指标区第 8/9/10 行）。

量能口径与个股不同：量比 = 当日成交量 ÷ 前一交易日成交量（不用 5 日均量）。
   >= 1.03 放量，<= 0.98 缩量，其余均量。
阴阳用收盘对前收、收盘对开盘的组合：
   涨且收>开为阳，涨但收<开为假阴，跌但收>开为假阳，跌且收<开为阴。
输出「缩量阳」「均量阳」「放量假阴」这类四到五个字。

注：这组成分每天全换（昨涨停池），成交量按当日实际成分统计，
与本地按前一交易日成分合成的量偶尔对不上，属口径边界问题，不影响趋势方向。
"""
from __future__ import annotations

HALF_CENT = 0.005
VOL_UP = 1.03
VOL_DOWN = 0.98


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def volume_tier(volume, prev_volume) -> str:
    """量比 = 当日成交量 / 前一交易日成交量。>=1.03 放量，<=0.98 缩量，其余均量。"""
    v, pv = _f(volume), _f(prev_volume)
    if pv == 0 or pv != pv:  # 0 或 NaN
        return "均量"
    ratio = v / pv
    if ratio >= VOL_UP:
        return "放量"
    if ratio <= VOL_DOWN:
        return "缩量"
    return "均量"


def yin_yang(open, close, prev_close, tol: float = HALF_CENT) -> str:
    """涨/跌由收盘对前收，阳/阴由收盘对开盘的组合。"""
    op, cl, pc = _f(open), _f(close), _f(prev_close)
    up = cl > pc + tol
    down = cl < pc - tol
    if up and cl > op + tol:
        return "阳"
    if up and cl < op - tol:
        return "假阴"
    if down and cl > op + tol:
        return "假阳"
    if down and cl < op - tol:
        return "阴"
    # 平盘或开收相等：按开收方向兜底
    return "阳" if cl >= op else "阴"


def shape_row(open, close, prev_close, volume, prev_volume) -> str:
    """返回第 8/9/10 行官方指数形态，如「缩量阳」「放量假阴」。"""
    vt = volume_tier(volume, prev_volume)
    yy = yin_yang(open, close, prev_close)
    return f"{vt}{yy}"
