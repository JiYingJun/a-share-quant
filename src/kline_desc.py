"""个股 K 线形态描述词生成。

输入八个字段：开、收、高、低、昨收、涨停价、跌停价、量比，外加连板数 streak 与板数文字 board。
量比 = 当日成交量 ÷ 前 5 日均量，由 volume_ratio 直接给出。

判定顺序：
  1. 量能档位（volume_ratio）
  2. 特殊形态优先：一字 / T 字 / 倒 T 字 / 十字星（一字、T 字、倒 T 字不判影线）
  3. 假阳假阴（在实体分级之前，命中直接返回，不再判大小阳阴）
  4. 实体分级：十字星 / 小 / 中 / 长 + 阳阴方向
  5. 长影线：长度 >= 实体 2 倍且绝对值 >= 2%（下影按收盘价、上影按最高价）
  6. 涨跌停：收盘封板写主体，盘中触及的「曾涨停/曾跌停」换行另起一段

拼接顺序：量能 + 实体形态 + 影线 [换行] 板数(或跌停) [换行] 曾涨停 [换行] 曾跌停
停牌日（tradestatus != "1"）直接返回"停牌"，不参与价格与板数判定。
实例："缩量长阳\\n首板"、"巨量T字\\n6板"、"地量一字\\n跌停"、平量中阴、平量小阳长上影
"""
from __future__ import annotations

from dataclasses import dataclass

HALF_CENT = 0.005


@dataclass
class DescResult:
    text: str          # 完整描述（含换行）
    volume_tier: str
    shape: str
    board: str
    shadow: str
    touched: str       # 曾涨停/曾跌停（换行段）

    def __str__(self) -> str:
        return self.text


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _eq(a: float, b: float, tol: float = HALF_CENT) -> bool:
    return abs(a - b) <= tol


def volume_tier(vr: float) -> str:
    """量能档位：<0.5 地量，0.5-0.8 缩量，0.8-1.5 平量，1.5-2.5 放量，2.5-5 巨量，>=5 天量。"""
    if vr < 0.5:
        return "地量"
    if vr < 0.8:
        return "缩量"
    if vr < 1.5:
        return "平量"
    if vr < 2.5:
        return "放量"
    if vr < 5:
        return "巨量"
    return "天量"


def entity_shape(op: float, cl: float, tol: float = HALF_CENT) -> str:
    """实体分级：|收-开|/开。<1% 十字星，1-3% 小，3-7% 中，>=7% 长。"""
    if _eq(op, cl, tol) or op == 0:
        return "十字星"
    body = abs(cl - op) / abs(op) * 100
    if body < 1:
        return "十字星"
    if body < 3:
        size = "小"
    elif body < 7:
        size = "中"
    else:
        size = "长"
    return size + ("阳" if cl > op else "阴")


def special_shape(op: float, cl: float, hi: float, lo: float,
                  tol: float = HALF_CENT) -> str | None:
    """特殊形态：一字 / T 字 / 倒 T 字 / 十字星。开收价差半分钱内按十字星。"""
    if _eq(hi, lo, tol):  # 最高=最低
        return "一字"
    if _eq(op, cl, tol):  # 开收相等
        if _eq(hi, cl, tol) and lo < cl - tol:
            return "T字"      # 开=收=高，低<收
        if _eq(lo, cl, tol) and hi > cl + tol:
            return "倒T字"    # 开=收=低，高>收
        return "十字星"
    return None


def fake_yin_yang(op: float, cl: float, pc: float,
                  tol: float = HALF_CENT) -> str | None:
    """假阳：收>开但收<昨收；假阴：收<开但收>昨收。命中直接返回，不再判大小阳阴。"""
    if cl > op + tol and cl < pc - tol:
        return "假阳"
    if cl < op - tol and cl > pc + tol:
        return "假阴"
    return None


def shadow_suffix(op: float, cl: float, hi: float, lo: float,
                  tol: float = HALF_CENT) -> str:
    """长影线：>=实体2倍且绝对值>=2%（下影按收盘价，上影按最高价）。"""
    body = abs(cl - op)
    lower = min(op, cl) - lo
    upper = hi - max(op, cl)
    parts = []
    if lower >= 2 * body - tol and lower >= 0.02 * cl - tol:
        parts.append("长下影")
    if upper >= 2 * body - tol and upper >= 0.02 * hi - tol:
        parts.append("长上影")
    return "".join(parts)


def board_text(streak: int, board: str | None) -> str:
    """首板写「首板」，连板写「N板」。board 显式给出时优先用 board。"""
    if board:
        return str(board)
    n = int(streak) if streak else 1
    return "首板" if n <= 1 else f"{n}板"


def describe(open, close, high, low, prev_close, limit_up, limit_down,
             volume_ratio, streak=1, board=None, tol: float = HALF_CENT,
             tradestatus="1") -> DescResult:
    """生成个股 K 线形态描述；停牌日统一返回"停牌"。"""
    if str(tradestatus).strip() not in ("1", "1.0"):
        return DescResult(text="停牌", volume_tier="", shape="", board="",
                          shadow="", touched="")
    op, cl, hi, lo, pc = (_f(open), _f(close), _f(high), _f(low), _f(prev_close))
    lu, ld, vr = _f(limit_up), _f(limit_down), _f(volume_ratio)

    vt = volume_tier(vr)

    special = special_shape(op, cl, hi, lo, tol)
    fake = None
    if special is not None:
        shape = special
        no_shadow = special in ("一字", "T字", "倒T字")
    else:
        fake = fake_yin_yang(op, cl, pc, tol)
        if fake is not None:
            shape = fake
            no_shadow = False
        else:
            shape = entity_shape(op, cl, tol)
            no_shadow = False

    shadow = "" if no_shadow else shadow_suffix(op, cl, hi, lo, tol)

    at_up = _eq(cl, lu, tol) or cl > lu - tol
    at_down = _eq(cl, ld, tol) or cl < ld + tol
    touched_up = (not at_up) and (hi >= lu - tol)
    touched_down = (not at_down) and (lo <= ld + tol)

    if at_up:
        bd = board_text(streak, board)
    elif at_down:
        bd = "跌停"
    else:
        bd = ""

    main = f"{vt}{shape}{shadow}"
    parts = [main]
    if bd:
        parts.append(bd)

    touched_parts = []
    if touched_up:
        touched_parts.append("曾涨停")
    if touched_down:
        touched_parts.append("曾跌停")
    parts.extend(touched_parts)
    touched = "/".join(touched_parts)
    text = "\n".join(parts)

    return DescResult(
        text=text, volume_tier=vt, shape=shape, board=bd,
        shadow=shadow, touched=touched,
    )


# 兼容函数式调用：直接返回字符串
def describe_text(*args, **kwargs) -> str:
    return describe(*args, **kwargs).text
