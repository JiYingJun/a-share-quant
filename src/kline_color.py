"""K 线标色：七色护眼配色（单一事实来源）。

配色口径：底色高明度低饱和，字色取同色系深色。优先级从高到低：
  一字涨停(橙) → 涨停(黄) → 曾涨停(蓝) → 跌停(紫) → 曾跌停(灰) → 阳线(粉) → 阴线(绿)
停牌不参与价格判定，由回填直接赋值浅灰。

无数据格必须显式返回白底 #FFFFFF，不能传空字符串，否则服务端会存成黑底。
单字母代号：p 粉 / g 绿 / y 黄 / u 紫 / o 橙 / b 蓝 / w 灰(曾跌停) / h 浅灰(停牌) / n 白(无数据)

颜色口径与 style_full_table.py / style_colors_js.py 的 HEX / FG 保持一致，
由 verify_palette.py 抽查核对。
"""
from __future__ import annotations

from dataclasses import dataclass

# 底色
HEX = {
    "o": "#ffb25e",  # 橙：一字涨停
    "y": "#ffe9a6",  # 黄：涨停
    "b": "#c3dcf2",  # 蓝：曾涨停
    "u": "#d3b9ee",  # 紫：跌停
    "w": "#d6d6d6",  # 灰：曾跌停
    "p": "#fad3d1",  # 粉：阳线
    "g": "#dcecd0",  # 绿：阴线
    "h": "#efeeec",  # 浅灰：停牌
    "n": "#FFFFFF",  # 白：无数据（必须显式）
}

# 字色（同色系深色）
FG = {
    "o": "#4a2400",  # 深棕
    "y": "#6b4200",  # 深褐
    "b": "#1f4a73",  # 深蓝
    "u": "#3d1b5e",  # 深紫
    "w": "#3a3a3a",  # 深灰
    "p": "#8a2b26",  # 暗红
    "g": "#3c6b22",  # 深绿
    "h": "#666666",  # 中灰
    "n": "#000000",  # 白底上的字色（一般无内容）
}

# 是否加粗：一字涨停加粗（不用白字）
BOLD = {"o"}

# 状态中文名
NAME = {
    "o": "一字涨停", "y": "涨停", "b": "曾涨停", "u": "跌停",
    "w": "曾跌停", "p": "阳线", "g": "阴线", "h": "停牌", "n": "无数据",
}

HALF_CENT = 0.005  # 半分钱容差


@dataclass(frozen=True)
class CellColor:
    code: str
    bg: str
    fg: str
    bold: bool
    name: str

    def as_dict(self) -> dict:
        return {"code": self.code, "bg": self.bg, "fg": self.fg,
                "bold": self.bold, "name": self.name}


def _pack(code: str) -> CellColor:
    return CellColor(code=code, bg=HEX[code], fg=FG[code],
                     bold=(code in BOLD), name=NAME[code])


def no_data() -> CellColor:
    """无数据格：显式白底，禁止传空字符串。"""
    return _pack("n")


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _eq(a: float, b: float, tol: float = HALF_CENT) -> bool:
    return abs(a - b) <= tol


def color_of(open, high, low, close, prev_close, limit_up, limit_down,
             tradestatus="1", tol: float = HALF_CENT) -> CellColor:
    """只看当日价格决定颜色，不读描述文本。

    limit_up / limit_down 为当日涨停价 / 跌停价（精确到分）。
    盘中触及用 high/low 与涨跌停价比较，容差半分钱。
    """
    if str(tradestatus).strip() not in ("1", "1.0"):
        return _pack("h")

    op, hi, lo, cl = _f(open), _f(high), _f(low), _f(close)
    lu, ld = _f(limit_up), _f(limit_down)

    at_up = _eq(cl, lu, tol) or cl > lu - tol
    at_down = _eq(cl, ld, tol) or cl < ld + tol
    touched_up = (not at_up) and (hi >= lu - tol)
    touched_down = (not at_down) and (lo <= ld + tol)

    # 一字涨停：收盘价同时等于开盘、最高、最低，且封在涨停价
    one_word = _eq(cl, op, tol) and _eq(cl, hi, tol) and _eq(cl, lo, tol)
    if one_word and at_up:
        return _pack("o")
    if at_up:
        return _pack("y")
    if touched_up:
        return _pack("b")
    if at_down:
        return _pack("u")
    if touched_down:
        return _pack("w")
    if cl > op:
        return _pack("p")
    if cl < op:
        return _pack("g")
    # 开收相等但非一字的十字星：用相对昨收方向兜底
    pc = _f(prev_close)
    if cl > pc:
        return _pack("p")
    if cl < pc:
        return _pack("g")
    return _pack("p")  # 完全平盘默认按粉色（红系）处理
