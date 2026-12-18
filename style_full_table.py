"""全表样式：制表时单元格的配色与形态应用。

本文件持有 HEX / FG 字典（供制表使用的独立拷贝），口径与 src/kline_color.py 一致，
由 verify_palette.py 核对三处字典完全相同，防止拷贝漂移。

约定：
  - 底色高明度低饱和，字色取同色系深色；
  - 无数据格必须显式写白底 #FFFFFF，禁止传空字符串（否则服务端存成黑底）；
  - 指标区第 1–20 行为自定义格式，不在本套配色范围内，按只读保护处理，制表时不套色。
"""
from __future__ import annotations

# 底色（与 src/kline_color.HEX 一致）
HEX = {
    "o": "#ffb25e",  # 橙：一字涨停
    "y": "#ffe9a6",  # 黄：涨停
    "b": "#c3dcf2",  # 蓝：曾涨停
    "u": "#d3b9ee",  # 紫：跌停
    "w": "#d6d6d6",  # 灰：曾跌停
    "p": "#fad3d1",  # 粉：阳线
    "g": "#dcecd0",  # 绿：阴线
    "h": "#efeeec",  # 浅灰：停牌
    "n": "#FFFFFF",  # 白：无数据（显式）
}

# 字色（与 src/kline_color.FG 一致）
FG = {
    "o": "#4a2400", "y": "#6b4200", "b": "#1f4a73", "u": "#3d1b5e",
    "w": "#3a3a3a", "p": "#8a2b26", "g": "#3c6b22", "h": "#666666",
    "n": "#000000",
}

BOLD = {"o"}

# 指标区只读保护行号（1-20），制表时不套用本套配色
READONLY_METRIC_ROWS = tuple(range(1, 21))


def cell_style(code: str) -> dict:
    """返回单元格样式 dict：背景色、字色、是否加粗。无数据用 n（白底）。"""
    if code not in HEX:
        code = "n"
    return {
        "bg": HEX[code],
        "fg": FG[code],
        "bold": code in BOLD,
    }


def no_data_style() -> dict:
    """无数据格：显式白底。"""
    return cell_style("n")


def is_readonly_metric_row(row_no: int) -> bool:
    return row_no in READONLY_METRIC_ROWS


def apply_cell_style(row_no: int, code: str | None) -> dict:
    """制表入口。指标区只读行返回空样式（不套色）；其余按配色，无数据传 None 时写白底。"""
    if is_readonly_metric_row(row_no):
        return {"bg": "", "fg": "", "bold": False, "readonly": True}
    if code is None or code == "":
        return {**no_data_style(), "readonly": False}
    return {**cell_style(code), "readonly": False}


def color_cell_html(code: str | None, text: str = "") -> str:
    """生成带内联样式的表格单元格 HTML（无数据显式白底）。"""
    st = no_data_style() if (code is None or code == "") else cell_style(code)
    weight = "font-weight:700;" if st["bold"] else ""
    return (f'<td style="background-color:{st["bg"]};color:{st["fg"]};'
            f'{weight}">{text}</td>')
