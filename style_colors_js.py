"""前端配色常量：生成 JS 版 HEX / FG 字典供页面制表使用。

口径与 src/kline_color.py、style_full_table.py 完全一致，由 verify_palette.py 核对。
无数据格显式写白底 #FFFFFF，禁止空字符串。
"""
from __future__ import annotations

from style_full_table import BOLD, FG, HEX  # 单一拷贝来源，避免三处漂移


def build_js() -> str:
    """输出可内联到页面的 JS 常量字符串。"""
    hex_lines = ",\n".join(f"  {k}: '{v}'" for k, v in HEX.items())
    fg_lines = ",\n".join(f"  {k}: '{v}'" for k, v in FG.items())
    bold_list = ", ".join(f"'{k}'" for k in sorted(BOLD))
    return (
        "// 七色护眼配色（底色高明度低饱和，字色同色系深色）\n"
        f"const HEX = {{\n{hex_lines}\n}};\n"
        f"const FG = {{\n{fg_lines}\n}};\n"
        f"const BOLD = [{bold_list}];\n"
        f"const NO_DATA = '{HEX['n']}';  // 无数据显式白底，禁止空串\n"
    )


if __name__ == "__main__":
    print(build_js())
