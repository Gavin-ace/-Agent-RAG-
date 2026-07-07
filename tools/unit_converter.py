"""
单位换算工具
支持烹饪常用单位的换算
"""

import re
import logging
from .tool_registry import Tool

logger = logging.getLogger(__name__)

# 单位换算表（基准：克/ml）
UNIT_TO_GRAMS = {
    # 重量单位
    "斤": 500,
    "两": 50,
    "克": 1,
    "g": 1,
    "kg": 1000,
    "千克": 1000,
    "磅": 453.6,
    "盎司": 28.35,
    "oz": 28.35,

    # 体积单位（近似，按水的密度）
    "ml": 1,
    "毫升": 1,
    "升": 1000,
    "l": 1000,
    "杯": 240,  # 1杯 ≈ 240ml
    "cup": 240,
    "汤匙": 15,  # 1汤匙 ≈ 15ml
    "勺": 15,
    "大勺": 15,
    "tablespoon": 15,
    "tbsp": 15,
    "茶匙": 5,   # 1茶匙 ≈ 5ml
    "小勺": 5,
    "teaspoon": 5,
    "tsp": 5,
}

# 烹饪常见换算
COOKING_CONVERSIONS = {
    "1汤匙生抽": "约15ml / 8g",
    "1汤匙老抽": "约15ml / 9g",
    "1汤匙料酒": "约15ml / 15g",
    "1汤匙食用油": "约15ml / 13g",
    "1茶匙盐": "约5ml / 6g",
    "1茶匙糖": "约5ml / 4g",
    "1杯水": "约240ml / 240g",
    "1个鸡蛋": "约50-60g",
}


def unit_convert(query: str) -> str:
    """
    单位换算

    Args:
        query: 换算请求，格式: "数量 单位1 to 单位2" 或 "数量 单位1 = ? 单位2"
               例如: "500g to 斤" 或 "1斤 = ? 克"

    Returns:
        换算结果文本
    """
    query = query.strip().lower()

    if not query:
        return ("请提供换算请求，格式: 数量 单位1 to 单位2\n"
                "例如: '500g to 斤', '1斤 to 克', '2汤匙 to ml'")

    # 检查是否是烹饪常见换算查询
    for key, value in COOKING_CONVERSIONS.items():
        if any(word in query for word in key.split()):
            return f"{key} ≈ {value}"

    # 解析换算请求
    # 支持格式: "500g to 斤", "500g = ? 斤", "500g 转 斤"
    patterns = [
        r'([\d.]+)\s*([^\s\d]+?)\s*(?:to|转|转换|=.*?\?|换算)\s*([^\s\d]+)',
        r'([\d.]+)\s*([^\s\d]+)',
    ]

    amount = None
    from_unit = None
    to_unit = None

    for pattern in patterns:
        match = re.search(pattern, query)
        if match:
            amount = float(match.group(1))
            from_unit = match.group(2)
            if match.lastindex >= 3:
                to_unit = match.group(3)
            break

    if amount is None or from_unit is None:
        return "无法解析换算请求。格式示例: '500g to 斤'"

    # 查找单位
    from_factor = None
    for unit_name, factor in UNIT_TO_GRAMS.items():
        if unit_name in from_unit:
            from_factor = factor
            from_unit = unit_name
            break

    if from_factor is None:
        available = ", ".join(UNIT_TO_GRAMS.keys())
        return f"未知单位 '{from_unit}'。支持的单位: {available}"

    # 如果没有指定目标单位，自动选择合理的
    if to_unit is None:
        if from_unit in ("g", "克"):
            to_unit = "斤"
        elif from_unit in ("ml", "毫升"):
            to_unit = "汤匙"
        elif from_unit == "斤":
            to_unit = "克"
        else:
            to_unit = "克"

    to_factor = None
    for unit_name, factor in UNIT_TO_GRAMS.items():
        if unit_name in to_unit:
            to_factor = factor
            to_unit = unit_name
            break

    if to_factor is None:
        available = ", ".join(UNIT_TO_GRAMS.keys())
        return f"未知目标单位 '{to_unit}'。支持的单位: {available}"

    # 执行换算
    base_amount = amount * from_factor
    result_amount = base_amount / to_factor

    return f"{amount}{from_unit} = {result_amount:.2f}{to_unit}"


class UnitConverterTool:
    """单位换算工具封装"""

    @staticmethod
    def create() -> Tool:
        return Tool(
            name="unit_converter",
            description="烹饪单位换算。支持克、斤、两、汤匙、茶匙、杯、ml等单位互转",
            func=unit_convert,
            parameters_hint="格式: '数量 单位1 to 单位2'，如'500g to 斤' 或 '2汤匙 to ml'"
        )
