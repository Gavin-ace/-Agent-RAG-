"""
计算器工具
支持烹饪相关的数学计算
"""

import re
import logging
from .tool_registry import Tool

logger = logging.getLogger(__name__)


def calculate(query: str) -> str:
    """
    数学计算器

    Args:
        query: 数学表达式，如 "250*3.5" 或 "1200/4"

    Returns:
        计算结果文本
    """
    query = query.strip()
    if not query:
        return "请提供数学表达式，如 '250*3.5' 或 '1200/4+100'"

    # 安全检查：只允许数字和基本运算符
    safe_pattern = r'^[\d\s\+\-\*\/\.\(\)]+$'
    if not re.match(safe_pattern, query):
        return f"不安全的表达式 '{query}'。只支持数字和 +、-、*、/ 运算符"

    try:
        result = eval(query)
        if isinstance(result, float):
            # 保留两位小数
            result = round(result, 2)
        return f"{query} = {result}"
    except ZeroDivisionError:
        return "错误: 除数不能为零"
    except Exception as e:
        return f"计算错误: {e}。请检查表达式格式"


def calculate_nutrition_total(query: str) -> str:
    """
    计算多道菜的总营养

    Args:
        query: 格式 "菜品1热量,菜品2热量,..." 或直接相加

    Returns:
        总热量
    """
    query = query.strip()
    try:
        # 尝试解析为逗号分隔的数字
        numbers = [float(x.strip()) for x in query.split(",") if x.strip()]
        if numbers:
            total = sum(numbers)
            return f"总热量: {total:.1f} kcal\n明细: {' + '.join(f'{n:.1f}' for n in numbers)} = {total:.1f}"
    except ValueError:
        pass

    # 尝试作为数学表达式计算
    return calculate(query)


class CalculatorTool:
    """计算器工具封装"""

    @staticmethod
    def create() -> Tool:
        return Tool(
            name="calculator",
            description="数学计算器。用于烹饪相关的数值计算，如热量总和、食材用量换算等",
            func=calculate,
            parameters_hint="数学表达式，如 '250*3.5' 或 '1200/4'"
        )
