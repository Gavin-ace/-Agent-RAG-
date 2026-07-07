"""
食材营养信息查询工具
提供常见食材的热量和营养数据
"""

import logging
from .tool_registry import Tool

logger = logging.getLogger(__name__)

# 常见食材营养数据库（每100g）
NUTRITION_DB = {
    # 肉类
    "五花肉": {"calories": 395, "protein": 14.0, "fat": 37.0, "carbs": 0.8},
    "里脊肉": {"calories": 155, "protein": 20.2, "fat": 7.9, "carbs": 0.7},
    "鸡胸肉": {"calories": 133, "protein": 31.0, "fat": 1.2, "carbs": 0.0},
    "鸡腿": {"calories": 181, "protein": 20.0, "fat": 10.9, "carbs": 0.0},
    "牛肉": {"calories": 125, "protein": 19.9, "fat": 4.2, "carbs": 2.0},
    "羊肉": {"calories": 203, "protein": 19.0, "fat": 14.1, "carbs": 0.0},
    "排骨": {"calories": 264, "protein": 18.3, "fat": 20.4, "carbs": 1.7},

    # 水产
    "虾": {"calories": 87, "protein": 16.8, "fat": 2.2, "carbs": 0.0},
    "鱼": {"calories": 96, "protein": 18.0, "fat": 2.5, "carbs": 0.0},
    "草鱼": {"calories": 113, "protein": 16.6, "fat": 5.2, "carbs": 0.0},
    "鲈鱼": {"calories": 105, "protein": 18.6, "fat": 3.4, "carbs": 0.0},
    "三文鱼": {"calories": 139, "protein": 17.2, "fat": 7.8, "carbs": 0.0},
    "螃蟹": {"calories": 95, "protein": 13.8, "fat": 4.5, "carbs": 0.0},

    # 蔬菜
    "番茄": {"calories": 18, "protein": 0.9, "fat": 0.2, "carbs": 3.9},
    "黄瓜": {"calories": 15, "protein": 0.7, "fat": 0.1, "carbs": 3.6},
    "土豆": {"calories": 77, "protein": 2.0, "fat": 0.1, "carbs": 17.5},
    "茄子": {"calories": 21, "protein": 1.1, "fat": 0.2, "carbs": 4.9},
    "白菜": {"calories": 13, "protein": 1.0, "fat": 0.1, "carbs": 2.9},
    "青椒": {"calories": 22, "protein": 0.9, "fat": 0.2, "carbs": 5.4},
    "胡萝卜": {"calories": 25, "protein": 1.0, "fat": 0.2, "carbs": 5.8},
    "豆腐": {"calories": 73, "protein": 8.1, "fat": 3.7, "carbs": 4.2},
    "西兰花": {"calories": 34, "protein": 4.3, "fat": 0.6, "carbs": 5.2},
    "菠菜": {"calories": 23, "protein": 2.9, "fat": 0.4, "carbs": 3.6},

    # 调味品
    "冰糖": {"calories": 397, "protein": 0.0, "fat": 0.0, "carbs": 99.3},
    "白糖": {"calories": 400, "protein": 0.0, "fat": 0.0, "carbs": 99.9},
    "生抽": {"calories": 53, "protein": 5.6, "fat": 0.1, "carbs": 7.9},
    "老抽": {"calories": 62, "protein": 4.8, "fat": 0.3, "carbs": 10.1},
    "料酒": {"calories": 61, "protein": 0.3, "fat": 0.0, "carbs": 5.0},
    "食用油": {"calories": 899, "protein": 0.0, "fat": 99.9, "carbs": 0.0},

    # 主食
    "米饭": {"calories": 116, "protein": 2.6, "fat": 0.3, "carbs": 25.6},
    "面条": {"calories": 110, "protein": 3.4, "fat": 0.3, "carbs": 24.3},
    "面粉": {"calories": 344, "protein": 11.2, "fat": 1.5, "carbs": 73.6},

    # 蛋奶
    "鸡蛋": {"calories": 144, "protein": 13.3, "fat": 8.8, "carbs": 2.8},
    "牛奶": {"calories": 54, "protein": 3.0, "fat": 3.2, "carbs": 3.4},

    # 水果
    "苹果": {"calories": 52, "protein": 0.3, "fat": 0.2, "carbs": 13.8},
    "柠檬": {"calories": 29, "protein": 1.1, "fat": 0.3, "carbs": 9.3},
    "芒果": {"calories": 60, "protein": 0.8, "fat": 0.4, "carbs": 15.0},
}


def nutrition_lookup(query: str) -> str:
    """
    查询食材营养信息

    Args:
        query: 查询字符串，格式为 "食材名 [重量g]"
               例如: "五花肉 500g" 或 "番茄"

    Returns:
        营养信息文本
    """
    query = query.strip()
    if not query:
        return "请提供食材名称，格式: 食材名 重量g（如: 五花肉 500g）"

    # 解析食材名和重量
    parts = query.replace("g", "").replace("克", "").split()
    ingredient = parts[0]
    amount = 100  # 默认100g

    if len(parts) > 1:
        try:
            amount = float(parts[1])
        except ValueError:
            pass

    # 查找食材
    matched_key = None
    for key in NUTRITION_DB:
        if key in ingredient or ingredient in key:
            matched_key = key
            break

    if not matched_key:
        # 尝试模糊匹配
        for key in NUTRITION_DB:
            if any(char in key for char in ingredient if char.strip()):
                matched_key = key
                break

    if not matched_key:
        available = ", ".join(list(NUTRITION_DB.keys())[:15])
        return f"未找到 '{ingredient}' 的营养数据。可查询的食材: {available} 等"

    data = NUTRITION_DB[matched_key]
    ratio = amount / 100.0

    result = f"{matched_key} ({amount}g) 的营养信息:\n"
    result += f"  热量: {data['calories'] * ratio:.1f} kcal\n"
    result += f"  蛋白质: {data['protein'] * ratio:.1f}g\n"
    result += f"  脂肪: {data['fat'] * ratio:.1f}g\n"
    result += f"  碳水化合物: {data['carbs'] * ratio:.1f}g"

    return result


class NutritionLookupTool:
    """营养查询工具封装"""

    @staticmethod
    def create() -> Tool:
        return Tool(
            name="nutrition_lookup",
            description="查询食材的营养信息（热量、蛋白质、脂肪、碳水）。输入格式: '食材名 重量g'，如'五花肉 500g'",
            func=nutrition_lookup,
            parameters_hint="食材名 + 重量，如: '鸡胸肉 200g' 或 '番茄 150g'"
        )
