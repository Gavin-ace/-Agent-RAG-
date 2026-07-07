"""
食材替换建议工具
当用户缺少某种食材时，提供替代方案
"""

import logging
from .tool_registry import Tool

logger = logging.getLogger(__name__)

# 食材替换数据库
SUBSTITUTE_DB = {
    # 调味品替换
    "生抽": [
        {"substitute": "老抽", "ratio": "1:1", "note": "颜色会更深，用量减半效果更佳"},
        {"substitute": "蚝油+少许水", "ratio": "1:1", "note": "鲜味相似，但略有蚝油风味"},
    ],
    "老抽": [
        {"substitute": "生抽", "ratio": "1:1", "note": "颜色较浅，可加少许糖上色"},
        {"substitute": "酱油膏", "ratio": "1:1", "note": "颜色和浓稠度相近"},
    ],
    "料酒": [
        {"substitute": "黄酒", "ratio": "1:1", "note": "效果几乎相同"},
        {"substitute": "啤酒", "ratio": "1:1", "note": "可去腥，但风味略有不同"},
        {"substitute": "白葡萄酒", "ratio": "1:1", "note": "适合海鲜类菜品"},
    ],
    "蚝油": [
        {"substitute": "生抽+少许糖", "ratio": "1:1", "note": "缺少蚝油的鲜味，但可替代"},
        {"substitute": "蘑菇酱", "ratio": "1:1", "note": "素食者友好"},
    ],
    "白糖": [
        {"substitute": "冰糖", "ratio": "1:1", "note": "效果相似，冰糖更亮泽"},
        {"substitute": "蜂蜜", "ratio": "1:0.7", "note": "蜂蜜更甜，用量减少30%"},
        {"substitute": "红糖", "ratio": "1:1", "note": "颜色偏深，有糖蜜风味"},
    ],
    "冰糖": [
        {"substitute": "白糖", "ratio": "1:1", "note": "效果相似，但缺少冰糖的清甜"},
        {"substitute": "蜂蜜", "ratio": "1:0.7", "note": "用量减少30%"},
    ],

    # 蛋白质替换
    "鸡胸肉": [
        {"substitute": "鸡腿肉", "ratio": "1:1", "note": "更嫩滑，但脂肪略高"},
        {"substitute": "猪里脊", "ratio": "1:1", "note": "口感相近"},
        {"substitute": "豆腐", "ratio": "1:1.5", "note": "素食替代，需调整烹饪时间"},
    ],
    "五花肉": [
        {"substitute": "梅花肉", "ratio": "1:1", "note": "脂肪略少，口感相似"},
        {"substitute": "牛腩", "ratio": "1:1", "note": "风味不同，但炖煮效果好"},
    ],
    "虾": [
        {"substitute": "鱿鱼", "ratio": "1:1", "note": "口感不同，但烹饪方式相似"},
        {"substitute": "鸡肉丁", "ratio": "1:1", "note": "非海鲜替代"},
    ],
    "鸡蛋": [
        {"substitute": "鸭蛋", "ratio": "1:1", "note": "味道更浓郁"},
        {"substitute": "豆腐（素食）", "ratio": "1个蛋:100g豆腐", "note": "适合炒菜类"},
    ],

    # 蔬菜替换
    "番茄": [
        {"substitute": "番茄酱", "ratio": "1个番茄:2汤匙酱", "note": "风味浓缩，需减少用量"},
        {"substitute": "西瓜皮（去皮）", "ratio": "1:1", "note": "口感相似，但甜度不同"},
    ],
    "青椒": [
        {"substitute": "彩椒", "ratio": "1:1", "note": "颜色更丰富，辣度更低"},
        {"substitute": "尖椒", "ratio": "1:0.7", "note": "更辣，用量减少"},
    ],
    "土豆": [
        {"substitute": "山药", "ratio": "1:1", "note": "口感相似，更黏糯"},
        {"substitute": "芋头", "ratio": "1:1", "note": "口感绵密"},
    ],

    # 其他
    "淀粉": [
        {"substitute": "面粉", "ratio": "1:1.5", "note": "勾芡效果略差"},
        {"substitute": "土豆淀粉", "ratio": "1:1", "note": "效果几乎相同"},
    ],
    "食用油": [
        {"substitute": "黄油", "ratio": "1:1", "note": "西式风味，烟点较低"},
        {"substitute": "猪油", "ratio": "1:1", "note": "更香，中式传统用油"},
    ],
    "牛奶": [
        {"substitute": "椰浆", "ratio": "1:1", "note": "适合甜品，有椰香"},
        {"substitute": "豆浆", "ratio": "1:1", "note": "素食替代"},
    ],
}


def find_substitute(query: str) -> str:
    """
    查找食材替代方案

    Args:
        query: 食材名称，如 "生抽" 或 "没有生抽怎么办"

    Returns:
        替代方案文本
    """
    query = query.strip()
    if not query:
        return "请提供需要替换的食材名称，如 '生抽' 或 '没有鸡胸肉用什么代替'"

    # 提取食材名
    matched_key = None
    for key in SUBSTITUTE_DB:
        if key in query:
            matched_key = key
            break

    if not matched_key:
        # 尝试模糊匹配
        for key in SUBSTITUTE_DB:
            if any(char in key for char in query if len(char.strip()) > 0):
                matched_key = key
                break

    if not matched_key:
        available = ", ".join(SUBSTITUTE_DB.keys())
        return f"未找到 '{query}' 的替代方案。可查询的食材: {available}"

    substitutes = SUBSTITUTE_DB[matched_key]
    result = f"'{matched_key}' 的替代方案:\n"
    for i, sub in enumerate(substitutes, 1):
        result += f"\n{i}. {sub['substitute']}\n"
        result += f"   用量比例: {sub['ratio']}\n"
        result += f"   说明: {sub['note']}"

    return result


class IngredientSubstituteTool:
    """食材替换工具封装"""

    @staticmethod
    def create() -> Tool:
        return Tool(
            name="ingredient_substitute",
            description="查找食材的替代方案。当用户缺少某种食材时使用",
            func=find_substitute,
            parameters_hint="食材名称，如 '生抽' 或 '没有鸡胸肉用什么代替'"
        )
