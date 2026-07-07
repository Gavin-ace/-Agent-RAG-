"""
多轮对话上下文管理模块
支持对话历史维护、指代消解、过滤条件继承
"""

import logging
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field


from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)


@dataclass
class ConversationTurn:
    """单轮对话记录"""
    user_query: str
    route_type: str  # 'list', 'detail', 'general'
    filters: Dict[str, Any] = field(default_factory=dict)
    retrieved_docs: List[str] = field(default_factory=list)  # 文档名称列表
    answer: str = ""
    timestamp: float = field(default_factory=time.time)
    rewritten_query: str = ""


class ConversationManager:
    """
    多轮对话管理器
    维护对话历史，支持指代消解和上下文继承
    """

    def __init__(self, llm=None, max_history: int = 5):
        """
        Args:
            llm: LLM 实例，用于指代消解（可选）
            max_history: 最大保留历史轮数
        """
        self.llm = llm
        self.max_history = max_history
        self.history: List[ConversationTurn] = []
        self._resolve_prompt = ChatPromptTemplate.from_template("""
你是一个对话理解专家。请结合对话历史，理解用户当前问题的真实意图，消除其中的指代和省略。

对话历史:
{history}

用户当前问题: {current_query}

请分析:
1. 当前问题中是否有指代词（如"它"、"那个"、"这个"、"那"、"这"）或省略？
2. 如果有，结合历史推断出完整的问题含义

请返回完整的、可以独立理解的问题（不要解释，只返回重写后的问题）:
""")

    def add_turn(self, turn: ConversationTurn):
        """添加一轮对话"""
        self.history.append(turn)
        # 保持历史长度在限制内
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
        logger.info(f"对话历史: 当前 {len(self.history)} 轮")

    def get_last_turn(self) -> Optional[ConversationTurn]:
        """获取上一轮对话"""
        return self.history[-1] if self.history else None

    def get_last_filters(self) -> Dict[str, Any]:
        """获取上一轮的过滤条件（用于继承）"""
        last = self.get_last_turn()
        return last.filters if last else {}

    def get_last_route_type(self) -> Optional[str]:
        """获取上一轮的路由类型"""
        last = self.get_last_turn()
        return last.route_type if last else None

    def get_context_string(self) -> str:
        """将对话历史格式化为字符串，供 LLM 参考"""
        if not self.history:
            return ""

        lines = []
        for i, turn in enumerate(self.history, 1):
            lines.append(f"用户: {turn.user_query}")
            # 简化答案摘要，避免过长
            answer_preview = turn.answer[:150] + "..." if len(turn.answer) > 150 else turn.answer
            lines.append(f"助手: {answer_preview}")
            if turn.filters:
                lines.append(f"[过滤条件: {turn.filters}]")

        return "\n".join(lines)

    def has_reference(self, query: str) -> bool:
        """
        简单判断查询中是否可能包含指代

        Args:
            query: 用户查询

        Returns:
            是否可能包含指代
        """
        reference_keywords = [
            '那', '这', '它', '那个', '这个', '它们',
            '呢', '换一个', '换成', '换一个', '其他的',
            '上面', '刚才', '之前', '那个菜', '这道菜'
        ]
        # 查询过短且包含指代词
        if len(query) < 15:
            for kw in reference_keywords:
                if kw in query:
                    return True
        return False

    def resolve_reference(self, current_query: str) -> str:
        """
        指代消解：将包含指代的查询重写为完整查询

        Args:
            current_query: 当前用户查询

        Returns:
            消解后的完整查询
        """
        if not self.history or not self.llm:
            return current_query

        if not self.has_reference(current_query):
            return current_query

        history_str = self.get_context_string()

        chain = self._resolve_prompt | self.llm | StrOutputParser()
        try:
            resolved = chain.invoke({
                "history": history_str,
                "current_query": current_query
            }).strip()

            if resolved and resolved != current_query:
                logger.info(f"指代消解: '{current_query}' → '{resolved}'")
                return resolved
        except Exception as e:
            logger.warning(f"指代消解失败: {e}")

        return current_query

    def inherit_filters(self, current_query: str, current_filters: Dict[str, Any]) -> Dict[str, Any]:
        """
        继承上一轮的过滤条件
        如果当前查询没有明确的过滤条件，且上一轮有，则继承

        Args:
            current_query: 当前查询
            current_filters: 当前提取到的过滤条件

        Returns:
            合并后的过滤条件
        """
        if current_filters:
            # 当前查询已有过滤条件，不继承
            return current_filters

        last_filters = self.get_last_filters()
        if not last_filters:
            return {}

        # 检查当前查询是否有"换一个"、"其他的"等暗示继承的词
        inherit_keywords = ['换', '其他', '别的', '再来', '还有', '呢']
        should_inherit = any(kw in current_query for kw in inherit_keywords)

        if should_inherit:
            logger.info(f"继承上一轮过滤条件: {last_filters}")
            return last_filters

        return {}

    def get_recommended_dishes(self) -> List[str]:
        """获取上一轮推荐过的菜品名称（用于去重）"""
        last = self.get_last_turn()
        if last:
            return last.retrieved_docs
        return []

    def clear(self):
        """清空对话历史"""
        self.history.clear()
        logger.info("对话历史已清空")
