"""
Query Decomposition 复杂问题拆解模块
将复合问题拆解为多个子问题，分别检索，最后合并答案
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)


@dataclass
class SubQuery:
    """子问题"""
    query: str
    intent: str  # 'list', 'detail', 'general', 'compare'
    priority: int  # 优先级，数字越小越高


@dataclass
class DecompositionResult:
    """拆解结果"""
    needs_decomposition: bool
    sub_queries: List[SubQuery] = field(default_factory=list)
    original_query: str = ""
    reasoning: str = ""


@dataclass
class SubAnswer:
    """子问题答案"""
    sub_query: str
    intent: str
    docs: List[Document] = field(default_factory=list)
    answer: str = ""


class QueryDecomposer:
    """
    复杂问题拆解器
    判断用户问题是否需要拆解，如果是则生成子问题
    """

    def __init__(self, llm):
        """
        Args:
            llm: LLM 实例
        """
        self.llm = llm

        self.analysis_prompt = ChatPromptTemplate.from_template("""
你是一个查询分析专家。请分析用户的问题，判断是否需要拆解为多个子问题。

用户问题: {query}

判断标准:
1. 包含"并且"、"同时"、"另外"、"还有"等连接词连接的多个意图
2. 涉及多个不同实体的对比（如"A和B哪个更好"）
3. 同时需要列表和详情（如"推荐几个菜，告诉我一个的做法"）
4. 需要多步推理才能回答的复合问题

如果需要拆解，请返回 JSON 格式（不要包含其他内容）:
{{
  "needs_decomposition": true,
  "reasoning": "拆解原因说明",
  "sub_queries": [
    {{"query": "子问题1", "intent": "list", "priority": 1}},
    {{"query": "子问题2", "intent": "detail", "priority": 2}}
  ]
}}

如果不需要拆解（问题已经是单一意图），返回:
{{
  "needs_decomposition": false,
  "reasoning": "无需拆解的原因",
  "sub_queries": []
}}

intent 类型: list(列表推荐), detail(详细做法), general(一般问答), compare(对比分析)
""")

    def analyze(self, query: str) -> DecompositionResult:
        """
        分析查询是否需要拆解

        Args:
            query: 用户查询

        Returns:
            DecompositionResult
        """
        chain = self.analysis_prompt | self.llm | StrOutputParser()
        response = chain.invoke({"query": query}).strip()

        try:
            import json
            start = response.find('{')
            end = response.rfind('}') + 1
            if start >= 0 and end > start:
                data = json.loads(response[start:end])
            else:
                return DecompositionResult(
                    needs_decomposition=False,
                    original_query=query,
                    reasoning="解析失败，使用原始查询"
                )

            needs = data.get("needs_decomposition", False)
            sub_queries = []
            for sq in data.get("sub_queries", []):
                sub_queries.append(SubQuery(
                    query=sq.get("query", ""),
                    intent=sq.get("intent", "general"),
                    priority=sq.get("priority", 1)
                ))

            # 按优先级排序
            sub_queries.sort(key=lambda x: x.priority)

            logger.info(f"查询分析: needs_decomposition={needs}, sub_queries={len(sub_queries)}")
            return DecompositionResult(
                needs_decomposition=needs,
                sub_queries=sub_queries,
                original_query=query,
                reasoning=data.get("reasoning", "")
            )

        except Exception as e:
            logger.warning(f"查询拆解分析失败: {e}")
            return DecompositionResult(
                needs_decomposition=False,
                original_query=query,
                reasoning=f"解析异常: {e}"
            )


class AnswerSynthesizer:
    """
    答案合成器
    将多个子问题的答案合并为最终答案
    """

    def __init__(self, llm):
        """
        Args:
            llm: LLM 实例
        """
        self.llm = llm

        self.synthesize_prompt = ChatPromptTemplate.from_template("""
你是一个专业的烹饪助手。用户提出了一个复合问题，我们将其拆解为多个子问题并分别得到了答案。
请将这些子答案整合为一个连贯、完整的最终回答。

用户原始问题: {original_query}

子问题及答案:
{sub_answers}

整合要求:
1. 直接回答用户的原始问题，不要提及"子问题"或"拆解"过程
2. 保持信息的完整性，不遗漏重要内容
3. 按照逻辑顺序组织，使回答自然流畅
4. 如果子答案之间有冲突，以更详细的答案为准
5. 使用清晰的结构（标题、列表等）组织内容

最终回答:
""")

    def synthesize(self, original_query: str, sub_answers: List[SubAnswer]) -> str:
        """
        合成最终答案

        Args:
            original_query: 原始查询
            sub_answers: 子问题答案列表

        Returns:
            合成后的最终答案
        """
        if not sub_answers:
            return "抱歉，无法找到相关信息来回答您的问题。"

        if len(sub_answers) == 1:
            return sub_answers[0].answer

        # 构建子答案文本
        sub_answers_text = ""
        for i, sa in enumerate(sub_answers, 1):
            sub_answers_text += f"\n子问题 {i}: {sa.sub_query}\n"
            sub_answers_text += f"类型: {sa.intent}\n"
            sub_answers_text += f"答案: {sa.answer}\n"
            sub_answers_text += "-" * 40 + "\n"

        chain = self.synthesize_prompt | self.llm | StrOutputParser()
        response = chain.invoke({
            "original_query": original_query,
            "sub_answers": sub_answers_text
        }).strip()

        return response

    def synthesize_list_and_detail(self, list_answer: str, detail_answer: str,
                                     original_query: str) -> str:
        """
        专门处理列表+详情类型的合成

        Args:
            list_answer: 列表类答案
            detail_answer: 详情类答案
            original_query: 原始查询

        Returns:
            合成后的答案
        """
        prompt = ChatPromptTemplate.from_template("""
用户的问题同时需要菜品推荐和详细做法。请将以下两部分信息整合为一个连贯的回答。

用户问题: {original_query}

菜品推荐: {list_answer}

详细做法: {detail_answer}

要求:
1. 先给出推荐列表，再给出详细做法
2. 保持结构清晰，使用 Markdown 格式
3. 自然过渡，不要出现"根据子问题"之类的表述

回答:
""")

        chain = prompt | self.llm | StrOutputParser()
        return chain.invoke({
            "original_query": original_query,
            "list_answer": list_answer,
            "detail_answer": detail_answer
        }).strip()
