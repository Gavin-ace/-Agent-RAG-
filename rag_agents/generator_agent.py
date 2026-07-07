"""
Generator Agent - 生成专家
负责基于检索结果和工具输出生成最终答案
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """生成结果"""
    answer: str
    answer_type: str  # 'basic', 'step_by_step', 'list', 'with_tools'
    sources: List[str] = field(default_factory=list)  # 来源文档名
    tool_info: str = ""  # 工具提供的额外信息


class GeneratorAgent:
    """
    Generator Agent
    负责根据上下文、工具结果生成答案
    """

    def __init__(self, llm):
        self.llm = llm

        self.basic_prompt = ChatPromptTemplate.from_template("""
你是一位专业的烹饪助手。请根据以下信息回答用户的问题。

用户问题: {question}

相关食谱信息:
{context}

{tool_context}

请提供详细、实用的回答。如果信息不足，请诚实说明。使用 Markdown 格式。

回答:""")

        self.step_by_step_prompt = ChatPromptTemplate.from_template("""
你是一位专业的烹饪导师。请根据食谱信息，为用户提供详细的分步骤指导。

用户问题: {question}

相关食谱信息:
{context}

{tool_context}

请灵活组织回答，建议包含:

## 🥘 菜品介绍
[简要介绍菜品特点和难度]

## 🛒 所需食材
[列出主要食材和用量]

## 👨‍🍳 制作步骤
[详细的分步骤说明]

## 💡 制作技巧
[仅在有实用技巧时包含]

回答:""")

        self.list_prompt = ChatPromptTemplate.from_template("""
你是一位专业的烹饪助手。用户想要获取菜品推荐列表。

用户问题: {question}

检索到的相关菜品:
{context}

请以列表形式推荐菜品，包含菜名和一句话简介。使用 Markdown 格式。

回答:""")

        self.tool_enhanced_prompt = ChatPromptTemplate.from_template("""
你是一位专业的烹饪助手。请结合食谱信息和工具计算结果回答用户问题。

用户问题: {question}

相关食谱信息:
{context}

工具计算结果:
{tool_context}

请将工具结果自然融入回答中，确保数据准确。使用 Markdown 格式。

回答:""")

    def generate(self, question: str, docs: List[Document],
                  answer_type: str = "basic",
                  tool_result: str = "") -> GenerationResult:
        """
        生成答案

        Args:
            question: 用户问题
            docs: 检索到的文档
            answer_type: 答案类型
            tool_result: 工具结果（可选）

        Returns:
            GenerationResult
        """
        # 构建上下文
        context = self._build_context(docs)
        tool_context = f"工具计算结果:\n{tool_result}" if tool_result else ""

        # 选择 prompt
        if tool_result:
            prompt = self.tool_enhanced_prompt
            answer_type = "with_tools"
        elif answer_type == "step_by_step":
            prompt = self.step_by_step_prompt
        elif answer_type == "list":
            prompt = self.list_prompt
        else:
            prompt = self.basic_prompt

        chain = prompt | self.llm | StrOutputParser()
        answer = chain.invoke({
            "question": question,
            "context": context,
            "tool_context": tool_context
        }).strip()

        # 提取来源
        sources = []
        for doc in docs:
            dish_name = doc.metadata.get('dish_name', '')
            if dish_name and dish_name not in sources:
                sources.append(dish_name)

        return GenerationResult(
            answer=answer,
            answer_type=answer_type,
            sources=sources,
            tool_info=tool_result
        )

    def generate_with_feedback(self, question: str, docs: List[Document],
                                previous_answer: str, feedback: str) -> GenerationResult:
        """
        基于反馈重新生成

        Args:
            question: 用户问题
            docs: 文档
            previous_answer: 上一版答案
            feedback: Critic 的反馈

        Returns:
            GenerationResult
        """
        context = self._build_context(docs)

        refine_prompt = ChatPromptTemplate.from_template("""
你是一位专业的烹饪助手。之前的回答存在问题，请基于反馈重新生成。

用户问题: {question}

参考文档:
{context}

之前的回答:
{previous_answer}

反馈意见:
{feedback}

请生成改进后的回答（使用 Markdown 格式）:
""")

        chain = refine_prompt | self.llm | StrOutputParser()
        answer = chain.invoke({
            "question": question,
            "context": context,
            "previous_answer": previous_answer,
            "feedback": feedback
        }).strip()

        sources = [doc.metadata.get('dish_name', '') for doc in docs if doc.metadata.get('dish_name')]

        return GenerationResult(
            answer=answer,
            answer_type="refined",
            sources=sources
        )

    def _build_context(self, docs: List[Document], max_length: int = 8000) -> str:
        """构建上下文字符串"""
        if not docs:
            return "暂无相关食谱信息。"

        context_parts = []
        current_length = 0

        for i, doc in enumerate(docs, 1):
            metadata_info = f"【食谱 {i}】"
            if 'dish_name' in doc.metadata:
                metadata_info += f" {doc.metadata['dish_name']}"
            if 'category' in doc.metadata:
                metadata_info += f" | 分类: {doc.metadata['category']}"

            doc_text = f"{metadata_info}\n{doc.page_content}\n"

            if current_length + len(doc_text) > max_length:
                break

            context_parts.append(doc_text)
            current_length += len(doc_text)

        return "\n" + "=" * 50 + "\n".join(context_parts)
