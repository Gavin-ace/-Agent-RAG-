"""
Critic Agent - 审查专家
负责检查答案质量、忠实度，给出改进建议
"""

import logging
import json
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)


@dataclass
class CriticVerdict:
    """审查结论"""
    approved: bool  # 是否通过
    faithfulness_score: float  # 0-1
    completeness_score: float  # 0-1
    accuracy_score: float  # 0-1
    overall_score: float  # 0-1
    issues: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    feedback: str = ""  # 给 Generator 的反馈


class CriticAgent:
    """
    Critic Agent
    负责审查生成的答案，判断是否需要重新生成
    """

    def __init__(self, llm, approval_threshold: float = 0.7, max_revisions: int = 2):
        """
        Args:
            llm: LLM 实例
            approval_threshold: 通过阈值
            max_revisions: 最大修订次数
        """
        self.llm = llm
        self.threshold = approval_threshold
        self.max_revisions = max_revisions
        self.revision_count = 0

        self.review_prompt = ChatPromptTemplate.from_template("""
你是一个答案质量审查专家。请评估以下回答的质量。

用户问题: {question}

参考文档:
{context}

生成的回答:
{answer}

请从三个维度评估（每个维度 0-10 分）:

1. faithfulness（忠实度）: 回答是否基于参考文档，有无幻觉
2. completeness（完整性）: 回答是否完整解答了用户问题
3. accuracy（准确性）: 回答内容是否与文档一致，数据是否准确

请严格按 JSON 格式返回（不要包含其他内容）:
{{
  "faithfulness": 8,
  "completeness": 7,
  "accuracy": 9,
  "overall": 8,
  "issues": ["问题1", "问题2"],
  "suggestions": ["建议1", "建议2"],
  "approved": true
}}

评分标准:
- 9-10: 优秀，无需修改
- 7-8: 良好，可接受
- 5-6: 一般，建议修改
- 0-4: 较差，必须修改
- overall >= 7 且无严重问题 → approved = true
""")

    def review(self, question: str, answer: str, context_docs: List[Document]) -> CriticVerdict:
        """
        审查答案

        Args:
            question: 用户问题
            answer: 生成的答案
            context_docs: 参考文档

        Returns:
            CriticVerdict
        """
        context = "\n\n".join([
            f"【文档{i+1}】{doc.page_content[:1000]}"
            for i, doc in enumerate(context_docs[:3])
        ])

        chain = self.review_prompt | self.llm | StrOutputParser()
        response = chain.invoke({
            "question": question,
            "context": context,
            "answer": answer
        }).strip()

        try:
            start = response.find('{')
            end = response.rfind('}') + 1
            if start >= 0 and end > start:
                data = json.loads(response[start:end])
            else:
                return self._default_verdict()
        except Exception as e:
            logger.warning(f"Critic 解析失败: {e}")
            return self._default_verdict()

        faithfulness = data.get("faithfulness", 7) / 10.0
        completeness = data.get("completeness", 7) / 10.0
        accuracy = data.get("accuracy", 7) / 10.0
        overall = data.get("overall", 7) / 10.0

        approved = data.get("approved", overall >= self.threshold)

        # 生成反馈
        issues = data.get("issues", [])
        suggestions = data.get("suggestions", [])
        feedback = ""
        if not approved:
            feedback_parts = []
            if issues:
                feedback_parts.append("存在的问题: " + "; ".join(issues))
            if suggestions:
                feedback_parts.append("改进建议: " + "; ".join(suggestions))
            feedback = "\n".join(feedback_parts)

        verdict = CriticVerdict(
            approved=approved,
            faithfulness_score=faithfulness,
            completeness_score=completeness,
            accuracy_score=accuracy,
            overall_score=overall,
            issues=issues,
            suggestions=suggestions,
            feedback=feedback
        )

        logger.info(f"Critic: approved={approved}, scores={faithfulness:.1f}/{completeness:.1f}/{accuracy:.1f}")
        return verdict

    def review_and_iterate(self, question: str, answer: str,
                           context_docs: List[Document],
                           generator) -> Tuple[str, CriticVerdict]:
        """
        审查并迭代改进

        Args:
            question: 用户问题
            answer: 初始答案
            context_docs: 参考文档
            generator: GeneratorAgent 实例

        Returns:
            (最终答案, 最终审查结论)
        """
        current_answer = answer
        self.revision_count = 0

        for attempt in range(self.max_revisions + 1):
            verdict = self.review(question, current_answer, context_docs)

            if verdict.approved:
                if attempt > 0:
                    logger.info(f"Critic: 经过 {attempt} 次修订后通过")
                return current_answer, verdict

            if attempt < self.max_revisions:
                logger.info(f"Critic: 第 {attempt + 1} 次修订 (overall={verdict.overall_score:.2f})")
                self.revision_count += 1

                # 让 Generator 重新生成
                gen_result = generator.generate_with_feedback(
                    question, context_docs, current_answer, verdict.feedback
                )
                current_answer = gen_result.answer

        logger.warning(f"Critic: 达到最大修订次数 {self.max_revisions}")
        return current_answer, verdict

    def _default_verdict(self) -> CriticVerdict:
        """默认审查结论（解析失败时使用）"""
        return CriticVerdict(
            approved=True,
            faithfulness_score=0.7,
            completeness_score=0.7,
            accuracy_score=0.7,
            overall_score=0.7,
            issues=["审查解析失败，默认通过"],
            feedback=""
        )
