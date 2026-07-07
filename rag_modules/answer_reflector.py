"""
答案质量反思模块 (Reflection)
在生成答案后做 faithfulness 检查，不合格则重新生成
"""

import logging
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)


@dataclass
class ClaimCheckResult:
    """单个声明的检查结果"""
    claim: str
    supported: bool
    evidence: str = ""
    confidence: float = 0.0


@dataclass
class ReflectionResult:
    """反思结果"""
    faithfulness_score: float  # 0-1
    claim_details: List[ClaimCheckResult] = field(default_factory=list)
    needs_regeneration: bool = False
    feedback: str = ""  # 重新生成的指导反馈
    refined_answer: str = ""  # 精炼后的答案（去除无依据内容）


class AnswerReflector:
    """
    答案反思器
    检查生成答案的忠实度，必要时精炼或重新生成
    """

    def __init__(self, llm, faithfulness_threshold: float = 0.7, max_retries: int = 2):
        """
        Args:
            llm: LLM 实例
            faithfulness_threshold: 忠实度阈值
            max_retries: 最大重试次数
        """
        self.llm = llm
        self.threshold = faithfulness_threshold
        self.max_retries = max_retries

        # 声明提取 prompt
        self.extract_prompt = ChatPromptTemplate.from_template("""
请将以下回答拆解为独立的事实性声明。每个声明应是可以被验证的独立事实陈述。

回答: {answer}

只返回 JSON 数组（不要包含其他内容）:
["声明1", "声明2", "声明3"]
""")

        # 声明验证 prompt
        self.verify_prompt = ChatPromptTemplate.from_template("""
请判断以下声明是否能从参考文档中找到支持。

参考文档:
{context}

声明: {claim}

只返回 JSON（不要包含其他内容）:
{{"supported": true, "evidence": "支持该声明的文档片段", "confidence": 0.9}}
""")

        # 答案精炼 prompt
        self.refine_prompt = ChatPromptTemplate.from_template("""
你是一个专业的烹饪助手。之前的回答中包含了一些缺乏文档支持的内容。
请基于参考文档，重新生成一个更忠实的回答。

用户问题: {question}

参考文档:
{context}

之前的回答:
{previous_answer}

需要修正的问题:
{feedback}

要求:
1. 只包含能从参考文档中找到依据的信息
2. 对于文档中没有的信息，明确说明"根据现有食谱信息无法确定"
3. 保持回答的实用性和完整性
4. 使用清晰的 Markdown 格式

重新生成的回答:
""")

    def extract_claims(self, answer: str) -> List[str]:
        """从答案中提取声明"""
        import json

        chain = self.extract_prompt | self.llm | StrOutputParser()
        response = chain.invoke({"answer": answer}).strip()

        try:
            start = response.find('[')
            end = response.rfind(']') + 1
            if start >= 0 and end > start:
                claims = json.loads(response[start:end])
                return [c for c in claims if isinstance(c, str) and c.strip()]
        except Exception as e:
            logger.warning(f"声明提取失败: {e}")

        return []

    def verify_claim(self, claim: str, context: str) -> ClaimCheckResult:
        """验证单个声明"""
        import json

        chain = self.verify_prompt | self.llm | StrOutputParser()
        response = chain.invoke({"context": context, "claim": claim}).strip()

        try:
            start = response.find('{')
            end = response.rfind('}') + 1
            if start >= 0 and end > start:
                result = json.loads(response[start:end])
                return ClaimCheckResult(
                    claim=claim,
                    supported=result.get("supported", False),
                    evidence=result.get("evidence", ""),
                    confidence=result.get("confidence", 0.5)
                )
        except Exception as e:
            logger.warning(f"声明验证失败: {e}")

        return ClaimCheckResult(claim=claim, supported=False, evidence="验证失败", confidence=0.0)

    def reflect(self, question: str, answer: str, context_docs: List[Document]) -> ReflectionResult:
        """
        对答案进行反思检查

        Args:
            question: 用户问题
            answer: 生成的答案
            context_docs: 参考文档

        Returns:
            ReflectionResult
        """
        if not context_docs:
            return ReflectionResult(faithfulness_score=1.0, needs_regeneration=False)

        # 构建上下文
        context = "\n\n".join([
            f"【文档{i+1}】{doc.page_content[:1000]}"
            for i, doc in enumerate(context_docs)
        ])

        # Step 1: 提取声明
        claims = self.extract_claims(answer)
        if not claims:
            logger.info("未提取到声明，跳过反思")
            return ReflectionResult(faithfulness_score=1.0, needs_regeneration=False)

        # Step 2: 验证每个声明
        claim_results = []
        supported_count = 0
        feedback_lines = []

        for claim in claims:
            result = self.verify_claim(claim, context)
            claim_results.append(result)
            if result.supported:
                supported_count += 1
            else:
                feedback_lines.append(f"- \"{claim}\" 缺乏文档支持")

        # 计算忠实度
        score = supported_count / len(claims) if claims else 1.0
        needs_regen = score < self.threshold

        # 生成反馈
        feedback = ""
        if needs_regen:
            feedback = "以下声明缺乏文档支持:\n" + "\n".join(feedback_lines)

        logger.info(f"反思结果: {supported_count}/{len(claims)} 声明有依据, score={score:.2f}, needs_regen={needs_regen}")

        return ReflectionResult(
            faithfulness_score=score,
            claim_details=claim_results,
            needs_regeneration=needs_regen,
            feedback=feedback
        )

    def regenerate_with_feedback(self, question: str, answer: str,
                                   context_docs: List[Document],
                                   feedback: str) -> str:
        """
        基于反馈重新生成答案

        Args:
            question: 用户问题
            answer: 原答案
            context_docs: 参考文档
            feedback: 反馈信息

        Returns:
            精炼后的答案
        """
        context = "\n\n".join([
            f"【文档{i+1}】{doc.page_content[:1000]}"
            for i, doc in enumerate(context_docs)
        ])

        chain = self.refine_prompt | self.llm | StrOutputParser()
        refined = chain.invoke({
            "question": question,
            "context": context,
            "previous_answer": answer,
            "feedback": feedback
        }).strip()

        return refined

    def reflect_and_refine(self, question: str, answer: str,
                           context_docs: List[Document]) -> Tuple[str, ReflectionResult]:
        """
        完整的反思-精炼流程

        Args:
            question: 用户问题
            answer: 初始生成的答案
            context_docs: 参考文档

        Returns:
            (最终答案, 反思结果)
        """
        current_answer = answer
        final_result = None

        for attempt in range(self.max_retries + 1):
            result = self.reflect(question, current_answer, context_docs)
            final_result = result

            if not result.needs_regeneration:
                if attempt > 0:
                    logger.info(f"经过 {attempt} 次反思修正，答案通过忠实度检查")
                return current_answer, result

            if attempt < self.max_retries:
                logger.info(f"反思第 {attempt + 1} 次: 忠实度 {result.faithfulness_score:.2f}，尝试精炼")
                current_answer = self.regenerate_with_feedback(
                    question, current_answer, context_docs, result.feedback
                )

        logger.warning(f"经过 {self.max_retries} 次反思仍未达标，返回最后一次答案")
        return current_answer, final_result


class AnswerQualityChecker:
    """
    答案质量综合检查器
    除忠实度外，还检查答案的完整性和实用性
    """

    def __init__(self, llm):
        self.llm = llm
        self.quality_prompt = ChatPromptTemplate.from_template("""
请评估以下回答的质量，从三个维度打分（0-10分）:

用户问题: {question}
参考文档: {context}
生成的回答: {answer}

评估维度:
1. completeness: 回答是否完整地解答了用户问题
2. accuracy: 回答内容是否与参考文档一致
3. usefulness: 回答是否实用、可操作

只返回 JSON:
{{"completeness": 8, "accuracy": 9, "usefulness": 7, "overall": 8, "issues": ["问题1", "问题2"]}}
""")

    def check_quality(self, question: str, answer: str,
                      context_docs: List[Document]) -> Dict[str, Any]:
        """
        综合质量检查

        Returns:
            包含各维度分数和问题列表的字典
        """
        import json

        context = "\n\n".join([doc.page_content[:1000] for doc in context_docs])

        chain = self.quality_prompt | self.llm | StrOutputParser()
        response = chain.invoke({
            "question": question,
            "context": context,
            "answer": answer
        }).strip()

        try:
            start = response.find('{')
            end = response.rfind('}') + 1
            if start >= 0 and end > start:
                return json.loads(response[start:end])
        except Exception as e:
            logger.warning(f"质量检查解析失败: {e}")

        return {"completeness": 5, "accuracy": 5, "usefulness": 5, "overall": 5, "issues": ["检查失败"]}
