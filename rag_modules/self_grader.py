"""
Self-RAG 检索质量自审查模块
实现 retrieve → grade → decide 循环，确保检索结果质量
"""

import logging
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)


@dataclass
class GradingResult:
    """评分结果"""
    doc_index: int
    score: str  # 'relevant', 'ambiguous', 'irrelevant'
    reason: str


@dataclass
class SelfGradingResult:
    """整体评分结果"""
    results: List[GradingResult]
    overall_score: float  # 0-1, relevant 文档占比
    needs_retrieval: bool  # 是否需要重新检索
    rewrite_suggestion: str  # 查询重写建议


class SelfGrader:
    """
    Self-RAG 检索质量评分器
    对检索到的文档进行相关性评分，决定是否需要重新检索
    """

    def __init__(self, llm, max_retries: int = 2):
        """
        Args:
            llm: LLM 实例
            max_retries: 最大重试次数
        """
        self.llm = llm
        self.max_retries = max_retries
        self.grading_prompt = ChatPromptTemplate.from_template("""
你是一个文档相关性评估专家。请判断以下文档片段是否与用户问题相关。

用户问题: {query}

文档片段:
{doc_content}

请严格按以下 JSON 格式返回（不要包含其他内容）:
{{"score": "relevant", "reason": "简要说明原因"}}

评分标准:
- "relevant": 文档包含能直接回答问题的信息
- "ambiguous": 文档部分相关，但信息不完整或有歧义
- "irrelevant": 文档与问题无关，或完全无法回答问题
""")

        self.batch_grading_prompt = ChatPromptTemplate.from_template("""
你是一个文档相关性评估专家。请逐一判断以下文档片段是否与用户问题相关。

用户问题: {query}

文档片段列表:
{docs_text}

请对每个文档片段评分，严格按以下 JSON 数组格式返回（不要包含其他内容）:
[
  {{"index": 0, "score": "relevant", "reason": "简要说明原因"}},
  {{"index": 1, "score": "irrelevant", "reason": "简要说明原因"}}
]

评分标准:
- "relevant": 文档包含能直接回答问题的信息
- "ambiguous": 文档部分相关，但信息不完整或有歧义
- "irrelevant": 文档与问题无关，或完全无法回答问题
""")

        self.rewrite_prompt = ChatPromptTemplate.from_template("""
你是一个查询优化专家。用户的问题经过检索后，大部分检索结果不相关。
请分析原因并生成一个更精确的查询，以提高检索命中率。

原始查询: {query}
检索结果摘要:
{grading_summary}

重写原则:
1. 保留原始查询的核心意图
2. 使用更具体、更精确的关键词
3. 如果是菜品查询，尽量使用标准菜名
4. 去除可能导致歧义的模糊词汇

只返回重写后的查询（一句话）:
""")

    def grade_single(self, query: str, doc: Document) -> GradingResult:
        """对单个文档评分"""
        chain = self.grading_prompt | self.llm | StrOutputParser()
        response = chain.invoke({
            "query": query,
            "doc_content": doc.page_content[:1000]  # 截断避免过长
        }).strip()

        try:
            import json
            # 尝试从响应中提取 JSON
            if response.startswith('{'):
                result = json.loads(response)
            else:
                # 尝试找到 JSON 部分
                start = response.find('{')
                end = response.rfind('}') + 1
                if start >= 0 and end > start:
                    result = json.loads(response[start:end])
                else:
                    result = {"score": "ambiguous", "reason": "无法解析评分结果"}

            score = result.get("score", "ambiguous")
            if score not in ("relevant", "ambiguous", "irrelevant"):
                score = "ambiguous"

            return GradingResult(
                doc_index=0,
                score=score,
                reason=result.get("reason", "")
            )
        except Exception as e:
            logger.warning(f"解析评分结果失败: {e}, 原始响应: {response}")
            return GradingResult(doc_index=0, score="ambiguous", reason="解析失败")

    def grade_batch(self, query: str, docs: List[Document]) -> List[GradingResult]:
        """批量评分（一次 LLM 调用评所有文档）"""
        if not docs:
            return []

        # 构建文档文本
        docs_text = ""
        for i, doc in enumerate(docs):
            content_preview = doc.page_content[:1000].replace('\n', ' ')
            dish_name = doc.metadata.get('dish_name', '未知')
            docs_text += f"\n[文档 {i}] ({dish_name}) {content_preview}\n"

        chain = self.batch_grading_prompt | self.llm | StrOutputParser()
        response = chain.invoke({
            "query": query,
            "docs_text": docs_text
        }).strip()

        try:
            import json
            # 提取 JSON 数组
            start = response.find('[')
            end = response.rfind(']') + 1
            if start >= 0 and end > start:
                results_data = json.loads(response[start:end])
            else:
                # fallback: 全部标记为 ambiguous
                results_data = [{"index": i, "score": "ambiguous", "reason": "解析失败"}
                                for i in range(len(docs))]

            results = []
            for item in results_data:
                idx = item.get("index", 0)
                score = item.get("score", "ambiguous")
                if score not in ("relevant", "ambiguous", "irrelevant"):
                    score = "ambiguous"
                results.append(GradingResult(
                    doc_index=idx,
                    score=score,
                    reason=item.get("reason", "")
                ))

            # 确保结果数量与文档数量一致
            while len(results) < len(docs):
                results.append(GradingResult(
                    doc_index=len(results),
                    score="ambiguous",
                    reason="未获得评分"
                ))

            return results[:len(docs)]

        except Exception as e:
            logger.warning(f"批量评分解析失败: {e}")
            return [GradingResult(i, "ambiguous", "解析失败") for i in range(len(docs))]

    def evaluate_and_decide(self, query: str, docs: List[Document]) -> SelfGradingResult:
        """
        评估检索结果并决定是否需要重新检索

        Args:
            query: 用户查询
            docs: 检索到的文档列表

        Returns:
            SelfGradingResult 包含评分和决策
        """
        if not docs:
            return SelfGradingResult(
                results=[],
                overall_score=0.0,
                needs_retrieval=True,
                rewrite_suggestion=query
            )

        # 批量评分
        results = self.grade_batch(query, docs)

        # 计算整体分数
        relevant_count = sum(1 for r in results if r.score == "relevant")
        overall_score = relevant_count / len(results) if results else 0.0

        # 决策: 如果 relevant 文档不足 50%，建议重新检索
        needs_retrieval = overall_score < 0.33

        # 生成重写建议
        rewrite_suggestion = query
        if needs_retrieval:
            summary = "; ".join([f"文档{r.doc_index}: {r.score}({r.reason})" for r in results[:3]])
            rewrite_chain = self.rewrite_prompt | self.llm | StrOutputParser()
            try:
                rewrite_suggestion = rewrite_chain.invoke({
                    "query": query,
                    "grading_summary": summary
                }).strip()
            except Exception as e:
                logger.warning(f"生成重写建议失败: {e}")
                rewrite_suggestion = query

        return SelfGradingResult(
            results=results,
            overall_score=overall_score,
            needs_retrieval=needs_retrieval,
            rewrite_suggestion=rewrite_suggestion
        )


class CRAGGrader:
    """
    Corrective RAG 答案质量审查器
    检查生成的答案是否忠实于检索文档
    """

    def __init__(self, llm, faithfulness_threshold: float = 0.7):
        """
        Args:
            llm: LLM 实例
            faithfulness_threshold: 忠实度阈值，低于此值需要重新生成
        """
        self.llm = llm
        self.threshold = faithfulness_threshold

        self.claim_extraction_prompt = ChatPromptTemplate.from_template("""
请将以下回答拆解为独立的事实性声明（claims）。
每个声明应该是一个可以被验证为真或假的独立事实陈述。

回答: {answer}

请以 JSON 数组格式返回每个声明（不要包含其他内容）:
["声明1", "声明2", "声明3"]
""")

        self.fact_check_prompt = ChatPromptTemplate.from_template("""
请判断以下声明是否能从提供的参考文档中找到支持。

参考文档:
{context}

声明: {claim}

请严格按以下 JSON 格式返回（不要包含其他内容）:
{{"supported": true, "evidence": "支持该声明的文档片段（如有）", "confidence": 0.9}}

评分说明:
- supported=true: 文档中有明确信息支持该声明
- supported=false: 文档中没有信息支持该声明，或与文档矛盾
- confidence: 0-1，对判断的置信度
""")

    def check_faithfulness(self, answer: str, context_docs: List[Document]) -> Tuple[float, List[Dict]]:
        """
        检查答案的忠实度

        Args:
            answer: 生成的答案
            context_docs: 参考文档

        Returns:
            (faithfulness_score, claim_details)
            faithfulness_score: 0-1，有依据的声明占比
            claim_details: 每个声明的详细检查结果
        """
        import json

        # Step 1: 提取声明
        extract_chain = self.claim_extraction_prompt | self.llm | StrOutputParser()
        claims_response = extract_chain.invoke({"answer": answer}).strip()

        try:
            start = claims_response.find('[')
            end = claims_response.rfind(']') + 1
            if start >= 0 and end > start:
                claims = json.loads(claims_response[start:end])
            else:
                # 没有提取到声明，返回默认值
                return 1.0, [{"claim": "无法提取声明", "supported": True, "confidence": 0.5}]
        except Exception as e:
            logger.warning(f"声明提取失败: {e}")
            return 1.0, [{"claim": "声明提取失败", "supported": True, "confidence": 0.5}]

        if not claims:
            return 1.0, []

        # 构建上下文
        context = "\n\n".join([
            f"【文档{i+1}】{doc.page_content[:1000]}"
            for i, doc in enumerate(context_docs)
        ])

        # Step 2: 逐个检查声明
        check_chain = self.fact_check_prompt | self.llm | StrOutputParser()
        claim_details = []
        supported_count = 0

        for claim in claims:
            if not isinstance(claim, str) or not claim.strip():
                continue

            try:
                check_response = check_chain.invoke({
                    "context": context,
                    "claim": claim.strip()
                }).strip()

                start = check_response.find('{')
                end = check_response.rfind('}') + 1
                if start >= 0 and end > start:
                    result = json.loads(check_response[start:end])
                    supported = result.get("supported", False)
                    if supported:
                        supported_count += 1
                    claim_details.append({
                        "claim": claim,
                        "supported": supported,
                        "evidence": result.get("evidence", ""),
                        "confidence": result.get("confidence", 0.5)
                    })
                else:
                    claim_details.append({
                        "claim": claim,
                        "supported": False,
                        "evidence": "无法解析检查结果",
                        "confidence": 0.0
                    })
            except Exception as e:
                logger.warning(f"声明检查失败: {e}")
                claim_details.append({
                    "claim": claim,
                    "supported": False,
                    "evidence": f"检查出错: {e}",
                    "confidence": 0.0
                })

        # 计算忠实度分数
        total = len(claim_details)
        score = supported_count / total if total > 0 else 1.0

        logger.info(f"Faithfulness 检查: {supported_count}/{total} 声明有依据, 分数={score:.2f}")
        return score, claim_details

    def needs_regeneration(self, answer: str, context_docs: List[Document]) -> Tuple[bool, float, List[Dict]]:
        """
        判断答案是否需要重新生成

        Returns:
            (needs_regen, score, details)
        """
        score, details = self.check_faithfulness(answer, context_docs)
        return score < self.threshold, score, details

    def generate_feedback(self, claim_details: List[Dict]) -> str:
        """
        基于检查结果生成反馈，用于指导重新生成

        Args:
            claim_details: 声明检查结果

        Returns:
            反馈文本
        """
        unsupported = [d for d in claim_details if not d.get("supported")]
        if not unsupported:
            return ""

        feedback_lines = ["以下声明缺乏文档支持，请在重新生成时避免包含这些内容:"]
        for i, detail in enumerate(unsupported, 1):
            feedback_lines.append(f"{i}. \"{detail['claim']}\" - {detail.get('evidence', '无证据')}")

        return "\n".join(feedback_lines)
