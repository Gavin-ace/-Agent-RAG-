"""
Retriever Agent - 检索专家
负责执行检索策略，优化查询，返回高质量文档
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """检索结果"""
    docs: List[Document] = field(default_factory=list)
    strategy_used: str = ""
    query_used: str = ""
    filters_applied: Dict[str, Any] = field(default_factory=dict)
    relevance_scores: List[float] = field(default_factory=list)


class RetrieverAgent:
    """
    Retriever Agent
    负责执行检索，支持多种检索策略
    """

    def __init__(self, retrieval_module, grader=None):
        """
        Args:
            retrieval_module: RetrievalOptimizationModule 实例
            grader: SelfGrader 实例（可选，用于质量检查）
        """
        self.retrieval_module = retrieval_module
        self.grader = grader

    def search(self, query: str, top_k: int = 3,
               filters: Optional[Dict[str, Any]] = None,
               strategy: str = "auto") -> RetrievalResult:
        """
        执行检索

        Args:
            query: 查询文本
            top_k: 返回数量
            filters: 元数据过滤条件
            strategy: 检索策略 ("auto", "hybrid", "metadata_filtered", "vector_only")

        Returns:
            RetrievalResult
        """
        actual_strategy = strategy
        docs = []

        if filters:
            actual_strategy = "metadata_filtered"
            docs = self.retrieval_module.metadata_filtered_search(query, filters, top_k=top_k)
        elif strategy == "vector_only":
            docs = self.retrieval_module.vectorstore.similarity_search(query, k=top_k)
        elif strategy == "hybrid" or strategy == "auto":
            actual_strategy = "hybrid"
            docs = self.retrieval_module.hybrid_search(query, top_k=top_k)

        # 如果有 grader，检查质量
        relevance_scores = []
        if self.grader and docs:
            grading_result = self.grader.evaluate_and_decide(query, docs)
            relevance_scores = [1.0 if r.score == "relevant" else 0.5 if r.score == "ambiguous" else 0.0
                               for r in grading_result.results]

            # 如果质量太低，尝试扩大检索
            if grading_result.needs_retrieval and top_k < 10:
                logger.info(f"检索质量低(score={grading_result.overall_score:.2f})，扩大检索范围")
                expanded_docs = self.retrieval_module.hybrid_search(query, top_k=top_k * 2)
                if expanded_docs:
                    docs = expanded_docs
                    actual_strategy = "hybrid_expanded"

        logger.info(f"Retriever: strategy={actual_strategy}, docs={len(docs)}")
        return RetrievalResult(
            docs=docs,
            strategy_used=actual_strategy,
            query_used=query,
            filters_applied=filters or {},
            relevance_scores=relevance_scores
        )

    def search_with_rewrite(self, original_query: str, rewritten_query: str,
                             top_k: int = 3, filters: Optional[Dict[str, Any]] = None) -> RetrievalResult:
        """
        使用重写后的查询检索，同时保留原始查询作为备选

        Args:
            original_query: 原始查询
            rewritten_query: 重写后的查询
            top_k: 返回数量
            filters: 过滤条件

        Returns:
            RetrievalResult
        """
        # 先用重写查询检索
        result = self.search(rewritten_query, top_k, filters)

        # 如果结果不够，用原始查询补充
        if len(result.docs) < top_k:
            remaining = top_k - len(result.docs)
            original_result = self.search(original_query, remaining, filters)
            # 去重合并
            existing_contents = {d.page_content for d in result.docs}
            for doc in original_result.docs:
                if doc.page_content not in existing_contents:
                    result.docs.append(doc)
                    existing_contents.add(doc.page_content)

        result.query_used = rewritten_query
        return result

    def multi_query_search(self, queries: List[str], top_k: int = 3) -> RetrievalResult:
        """
        多查询检索：对多个子查询分别检索，合并去重

        Args:
            queries: 子查询列表
            top_k: 每个查询的返回数量

        Returns:
            合并后的 RetrievalResult
        """
        all_docs = []
        seen_contents = set()

        for query in queries:
            result = self.search(query, top_k)
            for doc in result.docs:
                if doc.page_content not in seen_contents:
                    all_docs.append(doc)
                    seen_contents.add(doc.page_content)

        logger.info(f"多查询检索: {len(queries)} 个查询, 合并后 {len(all_docs)} 个文档")
        return RetrievalResult(
            docs=all_docs[:top_k * 2],  # 最多返回 2 倍
            strategy_used="multi_query",
            query_used=" | ".join(queries)
        )
