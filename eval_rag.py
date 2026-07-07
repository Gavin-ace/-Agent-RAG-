"""
RAG 评估脚本
量化评估检索质量、生成质量和端到端效果

Usage:
    python eval_rag.py                           # 运行全部评估
    python eval_rag.py --metrics retrieval       # 只跑检索指标
    python eval_rag.py --category simple_lookup  # 只跑某类查询
    python eval_rag.py --compare base.json curr.json  # 对比两次结果
"""

import os
import sys
import json
import time
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

sys.path.append(str(Path(__file__).parent))

from dotenv import load_dotenv
from config import DEFAULT_CONFIG, RAGConfig
from main import RecipeRAGSystem
from eval_metrics import (
    hit_rate_at_k, mrr, ndcg_at_k, precision_at_k, recall_at_k,
    dish_name_accuracy, component_coverage,
    compute_aggregates, compute_category_breakdown,
    parse_answer_relevance_response,
    format_report_console, format_comparison_console, compare_reports,
    ANSWER_RELEVANCE_PROMPT,
)

load_dotenv()

logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RAGEvaluator:
    """RAG 系统评估器"""

    def __init__(self, testset_path: str, config: RAGConfig = None,
                 metrics: List[str] = None, category_filter: str = None,
                 verbose: bool = False):
        self.testset_path = testset_path
        self.config = config or DEFAULT_CONFIG
        self.metrics = metrics or ["retrieval", "generation", "e2e", "latency"]
        self.category_filter = category_filter
        self.verbose = verbose
        self.system: Optional[RecipeRAGSystem] = None
        self.test_cases: List[Dict] = []

    def load_testset(self):
        with open(self.testset_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.test_cases = data.get("queries", [])
        if self.category_filter:
            self.test_cases = [q for q in self.test_cases if q["category"] == self.category_filter]
        print(f"Loaded {len(self.test_cases)} test cases from {self.testset_path}")

    def init_system(self):
        print("Initializing RAG system...")
        self.system = RecipeRAGSystem(config=self.config, enable_agents=True)
        self.system.initialize_system()
        self.system.build_knowledge_base()
        print("System ready.\n")

    def _extract_retrieved_doc_names(self, chunks) -> List[str]:
        """从检索结果中提取去重的菜品名列表"""
        parent_docs = self.system.data_module.get_parent_documents(chunks)
        names = []
        seen = set()
        for doc in parent_docs:
            name = doc.metadata.get("dish_name", "")
            if name and name not in seen:
                names.append(name)
                seen.add(name)
        return names

    def _get_context_docs(self, chunks):
        """获取用于生成质量检查的上下文文档"""
        return self.system.data_module.get_parent_documents(chunks)

    def evaluate_single(self, test_case: Dict) -> Dict:
        """评估单条测试用例"""
        query_id = test_case["id"]
        query = test_case["query"]
        category = test_case["category"]

        result = {
            "id": query_id,
            "query": query,
            "category": category,
            "error": None,
        }

        try:
            # Clear conversation state
            self.system.conversation_manager.clear()

            # ---- Retrieval metrics ----
            if "retrieval" in self.metrics:
                t0 = time.perf_counter()
                chunks = self.system.retrieval_module.hybrid_search(
                    query, top_k=self.system.config.top_k
                )
                retrieval_latency = (time.perf_counter() - t0) * 1000

                retrieved_names = self._extract_retrieved_doc_names(chunks)
                expected_docs = test_case.get("expected_docs", [])
                k = self.system.config.top_k

                result["retrieved_doc_names"] = retrieved_names
                result["retrieval"] = {
                    "hit_rate": hit_rate_at_k(retrieved_names, expected_docs, k),
                    "mrr": mrr(retrieved_names, expected_docs),
                    "ndcg": ndcg_at_k(retrieved_names, expected_docs, k),
                    "precision": precision_at_k(retrieved_names, expected_docs, k),
                    "recall": recall_at_k(retrieved_names, expected_docs, k),
                    "latency_ms": round(retrieval_latency, 1),
                }

            # ---- Full pipeline (for generation + e2e + latency) ----
            needs_full = any(m in self.metrics for m in ["generation", "e2e", "latency"])
            answer = None
            context_docs = None

            if needs_full:
                # Also run retrieval for context docs if not already done
                if "retrieval" not in self.metrics:
                    chunks = self.system.retrieval_module.hybrid_search(
                        query, top_k=self.system.config.top_k
                    )
                context_docs = self._get_context_docs(chunks)

                self.system.conversation_manager.clear()
                t0 = time.perf_counter()
                answer = self.system.ask_question(query, stream=False, use_agent=False)
                e2e_latency = (time.perf_counter() - t0) * 1000

                result["answer"] = answer
                result["latency_ms"] = round(e2e_latency, 1)

            # ---- Generation quality ----
            if "generation" in self.metrics and answer and context_docs:
                gen_metrics = {}

                # Faithfulness via CRAGGrader
                try:
                    faith_score, claim_details = self.system.crag_grader.check_faithfulness(
                        answer, context_docs
                    )
                    gen_metrics["faithfulness"] = round(faith_score, 4)
                except Exception as e:
                    logger.warning(f"[{query_id}] Faithfulness check failed: {e}")
                    gen_metrics["faithfulness"] = None

                # Answer relevance via LLM
                try:
                    prompt = ANSWER_RELEVANCE_PROMPT.format(question=query, answer=answer)
                    llm_response = self.system.generation_module.llm.invoke(prompt)
                    response_text = llm_response.content if hasattr(llm_response, 'content') else str(llm_response)
                    gen_metrics["answer_relevance"] = round(
                        parse_answer_relevance_response(response_text), 4
                    )
                except Exception as e:
                    logger.warning(f"[{query_id}] Answer relevance check failed: {e}")
                    gen_metrics["answer_relevance"] = None

                # Completeness / Accuracy / Usefulness via AnswerQualityChecker
                try:
                    quality = self.system.quality_checker.check_quality(
                        query, answer, context_docs
                    )
                    gen_metrics["completeness"] = round(quality.get("completeness", 0) / 10, 4)
                    gen_metrics["accuracy"] = round(quality.get("accuracy", 0) / 10, 4)
                    gen_metrics["usefulness"] = round(quality.get("usefulness", 0) / 10, 4)
                    gen_metrics["overall"] = round(quality.get("overall", 0) / 10, 4)
                except Exception as e:
                    logger.warning(f"[{query_id}] Quality check failed: {e}")
                    gen_metrics["completeness"] = None
                    gen_metrics["accuracy"] = None
                    gen_metrics["usefulness"] = None

                result["generation"] = gen_metrics

            # ---- End-to-end metrics ----
            if "e2e" in self.metrics and answer:
                expected_dish_names = test_case.get("expected_dish_names", [])
                expected_components = test_case.get("expected_answer_components", {})

                result["e2e"] = {
                    "dish_accuracy": round(
                        dish_name_accuracy(answer, expected_dish_names), 4
                    ),
                    "component_coverage": component_coverage(answer, expected_components),
                }

        except Exception as e:
            result["error"] = str(e)
            logger.error(f"[{query_id}] Evaluation failed: {e}", exc_info=True)

        return result

    def evaluate_all(self) -> Dict:
        """运行全部评估"""
        self.load_testset()
        self.init_system()

        print(f"Running evaluation on {len(self.test_cases)} test cases...")
        print(f"Metrics: {', '.join(self.metrics)}\n")

        per_query_results = []
        for i, tc in enumerate(self.test_cases, 1):
            print(f"  [{i}/{len(self.test_cases)}] {tc['id']}: {tc['query'][:40]}...", end=" ")
            result = self.evaluate_single(tc)
            per_query_results.append(result)

            if result.get("error"):
                print(f"ERROR: {result['error'][:60]}")
            else:
                parts = []
                if "retrieval" in result:
                    parts.append(f"HR={result['retrieval']['hit_rate']:.1f}")
                if "generation" in result and result["generation"].get("faithfulness") is not None:
                    parts.append(f"Faith={result['generation']['faithfulness']:.2f}")
                if "e2e" in result:
                    parts.append(f"DA={result['e2e']['dish_accuracy']:.2f}")
                if "latency_ms" in result:
                    parts.append(f"{result['latency_ms']:.0f}ms")
                print(" | ".join(parts) if parts else "OK")

        # Compute aggregates
        aggregates = self._compute_aggregates(per_query_results)

        report = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "config": {
                    "top_k": self.config.top_k,
                    "embedding_model": self.config.embedding_model,
                    "llm_model": self.config.llm_model,
                },
                "testset_size": len(self.test_cases),
                "metrics_run": self.metrics,
            },
            "per_query_results": per_query_results,
            "aggregates": aggregates,
        }

        return report

    def _compute_aggregates(self, results: List[Dict]) -> Dict:
        """计算聚合统计"""
        agg = {}

        # Filter out errors
        valid = [r for r in results if not r.get("error")]
        if not valid:
            return agg

        # Overall aggregates for each metric
        metric_paths = [
            "retrieval.hit_rate", "retrieval.mrr", "retrieval.ndcg",
            "retrieval.precision", "retrieval.recall",
            "generation.faithfulness", "generation.answer_relevance",
            "generation.completeness", "generation.accuracy", "generation.usefulness",
            "e2e.dish_accuracy",
            "latency_ms",
        ]

        overall = {}
        for path in metric_paths:
            values = []
            for r in valid:
                val = _nested_get(r, path)
                if val is not None:
                    values.append(val)
            if values:
                overall[path] = compute_aggregates(values)

        agg["overall"] = overall

        # By category
        agg["by_category"] = compute_category_breakdown(valid)

        # Self-RAG effectiveness (if retrieval data available)
        retry_results = [r for r in valid if "retrieval" in r]
        if retry_results:
            # This is a simplified version - in full pipeline mode,
            # Self-RAG retry info would need to be captured from the system
            agg["self_rag_effectiveness"] = {
                "note": "Self-RAG effectiveness requires pipeline instrumentation",
                "total_queries": len(retry_results),
            }

        return agg


def _nested_get(d: Dict, key: str) -> Optional[float]:
    """从嵌套字典中获取值"""
    parts = key.split(".")
    cur = d
    for p in parts:
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            return None
    if isinstance(cur, (int, float)):
        return float(cur)
    return None


def main():
    parser = argparse.ArgumentParser(description="RAG Evaluation Script")
    parser.add_argument("--testset", default="eval_testset.json",
                        help="Path to test set JSON file")
    parser.add_argument("--metrics", nargs="+", default=None,
                        choices=["retrieval", "generation", "e2e", "latency"],
                        help="Metric groups to run")
    parser.add_argument("--output", default="eval_report.json",
                        help="Output report path")
    parser.add_argument("--compare", nargs=2, metavar=("BASELINE", "CURRENT"),
                        help="Compare two report files")
    parser.add_argument("--category", default=None,
                        help="Run only queries of this category")
    parser.add_argument("--verbose", action="store_true",
                        help="Verbose output")
    args = parser.parse_args()

    # Comparison mode
    if args.compare:
        with open(args.compare[0], "r", encoding="utf-8") as f:
            baseline = json.load(f)
        with open(args.compare[1], "r", encoding="utf-8") as f:
            current = json.load(f)
        comparison = compare_reports(baseline, current)
        print(format_comparison_console(comparison))

        comparison_path = args.output.replace(".json", "_comparison.json")
        with open(comparison_path, "w", encoding="utf-8") as f:
            json.dump(comparison, f, ensure_ascii=False, indent=2)
        print(f"\nComparison saved to {comparison_path}")
        return

    # Evaluation mode
    evaluator = RAGEvaluator(
        testset_path=args.testset,
        metrics=args.metrics,
        category_filter=args.category,
        verbose=args.verbose,
    )

    report = evaluator.evaluate_all()

    # Save report
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nReport saved to {args.output}")

    # Print console summary
    print("\n" + format_report_console(report))


if __name__ == "__main__":
    main()
