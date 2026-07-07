"""
LangSmith Agent 评估脚本
集成 LangSmith 追踪、数据集管理和自动化评估

Usage:
    python langsmith_eval.py --action upload              # 上传测试集
    python langsmith_eval.py --action evaluate             # 运行评估
    python langsmith_eval.py --action all                  # 上传 + 评估
    python langsmith_eval.py --action evaluate --experiment "v2-fix" --limit 5
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

sys.path.append(str(Path(__file__).parent))

from dotenv import load_dotenv
from langsmith import Client
from langsmith.evaluation import evaluate
from langsmith import traceable

from config import DEFAULT_CONFIG, RAGConfig
from main import RecipeRAGSystem
from eval_metrics import (
    hit_rate_at_k, mrr, ndcg_at_k, precision_at_k, recall_at_k,
    dish_name_accuracy, component_coverage,
    parse_answer_relevance_response, ANSWER_RELEVANCE_PROMPT,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ============================================================================
# 全局系统实例（评估器共享）
# ============================================================================
_system: Optional[RecipeRAGSystem] = None


def get_system(config: RAGConfig = None) -> RecipeRAGSystem:
    global _system
    if _system is None:
        cfg = config or DEFAULT_CONFIG
        _system = RecipeRAGSystem(config=cfg, enable_agents=True)
        _system.initialize_system()
        _system.build_knowledge_base()
    return _system


# ============================================================================
# Dataset 管理
# ============================================================================

def upload_dataset(client: Client, dataset_name: str, testset_path: str):
    """将 eval_testset.json 上传为 LangSmith Dataset"""
    with open(testset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    test_cases = data.get("queries", [])

    # 删除旧 dataset（如存在）
    try:
        existing = client.read_dataset(dataset_name=dataset_name)
        client.delete_dataset(dataset_id=existing.id)
        logger.info(f"Deleted existing dataset: {dataset_name}")
    except Exception:
        pass

    # 创建新 dataset
    dataset = client.create_dataset(
        dataset_name=dataset_name,
        description="尝尝咸淡 RAG 系统评估测试集",
    )
    logger.info(f"Created dataset: {dataset_name} (id={dataset.id})")

    # 批量添加 examples
    examples = []
    for tc in test_cases:
        examples.append({
            "inputs": {
                "query": tc["query"],
                "category": tc["category"],
            },
            "outputs": {
                "expected_dish_names": tc.get("expected_dish_names", []),
                "expected_docs": tc.get("expected_docs", []),
                "expected_answer_components": tc.get("expected_answer_components", {}),
            },
            "metadata": {
                "id": tc["id"],
                "category": tc["category"],
            },
        })

    client.create_examples(
        dataset_id=dataset.id,
        inputs=[e["inputs"] for e in examples],
        outputs=[e["outputs"] for e in examples],
        metadata=[e["metadata"] for e in examples],
    )
    logger.info(f"Uploaded {len(examples)} examples to dataset")
    print(f"Dataset '{dataset_name}' created with {len(examples)} examples.")
    print(f"View at: https://smith.langchain.com/datasets/{dataset.id}")
    return dataset


# ============================================================================
# Target Function（被 LangSmith evaluate 调用）
# ============================================================================

@traceable(name="recipe_rag_agent")
def target_fn(inputs: dict) -> dict:
    """LangSmith evaluate 调用的 target 函数"""
    query = inputs["query"]
    system = get_system()

    result = {
        "answer": "",
        "retrieved_doc_names": [],
        "context_docs_summary": [],
    }

    try:
        # 清空对话上下文，保证每条用例独立
        system.conversation_manager.clear()

        # 1. 检索（隔离，用于检索指标）
        chunks = system.retrieval_module.hybrid_search(
            query, top_k=system.config.top_k
        )
        retrieved_names = []
        seen = set()
        parent_docs = system.data_module.get_parent_documents(chunks)
        for doc in parent_docs:
            name = doc.metadata.get("dish_name", "")
            if name and name not in seen:
                retrieved_names.append(name)
                seen.add(name)

        result["retrieved_doc_names"] = retrieved_names

        # 2. 构建上下文摘要（先于生成，保证评估器有数据）
        result["context_docs_summary"] = [
            {
                "dish_name": d.metadata.get("dish_name", ""),
                "category": d.metadata.get("category", ""),
                "content": d.page_content[:1000],
            }
            for d in parent_docs[:5]
        ]

        # 3. 完整 pipeline 生成答案
        system.conversation_manager.clear()
        answer = system.ask_question(query, stream=False, use_agent=False)
        result["answer"] = answer

    except Exception as e:
        logger.error(f"[target_fn] query='{query[:30]}' failed: {e}", exc_info=True)
        # result 中已有默认空值，保证评估器能正常运行

    return result


# ============================================================================
# Evaluators（LangSmith 评估器）
# ============================================================================

def eval_hit_rate(run, example) -> dict:
    """检索命中率"""
    retrieved = run.outputs.get("retrieved_doc_names", [])
    expected = example.outputs.get("expected_docs", [])
    score = hit_rate_at_k(retrieved, expected, k=5)
    return {"key": "hit_rate", "score": score}


def eval_mrr(run, example) -> dict:
    """平均倒数排名"""
    retrieved = run.outputs.get("retrieved_doc_names", [])
    expected = example.outputs.get("expected_docs", [])
    score = mrr(retrieved, expected)
    return {"key": "mrr", "score": score}


def eval_ndcg(run, example) -> dict:
    """NDCG@K"""
    retrieved = run.outputs.get("retrieved_doc_names", [])
    expected = example.outputs.get("expected_docs", [])
    score = ndcg_at_k(retrieved, expected, k=5)
    return {"key": "ndcg", "score": score}


def eval_recall(run, example) -> dict:
    """召回率"""
    retrieved = run.outputs.get("retrieved_doc_names", [])
    expected = example.outputs.get("expected_docs", [])
    score = recall_at_k(retrieved, expected, k=5)
    return {"key": "recall", "score": score}


def eval_dish_accuracy(run, example) -> dict:
    """菜品名准确率"""
    answer = run.outputs.get("answer", "")
    expected = example.outputs.get("expected_dish_names", [])
    score = dish_name_accuracy(answer, expected)
    return {"key": "dish_accuracy", "score": score}


def eval_faithfulness(run, example) -> dict:
    """答案忠实度（LLM-as-judge）"""
    from langchain_core.documents import Document

    answer = run.outputs.get("answer", "")
    context_summaries = run.outputs.get("context_docs_summary", [])

    if not answer or not context_summaries:
        logger.warning(f"[faithfulness] skipped: answer={bool(answer)}, context={bool(context_summaries)}")
        return {"key": "faithfulness", "score": 0.0}

    # 重建 Document 对象
    docs = [
        Document(
            page_content=s["content"],
            metadata={"dish_name": s["dish_name"], "category": s["category"]},
        )
        for s in context_summaries
    ]

    system = get_system()
    for attempt in range(3):
        try:
            score, _ = system.crag_grader.check_faithfulness(answer, docs)
            return {"key": "faithfulness", "score": round(score, 4)}
        except Exception as e:
            logger.warning(f"Faithfulness eval attempt {attempt+1}/3 failed: {e}")
            if attempt < 2:
                import time; time.sleep(2)
    return {"key": "faithfulness", "score": 0.0}


def eval_answer_relevance(run, example) -> dict:
    """答案相关性（LLM-as-judge）"""
    query = run.inputs.get("query", "")
    answer = run.outputs.get("answer", "")

    if not answer:
        logger.warning(f"[answer_relevance] skipped: no answer")
        return {"key": "answer_relevance", "score": 0.0}

    system = get_system()
    for attempt in range(3):
        try:
            prompt = ANSWER_RELEVANCE_PROMPT.format(question=query, answer=answer)
            llm_response = system.generation_module.llm.invoke(prompt)
            response_text = (
                llm_response.content
                if hasattr(llm_response, "content")
                else str(llm_response)
            )
            score = parse_answer_relevance_response(response_text)
            return {"key": "answer_relevance", "score": round(score, 4)}
        except Exception as e:
            logger.warning(f"Answer relevance eval attempt {attempt+1}/3 failed: {e}")
            if attempt < 2:
                import time; time.sleep(2)
    return {"key": "answer_relevance", "score": 0.0}


def eval_completeness(run, example) -> dict:
    """完整性 / 准确性 / 实用性（LLM-as-judge）"""
    from langchain_core.documents import Document

    query = run.inputs.get("query", "")
    answer = run.outputs.get("answer", "")
    context_summaries = run.outputs.get("context_docs_summary", [])

    if not answer or not context_summaries:
        logger.warning(f"[completeness] skipped: answer={bool(answer)}, context={bool(context_summaries)}")
        return {"key": "completeness", "score": 0.0}

    docs = [
        Document(
            page_content=s["content"],
            metadata={"dish_name": s["dish_name"], "category": s["category"]},
        )
        for s in context_summaries
    ]

    system = get_system()
    for attempt in range(3):
        try:
            quality = system.quality_checker.check_quality(query, answer, docs)
            completeness = quality.get("completeness", 0) / 10
            return {"key": "completeness", "score": round(completeness, 4)}
        except Exception as e:
            logger.warning(f"Completeness eval attempt {attempt+1}/3 failed: {e}")
            if attempt < 2:
                import time; time.sleep(2)
    return {"key": "completeness", "score": 0.0}


def eval_component_coverage(run, example) -> dict:
    """端到端组件覆盖率"""
    answer = run.outputs.get("answer", "")
    expected_components = example.outputs.get("expected_answer_components", {})

    if not answer:
        return {"key": "component_coverage", "score": 0.0}

    coverage = component_coverage(answer, expected_components)
    if not coverage:
        return {"key": "component_coverage", "score": 1.0}

    hit = sum(1 for v in coverage.values() if v)
    score = hit / len(coverage)
    return {"key": "component_coverage", "score": round(score, 4)}


# 全部评估器列表
ALL_EVALUATORS = [
    eval_hit_rate,
    eval_mrr,
    eval_ndcg,
    eval_recall,
    eval_dish_accuracy,
    eval_faithfulness,
    eval_answer_relevance,
    eval_completeness,
    eval_component_coverage,
]

# 按类别分组
EVALUATOR_GROUPS = {
    "retrieval": [eval_hit_rate, eval_mrr, eval_ndcg, eval_recall],
    "generation": [eval_faithfulness, eval_answer_relevance, eval_completeness],
    "e2e": [eval_dish_accuracy, eval_component_coverage],
}


# ============================================================================
# 运行评估
# ============================================================================

def run_evaluation(
    client: Client,
    dataset_name: str,
    experiment_name: str,
    evaluator_names: List[str] = None,
    limit: int = None,
):
    """运行 LangSmith 评估"""

    # 选择评估器
    if evaluator_names:
        evaluators = []
        name_map = {e.__name__: e for e in ALL_EVALUATORS}
        for name in evaluator_names:
            if name in name_map:
                evaluators.append(name_map[name])
            elif name in EVALUATOR_GROUPS:
                evaluators.extend(EVALUATOR_GROUPS[name])
            else:
                logger.warning(f"Unknown evaluator: {name}")
    else:
        evaluators = ALL_EVALUATORS

    print(f"Running evaluation on dataset: {dataset_name}")
    print(f"Experiment: {experiment_name}")
    print(f"Evaluators: {[e.__name__ for e in evaluators]}")
    if limit:
        print(f"Limit: {limit} examples")
    print()

    # 初始化系统
    get_system()

    # 运行评估
    results = evaluate(
        target_fn,
        data=dataset_name,
        evaluators=evaluators,
        experiment_prefix=experiment_name,
        max_concurrency=1,
    )

    # 打印结果摘要
    print("\n" + "=" * 60)
    print("  Evaluation Results Summary")
    print("=" * 60)

    if hasattr(results, "to_pandas"):
        try:
            df = results.to_pandas()
            print(f"\n  Total examples: {len(df)}")
            for col in df.columns:
                if col.startswith("feedback.") or col.startswith("score."):
                    scores = df[col].dropna()
                    if len(scores) > 0:
                        print(f"  {col}: mean={scores.mean():.3f}, median={scores.median():.3f}")
        except Exception:
            pass

    print("\n" + "=" * 60)
    print(f"View results at: https://smith.langchain.com")
    print(f"Experiment: {experiment_name}")

    return results


# ============================================================================
# 诊断工具
# ============================================================================

def diagnose_single(query: str = "宫保鸡丁怎么做"):
    """
    诊断单条用例，逐步检测 target_fn 和每个评估器是否正常。
    用法: python langsmith_eval.py --action diagnose
    """
    print("=" * 60)
    print(f"  诊断查询: {query}")
    print("=" * 60)

    # Step 1: target_fn
    print("\n[1/4] 运行 target_fn ...")
    try:
        output = target_fn({"query": query, "category": "simple_lookup"})
        answer = output.get("answer", "")
        retrieved = output.get("retrieved_doc_names", [])
        context = output.get("context_docs_summary", [])
        print(f"  ✅ answer 长度: {len(answer)}")
        print(f"  ✅ retrieved_doc_names: {retrieved[:5]}")
        print(f"  ✅ context_docs_summary: {len(context)} 条")
    except Exception as e:
        print(f"  ❌ target_fn 异常: {e}")
        return

    # Step 2: 构造 mock run/example
    class MockRun:
        def __init__(self, outputs, inputs):
            self.outputs = outputs
            self.inputs = inputs

    class MockExample:
        def __init__(self, outputs):
            self.outputs = outputs

    mock_run = MockRun(output, {"query": query})
    mock_example = MockExample({
        "expected_docs": ["宫保鸡丁"],
        "expected_dish_names": ["宫保鸡丁"],
        "expected_answer_components": {"ingredients": ["鸡肉", "花生"], "has_steps": True},
    })

    # Step 3: 逐个测试评估器
    print("\n[2/4] 测试规则评估器 ...")
    for evaluator in [eval_hit_rate, eval_mrr, eval_ndcg, eval_recall, eval_dish_accuracy, eval_component_coverage]:
        try:
            result = evaluator(mock_run, mock_example)
            print(f"  ✅ {evaluator.__name__}: {result}")
        except Exception as e:
            print(f"  ❌ {evaluator.__name__}: {e}")

    # Step 4: 逐个测试 LLM 评估器
    print("\n[3/4] 测试 LLM 评估器（可能较慢）...")
    for evaluator in [eval_faithfulness, eval_answer_relevance, eval_completeness]:
        try:
            result = evaluator(mock_run, mock_example)
            print(f"  ✅ {evaluator.__name__}: {result}")
        except Exception as e:
            print(f"  ❌ {evaluator.__name__}: {e}")

    print("\n[4/4] 诊断完成")
    print("=" * 60)


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="LangSmith RAG Evaluation")
    parser.add_argument(
        "--action",
        choices=["upload", "evaluate", "all", "diagnose"],
        default="all",
        help="Action to perform",
    )
    parser.add_argument(
        "--dataset",
        default="recipe-rag-testset",
        help="LangSmith dataset name",
    )
    parser.add_argument(
        "--testset",
        default="eval_testset.json",
        help="Local test set JSON path",
    )
    parser.add_argument(
        "--experiment",
        default="recipe-rag-eval",
        help="Experiment name prefix",
    )
    parser.add_argument(
        "--evaluators",
        nargs="+",
        default=None,
        help="Evaluator names or groups (retrieval/generation/e2e)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of examples to evaluate",
    )
    parser.add_argument(
        "--project",
        default=None,
        help="LangSmith project name (overrides LANGCHAIN_PROJECT env)",
    )
    args = parser.parse_args()

    # 设置 project
    if args.project:
        os.environ["LANGCHAIN_PROJECT"] = args.project

    # 检查 API key
    if not os.environ.get("LANGCHAIN_API_KEY"):
        print("Error: LANGCHAIN_API_KEY not set.")
        print("Get your key at: https://smith.langchain.com/settings")
        print("Then set: export LANGCHAIN_API_KEY=lsm-xxxxx")
        sys.exit(1)

    client = Client()

    if args.action == "diagnose":
        diagnose_single()
        return

    if args.action in ("upload", "all"):
        print("Uploading dataset to LangSmith...")
        upload_dataset(client, args.dataset, args.testset)
        print()

    if args.action in ("evaluate", "all"):
        run_evaluation(
            client=client,
            dataset_name=args.dataset,
            experiment_name=args.experiment,
            evaluator_names=args.evaluators,
            limit=args.limit,
        )


if __name__ == "__main__":
    main()
