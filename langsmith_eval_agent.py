"""
LangSmith Agent 性能评估脚本
专门评测 Multi-Agent / ReAct Agent 模式的效果

Usage:
    python langsmith_eval_agent.py                           # 评测全部(标准+Agent)
    python langsmith_eval_agent.py --mode agent              # 只评测 Agent 模式
    python langsmith_eval_agent.py --mode standard           # 只评测标准流程
    python langsmith_eval_agent.py --mode compare            # 对比标准 vs Agent
    python langsmith_eval_agent.py --limit 10                # 只跑前10条
    python langsmith_eval_agent.py --evaluators retrieval    # 只跑检索指标
"""

import os
import sys
import json
import time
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
    level=logging.WARNING,  # 减少日志干扰
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ============================================================================
# 全局系统实例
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
    """上传测试集到 LangSmith"""
    with open(testset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    test_cases = data.get("queries", [])

    try:
        existing = client.read_dataset(dataset_name=dataset_name)
        client.delete_dataset(dataset_id=existing.id)
    except Exception:
        pass

    dataset = client.create_dataset(
        dataset_name=dataset_name,
        description="RAG Agent 评估测试集 (100 cases, 8 categories)",
    )

    examples = []
    for tc in test_cases:
        examples.append({
            "inputs": {"query": tc["query"], "category": tc["category"]},
            "outputs": {
                "expected_dish_names": tc.get("expected_dish_names", []),
                "expected_docs": tc.get("expected_docs", []),
                "expected_answer_components": tc.get("expected_answer_components", {}),
            },
            "metadata": {"id": tc["id"], "category": tc["category"]},
        })

    client.create_examples(
        dataset_id=dataset.id,
        inputs=[e["inputs"] for e in examples],
        outputs=[e["outputs"] for e in examples],
        metadata=[e["metadata"] for e in examples],
    )
    print(f"Uploaded {len(examples)} examples to '{dataset_name}'")
    return dataset


# ============================================================================
# Target Functions
# ============================================================================

@traceable(name="rag_standard")
def target_standard(inputs: dict) -> dict:
    """标准流程 target (use_agent=False)"""
    return _run_target(inputs, use_agent=False)


@traceable(name="rag_agent")
def target_agent(inputs: dict) -> dict:
    """Agent 模式 target (use_agent=True)"""
    return _run_target(inputs, use_agent=True)


def _run_target(inputs: dict, use_agent: bool) -> dict:
    """通用 target 函数"""
    query = inputs["query"]
    system = get_system()
    system.conversation_manager.clear()

    # 1. 检索
    t0 = time.time()
    chunks = system.retrieval_module.hybrid_search(query, top_k=system.config.top_k)
    retrieval_latency = (time.time() - t0) * 1000

    retrieved_names = []
    seen = set()
    parent_docs = system.data_module.get_parent_documents(chunks)
    for doc in parent_docs:
        name = doc.metadata.get("dish_name", "")
        if name and name not in seen:
            retrieved_names.append(name)
            seen.add(name)

    # 2. 生成答案
    system.conversation_manager.clear()
    t0 = time.time()
    answer = system.ask_question(query, stream=False, use_agent=use_agent)
    e2e_latency = (time.time() - t0) * 1000

    # 3. 上下文摘要
    context_docs_summary = [
        {
            "dish_name": d.metadata.get("dish_name", ""),
            "category": d.metadata.get("category", ""),
            "content": d.page_content[:1500],
        }
        for d in parent_docs[:5]
    ]

    return {
        "answer": answer,
        "retrieved_doc_names": retrieved_names,
        "context_docs_summary": context_docs_summary,
        "retrieval_latency_ms": round(retrieval_latency, 1),
        "e2e_latency_ms": round(e2e_latency, 1),
        "mode": "agent" if use_agent else "standard",
    }


# ============================================================================
# Evaluators
# ============================================================================

def eval_hit_rate(run, example) -> dict:
    retrieved = run.outputs.get("retrieved_doc_names", [])
    expected = example.outputs.get("expected_docs", [])
    return {"key": "hit_rate", "score": hit_rate_at_k(retrieved, expected, k=5)}


def eval_mrr(run, example) -> dict:
    retrieved = run.outputs.get("retrieved_doc_names", [])
    expected = example.outputs.get("expected_docs", [])
    return {"key": "mrr", "score": mrr(retrieved, expected)}


def eval_ndcg(run, example) -> dict:
    retrieved = run.outputs.get("retrieved_doc_names", [])
    expected = example.outputs.get("expected_docs", [])
    return {"key": "ndcg", "score": ndcg_at_k(retrieved, expected, k=5)}


def eval_recall(run, example) -> dict:
    retrieved = run.outputs.get("retrieved_doc_names", [])
    expected = example.outputs.get("expected_docs", [])
    return {"key": "recall", "score": recall_at_k(retrieved, expected, k=5)}


def eval_dish_accuracy(run, example) -> dict:
    answer = run.outputs.get("answer", "")
    expected = example.outputs.get("expected_dish_names", [])
    return {"key": "dish_accuracy", "score": dish_name_accuracy(answer, expected)}


def eval_faithfulness(run, example) -> dict:
    """忠实度 (LLM-as-judge)"""
    from langchain_core.documents import Document

    answer = run.outputs.get("answer", "")
    context_summaries = run.outputs.get("context_docs_summary", [])

    if not answer or not context_summaries:
        return {"key": "faithfulness", "score": 0.0}

    docs = [
        Document(page_content=s["content"],
                 metadata={"dish_name": s["dish_name"], "category": s["category"]})
        for s in context_summaries
    ]

    system = get_system()
    try:
        score, _ = system.crag_grader.check_faithfulness(answer, docs)
        return {"key": "faithfulness", "score": round(score, 4)}
    except Exception as e:
        logger.warning(f"Faithfulness eval failed: {e}")
        return {"key": "faithfulness", "score": 0.0}


def eval_answer_relevance(run, example) -> dict:
    """答案相关性 (LLM-as-judge)"""
    query = run.inputs.get("query", "")
    answer = run.outputs.get("answer", "")

    if not answer:
        return {"key": "answer_relevance", "score": 0.0}

    system = get_system()
    try:
        prompt = ANSWER_RELEVANCE_PROMPT.format(question=query, answer=answer)
        llm_response = system.generation_module.llm.invoke(prompt)
        response_text = llm_response.content if hasattr(llm_response, "content") else str(llm_response)
        score = parse_answer_relevance_response(response_text)
        return {"key": "answer_relevance", "score": round(score, 4)}
    except Exception as e:
        logger.warning(f"Answer relevance eval failed: {e}")
        return {"key": "answer_relevance", "score": 0.0}


def eval_completeness(run, example) -> dict:
    """完整性 (LLM-as-judge)"""
    from langchain_core.documents import Document

    query = run.inputs.get("query", "")
    answer = run.outputs.get("answer", "")
    context_summaries = run.outputs.get("context_docs_summary", [])

    if not answer or not context_summaries:
        return {"key": "completeness", "score": 0.0}

    docs = [
        Document(page_content=s["content"],
                 metadata={"dish_name": s["dish_name"], "category": s["category"]})
        for s in context_summaries
    ]

    system = get_system()
    try:
        quality = system.quality_checker.check_quality(query, answer, docs)
        return {"key": "completeness", "score": round(quality.get("completeness", 0) / 10, 4)}
    except Exception as e:
        logger.warning(f"Completeness eval failed: {e}")
        return {"key": "completeness", "score": 0.0}


def eval_component_coverage(run, example) -> dict:
    """组件覆盖率"""
    answer = run.outputs.get("answer", "")
    expected_components = example.outputs.get("expected_answer_components", {})

    if not answer:
        return {"key": "component_coverage", "score": 0.0}

    coverage = component_coverage(answer, expected_components)
    if not coverage:
        return {"key": "component_coverage", "score": 1.0}

    hit = sum(1 for v in coverage.values() if v)
    return {"key": "component_coverage", "score": round(hit / len(coverage), 4)}


def eval_e2e_latency(run, example) -> dict:
    """端到端延迟 (ms)"""
    latency = run.outputs.get("e2e_latency_ms", 0)
    return {"key": "e2e_latency_ms", "score": latency}


def eval_retrieval_latency(run, example) -> dict:
    """检索延迟 (ms)"""
    latency = run.outputs.get("retrieval_latency_ms", 0)
    return {"key": "retrieval_latency_ms", "score": latency}


# 全部评估器
ALL_EVALUATORS = [
    eval_hit_rate, eval_mrr, eval_ndcg, eval_recall,
    eval_dish_accuracy, eval_faithfulness, eval_answer_relevance,
    eval_completeness, eval_component_coverage,
    eval_e2e_latency, eval_retrieval_latency,
]

EVALUATOR_GROUPS = {
    "retrieval": [eval_hit_rate, eval_mrr, eval_ndcg, eval_recall],
    "generation": [eval_faithfulness, eval_answer_relevance, eval_completeness],
    "e2e": [eval_dish_accuracy, eval_component_coverage],
    "latency": [eval_e2e_latency, eval_retrieval_latency],
}


# ============================================================================
# 运行评估
# ============================================================================

def run_evaluation(client, dataset_name, experiment_name, target_fn,
                   evaluators=None, limit=None):
    """运行单次评估"""
    if evaluators is None:
        evaluators = ALL_EVALUATORS

    print(f"\n{'='*60}")
    print(f"  Experiment: {experiment_name}")
    print(f"  Dataset: {dataset_name}")
    print(f"  Evaluators: {[e.__name__ for e in evaluators]}")
    if limit:
        print(f"  Limit: {limit}")
    print(f"{'='*60}\n")

    get_system()

    results = evaluate(
        target_fn,
        data=dataset_name,
        evaluators=evaluators,
        experiment_prefix=experiment_name,
        max_concurrency=1,
    )

    # 打印结果摘要
    _print_summary(results, experiment_name)
    return results


def run_comparison(client, dataset_name, evaluators=None, limit=None):
    """对比标准流程 vs Agent 模式"""
    print("\n" + "=" * 60)
    print("  COMPARISON: Standard vs Agent")
    print("=" * 60)

    # 跑标准流程
    print("\n--- Running Standard Pipeline ---")
    std_results = run_evaluation(
        client, dataset_name, "standard",
        target_standard, evaluators, limit
    )

    # 跑 Agent 模式
    print("\n--- Running Agent Pipeline ---")
    agent_results = run_evaluation(
        client, dataset_name, "agent",
        target_agent, evaluators, limit
    )

    # 对比
    _print_comparison(std_results, agent_results)


def _print_summary(results, experiment_name):
    """打印评估结果摘要"""
    print(f"\n{'='*60}")
    print(f"  Results: {experiment_name}")
    print(f"{'='*60}")

    if hasattr(results, "to_pandas"):
        try:
            df = results.to_pandas()
            print(f"  Total examples: {len(df)}")

            # 按 feedback key 提取分数
            scores_by_key = {}
            for col in df.columns:
                if col.startswith("feedback."):
                    key = col.replace("feedback.", "")
                    vals = df[col].dropna()
                    if len(vals) > 0 and vals.dtype in ['float64', 'int64', 'float32']:
                        scores_by_key[key] = vals

            if scores_by_key:
                print(f"\n  {'Metric':<25} {'Mean':>8} {'Median':>8} {'Min':>8} {'Max':>8}")
                print(f"  {'-'*55}")
                for key in sorted(scores_by_key.keys()):
                    vals = scores_by_key[key]
                    if 'latency' in key:
                        print(f"  {key:<25} {vals.mean():>8.1f} {vals.median():>8.1f} {vals.min():>8.1f} {vals.max():>8.1f}")
                    else:
                        print(f"  {key:<25} {vals.mean():>8.3f} {vals.median():>8.3f} {vals.min():>8.3f} {vals.max():>8.3f}")

            # 按 category 分组
            if 'metadata.category' in df.columns:
                print(f"\n  Per-Category Breakdown:")
                print(f"  {'Category':<20} {'HitRate':>8} {'Faith':>8} {'Relvnc':>8} {'Latency':>8}")
                print(f"  {'-'*55}")
                for cat in sorted(df['metadata.category'].unique()):
                    cat_df = df[df['metadata.category'] == cat]
                    hr = cat_df.get('feedback.hit_rate', cat_df.get('feedback.retrieval.hit_rate'))
                    faith = cat_df.get('feedback.faithfulness', cat_df.get('feedback.generation.faithfulness'))
                    rel = cat_df.get('feedback.answer_relevance', cat_df.get('feedback.generation.answer_relevance'))
                    lat = cat_df.get('feedback.e2e_latency_ms', cat_df.get('feedback.latency_ms'))

                    hr_val = hr.dropna().mean() if hr is not None and len(hr.dropna()) > 0 else 0
                    faith_val = faith.dropna().mean() if faith is not None and len(faith.dropna()) > 0 else 0
                    rel_val = rel.dropna().mean() if rel is not None and len(rel.dropna()) > 0 else 0
                    lat_val = lat.dropna().mean() if lat is not None and len(lat.dropna()) > 0 else 0

                    print(f"  {cat:<20} {hr_val:>8.3f} {faith_val:>8.3f} {rel_val:>8.3f} {lat_val:>8.0f}ms")

        except Exception as e:
            print(f"  (Could not parse results: {e})")

    print(f"\n{'='*60}")
    print(f"  View at: https://smith.langchain.com")


def _print_comparison(std_results, agent_results):
    """对比两种模式的结果"""
    print(f"\n{'='*60}")
    print(f"  COMPARISON RESULTS")
    print(f"{'='*60}")

    def extract_scores(results):
        scores = {}
        if hasattr(results, "to_pandas"):
            try:
                df = results.to_pandas()
                for col in df.columns:
                    if col.startswith("feedback."):
                        key = col.replace("feedback.", "")
                        vals = df[col].dropna()
                        if len(vals) > 0 and vals.dtype in ['float64', 'int64', 'float32']:
                            scores[key] = vals.mean()
            except Exception:
                pass
        return scores

    std_scores = extract_scores(std_results)
    agent_scores = extract_scores(agent_results)

    all_keys = sorted(set(list(std_scores.keys()) + list(agent_scores.keys())))

    print(f"\n  {'Metric':<25} {'Standard':>10} {'Agent':>10} {'Delta':>10} {'Winner':>10}")
    print(f"  {'-'*65}")

    for key in all_keys:
        std_val = std_scores.get(key, 0)
        agent_val = agent_scores.get(key, 0)
        delta = agent_val - std_val

        if 'latency' in key:
            winner = "Standard" if std_val < agent_val else "Agent"
            print(f"  {key:<25} {std_val:>10.1f} {agent_val:>10.1f} {delta:>+10.1f} {winner:>10}")
        else:
            winner = "Agent" if agent_val > std_val else "Standard"
            print(f"  {key:<25} {std_val:>10.3f} {agent_val:>10.3f} {delta:>+10.3f} {winner:>10}")

    print(f"\n{'='*60}")


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="LangSmith Agent Evaluation")
    parser.add_argument("--action", choices=["upload", "evaluate", "all"], default="all")
    parser.add_argument("--mode", choices=["standard", "agent", "compare"], default="compare",
                        help="Which pipeline to evaluate")
    parser.add_argument("--dataset", default="recipe-rag-testset-v2")
    parser.add_argument("--testset", default="eval_testset.json")
    parser.add_argument("--experiment", default="rag-eval")
    parser.add_argument("--evaluators", nargs="+", default=None,
                        help="Evaluator names or groups (retrieval/generation/e2e/latency)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--project", default=None)
    args = parser.parse_args()

    if args.project:
        os.environ["LANGCHAIN_PROJECT"] = args.project

    if not os.environ.get("LANGCHAIN_API_KEY"):
        print("Error: LANGCHAIN_API_KEY not set.")
        print("Get your key at: https://smith.langchain.com/settings")
        sys.exit(1)

    client = Client()

    if args.action in ("upload", "all"):
        upload_dataset(client, args.dataset, args.testset)

    if args.action in ("evaluate", "all"):
        # 解析评估器
        evaluators = None
        if args.evaluators:
            evaluators = []
            name_map = {e.__name__: e for e in ALL_EVALUATORS}
            for name in args.evaluators:
                if name in name_map:
                    evaluators.append(name_map[name])
                elif name in EVALUATOR_GROUPS:
                    evaluators.extend(EVALUATOR_GROUPS[name])

        if args.mode == "compare":
            run_comparison(client, args.dataset, evaluators, args.limit)
        elif args.mode == "agent":
            run_evaluation(client, args.dataset, f"{args.experiment}-agent",
                          target_agent, evaluators, args.limit)
        elif args.mode == "standard":
            run_evaluation(client, args.dataset, f"{args.experiment}-standard",
                          target_standard, evaluators, args.limit)


if __name__ == "__main__":
    main()
