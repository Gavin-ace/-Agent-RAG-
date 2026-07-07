"""
RAG 评估指标计算库
纯计算函数，无副作用，无 LLM 调用
"""

import math
import json
import logging
from typing import List, Dict, Any, Optional
from collections import defaultdict

logger = logging.getLogger(__name__)

# Answer relevance LLM prompt
ANSWER_RELEVANCE_PROMPT = """请评估以下回答是否准确回应了用户的问题。

用户问题: {question}
生成的回答: {answer}

评估标准:
- 1.0: 回答完全针对问题，提供了准确、有用的信息
- 0.7-0.9: 回答基本针对问题，但有小的遗漏或不够精确
- 0.4-0.6: 回答部分相关，但没有完全解决问题
- 0.0-0.3: 回答与问题不相关或完全错误

只返回 JSON，不要有其他内容:
{{"score": 0.85, "reason": "简要说明"}}"""


# ============================================================================
# Retrieval Metrics
# ============================================================================

def hit_rate_at_k(retrieved_doc_names: List[str], expected_doc_names: List[str], k: int = 3) -> float:
    if not expected_doc_names:
        return 1.0
    top_k = retrieved_doc_names[:k]
    expected_set = set(expected_doc_names)
    for name in top_k:
        if name in expected_set:
            return 1.0
    return 0.0


def mrr(retrieved_doc_names: List[str], expected_doc_names: List[str]) -> float:
    if not expected_doc_names:
        return 1.0
    expected_set = set(expected_doc_names)
    for i, name in enumerate(retrieved_doc_names):
        if name in expected_set:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved_doc_names: List[str], expected_doc_names: List[str], k: int = 3) -> float:
    if not expected_doc_names:
        return 1.0
    expected_set = set(expected_doc_names)
    top_k = retrieved_doc_names[:k]

    dcg = 0.0
    for i, name in enumerate(top_k):
        rel = 1.0 if name in expected_set else 0.0
        dcg += rel / math.log2(i + 2)

    n_ideal = min(k, len(expected_set))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(n_ideal))

    if idcg == 0:
        return 0.0
    return dcg / idcg


def precision_at_k(retrieved_doc_names: List[str], expected_doc_names: List[str], k: int = 3) -> float:
    if not retrieved_doc_names:
        return 0.0
    expected_set = set(expected_doc_names)
    top_k = retrieved_doc_names[:k]
    hits = sum(1 for name in top_k if name in expected_set)
    return hits / len(top_k) if top_k else 0.0


def recall_at_k(retrieved_doc_names: List[str], expected_doc_names: List[str], k: int = 3) -> float:
    if not expected_doc_names:
        return 1.0
    expected_set = set(expected_doc_names)
    top_k = retrieved_doc_names[:k]
    hits = sum(1 for name in top_k if name in expected_set)
    return hits / len(expected_set)


# ============================================================================
# Generation Metrics (non-LLM, simple checks)
# ============================================================================

def dish_name_accuracy(answer: str, expected_dish_names: List[str]) -> float:
    if not expected_dish_names:
        return 1.0
    hits = sum(1 for name in expected_dish_names if name in answer)
    return hits / len(expected_dish_names)


def component_coverage(answer: str, expected_components: Dict[str, Any]) -> Dict[str, bool]:
    result = {}

    ingredients = expected_components.get("ingredients", [])
    if ingredients:
        result["ingredients"] = any(ing in answer for ing in ingredients)
    else:
        result["ingredients"] = True

    has_steps = expected_components.get("has_steps", False)
    if has_steps:
        step_keywords = ["步骤", "做法", "第", "1.", "2.", "1、", "2、", "首先", "然后", "接着"]
        result["has_steps"] = any(kw in answer for kw in step_keywords)
    else:
        result["has_steps"] = True

    mentions_difficulty = expected_components.get("mentions_difficulty", False)
    if mentions_difficulty:
        diff_keywords = ["简单", "困难", "难度", "容易", "非常", "中等"]
        result["mentions_difficulty"] = any(kw in answer for kw in diff_keywords)
    else:
        result["mentions_difficulty"] = True

    category = expected_components.get("category")
    if category:
        result["category"] = category in answer
    else:
        result["category"] = True

    return result


# ============================================================================
# Aggregate Statistics
# ============================================================================

def compute_aggregates(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0, "median": 0, "p5": 0, "p25": 0, "p75": 0, "p95": 0, "min": 0, "max": 0, "std": 0, "count": 0}

    sorted_vals = sorted(values)
    n = len(sorted_vals)

    def percentile(data, p):
        k = (n - 1) * p / 100.0
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return data[int(k)]
        return data[f] * (c - k) + data[c] * (k - f)

    mean = sum(sorted_vals) / n
    variance = sum((x - mean) ** 2 for x in sorted_vals) / n if n > 1 else 0

    return {
        "mean": round(mean, 4),
        "median": round(percentile(sorted_vals, 50), 4),
        "p5": round(percentile(sorted_vals, 5), 4),
        "p25": round(percentile(sorted_vals, 25), 4),
        "p75": round(percentile(sorted_vals, 75), 4),
        "p95": round(percentile(sorted_vals, 95), 4),
        "min": round(sorted_vals[0], 4),
        "max": round(sorted_vals[-1], 4),
        "std": round(math.sqrt(variance), 4),
        "count": n,
    }


def compute_category_breakdown(results: List[Dict]) -> Dict[str, Dict[str, Dict[str, float]]]:
    groups = defaultdict(list)
    for r in results:
        cat = r.get("category", "unknown")
        groups[cat].append(r)

    breakdown = {}
    for cat, items in groups.items():
        breakdown[cat] = _aggregate_group(items)
    return breakdown


def _aggregate_group(items: List[Dict]) -> Dict[str, Dict[str, float]]:
    metric_keys = [
        "retrieval.hit_rate", "retrieval.mrr", "retrieval.ndcg",
        "retrieval.precision", "retrieval.recall",
        "generation.faithfulness", "generation.answer_relevance",
        "generation.completeness", "generation.accuracy", "generation.usefulness",
        "e2e.dish_accuracy",
        "latency_ms",
    ]

    agg = {}
    for key in metric_keys:
        values = []
        for item in items:
            val = _nested_get(item, key)
            if val is not None:
                values.append(val)
        if values:
            agg[key] = compute_aggregates(values)
    return agg


def _nested_get(d: Dict, key: str) -> Optional[float]:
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


def parse_answer_relevance_response(response_text: str) -> float:
    try:
        response_text = response_text.strip()
        if response_text.startswith("```"):
            lines = response_text.split("\n")
            response_text = "\n".join(lines[1:-1])
        data = json.loads(response_text)
        score = float(data.get("score", 0.0))
        return max(0.0, min(1.0, score))
    except (json.JSONDecodeError, ValueError, TypeError):
        logger.warning(f"Failed to parse answer relevance response: {response_text[:200]}")
        return 0.0


# ============================================================================
# Comparison
# ============================================================================

def compare_reports(baseline: Dict, current: Dict) -> Dict:
    comparison = {
        "metadata": {
            "baseline": baseline.get("metadata", {}),
            "current": current.get("metadata", {}),
        },
        "metric_deltas": {},
    }

    base_agg = baseline.get("aggregates", {}).get("overall", {})
    curr_agg = current.get("aggregates", {}).get("overall", {})

    all_keys = set(list(base_agg.keys()) + list(curr_agg.keys()))
    for key in sorted(all_keys):
        base_stats = base_agg.get(key, {})
        curr_stats = curr_agg.get(key, {})
        base_mean = base_stats.get("mean", 0)
        curr_mean = curr_stats.get("mean", 0)
        delta = curr_mean - base_mean

        comparison["metric_deltas"][key] = {
            "baseline_mean": base_mean,
            "current_mean": curr_mean,
            "delta": round(delta, 4),
            "pct_change": round(delta / base_mean * 100, 2) if base_mean != 0 else 0,
        }

    return comparison


# ============================================================================
# Report Formatting
# ============================================================================

def format_report_console(report: Dict) -> str:
    lines = []
    lines.append("=" * 70)
    lines.append("  RAG Evaluation Report")
    lines.append("=" * 70)

    meta = report.get("metadata", {})
    lines.append(f"  Timestamp:  {meta.get('timestamp', 'N/A')}")
    lines.append(f"  Test cases: {meta.get('testset_size', 'N/A')}")
    lines.append(f"  Metrics:    {', '.join(meta.get('metrics_run', []))}")
    lines.append("")

    overall = report.get("aggregates", {}).get("overall", {})
    if overall:
        lines.append("-" * 70)
        lines.append(f"  {'Metric':<30} {'Mean':>8} {'Median':>8} {'P5':>8} {'P95':>8}")
        lines.append("-" * 70)
        for key in sorted(overall.keys()):
            stats = overall[key]
            lines.append(
                f"  {key:<30} {stats.get('mean', 0):>8.3f} "
                f"{stats.get('median', 0):>8.3f} "
                f"{stats.get('p5', 0):>8.3f} "
                f"{stats.get('p95', 0):>8.3f}"
            )
        lines.append("")

    by_cat = report.get("aggregates", {}).get("by_category", {})
    if by_cat:
        lines.append("-" * 70)
        lines.append("  Category Breakdown (Hit Rate / MRR / Faithfulness)")
        lines.append("-" * 70)
        for cat in sorted(by_cat.keys()):
            cat_data = by_cat[cat]
            hr = _nested_get({"retrieval": cat_data.get("retrieval.hit_rate", {})}, "retrieval.mean") or 0
            mrr_val = _nested_get({"retrieval": cat_data.get("retrieval.mrr", {})}, "retrieval.mean") or 0
            faith = _nested_get({"generation": cat_data.get("generation.faithfulness", {})}, "generation.mean") or 0
            # Extract mean directly from nested dict
            hr_mean = cat_data.get("retrieval.hit_rate", {}).get("mean", 0)
            mrr_mean = cat_data.get("retrieval.mrr", {}).get("mean", 0)
            faith_mean = cat_data.get("generation.faithfulness", {}).get("mean", 0)
            lines.append(f"  {cat:<20} HR={hr_mean:.3f}  MRR={mrr_mean:.3f}  Faith={faith_mean:.3f}")
        lines.append("")

    self_rag = report.get("aggregates", {}).get("self_rag_effectiveness", {})
    if self_rag:
        lines.append("-" * 70)
        lines.append("  Self-RAG Effectiveness")
        lines.append("-" * 70)
        lines.append(f"  Retry triggered: {self_rag.get('retry_triggered_count', 0)}")
        lines.append(f"  Avg score improvement: {self_rag.get('avg_score_improvement', 0):.3f}")
        lines.append(f"  Retry helped rate: {self_rag.get('retry_helped_rate', 0):.1%}")
        lines.append("")

    lines.append("=" * 70)
    return "\n".join(lines)


def format_comparison_console(comparison: Dict) -> str:
    lines = []
    lines.append("=" * 70)
    lines.append("  RAG Evaluation Comparison")
    lines.append("=" * 70)
    lines.append(f"  {'Metric':<30} {'Baseline':>8} {'Current':>8} {'Delta':>8} {'Pct%':>8}")
    lines.append("-" * 70)

    deltas = comparison.get("metric_deltas", {})
    for key in sorted(deltas.keys()):
        d = deltas[key]
        sign = "+" if d["delta"] > 0 else ""
        lines.append(
            f"  {key:<30} {d['baseline_mean']:>8.3f} "
            f"{d['current_mean']:>8.3f} "
            f"{sign}{d['delta']:>7.3f} "
            f"{sign}{d['pct_change']:>7.1f}%"
        )

    lines.append("=" * 70)
    return "\n".join(lines)
