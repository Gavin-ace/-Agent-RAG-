"""
Planner Agent - 总调度
分析问题复杂度，制定执行计划，分配任务给其他 Agent
"""

import logging
import json
from typing import List, Dict, Any
from dataclasses import dataclass, field

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)


@dataclass
class PlanStep:
    """计划步骤"""
    step_id: int
    agent: str  # 'retriever', 'tool', 'generator', 'critic'
    action: str
    description: str
    priority: int = 1


@dataclass
class ExecutionPlan:
    """执行计划"""
    query_type: str  # 'simple_qa', 'complex_reasoning', 'multi_step', 'tool_required'
    complexity: float  # 0-1
    steps: List[PlanStep] = field(default_factory=list)
    needs_tools: bool = False
    needs_decomposition: bool = False
    needs_retrieval: bool = True   # 是否需要从知识库检索食谱文档
    estimated_llm_calls: int = 1


class PlannerAgent:
    """
    Planner Agent
    负责分析问题、制定执行计划、协调其他 Agent
    """

    def __init__(self, llm):
        self.llm = llm

        self.planning_prompt = ChatPromptTemplate.from_template("""
你是一个任务规划专家。请分析用户问题，制定执行计划。

用户问题: {query}
对话历史: {chat_history}

可用的执行 Agent:
- retriever: 检索专家，负责从知识库中查找相关食谱文档
- tool: 工具专家，可调用营养查询、单位换算、食材替换、计算器等工具
- generator: 生成专家，负责基于检索结果生成答案
- critic: 审查专家，负责检查答案质量和忠实度

请分析问题并返回 JSON 格式的执行计划（不要包含其他内容）:
{{
  "query_type": "simple_qa|complex_reasoning|multi_step|tool_required",
  "complexity": 0.0到1.0,
  "needs_tools": true/false,
  "needs_decomposition": true/false,
  "needs_retrieval": true/false,
  "estimated_llm_calls": 估计需要的LLM调用次数,
  "steps": [
    {{"step_id": 1, "agent": "retriever", "action": "search", "description": "检索相关食谱", "priority": 1}},
    {{"step_id": 2, "agent": "generator", "action": "generate", "description": "生成答案", "priority": 2}}
  ]
}}

分析要点:
1. 简单的菜品查询 → simple_qa, 只需 retriever + generator, needs_retrieval=true
2. 需要营养计算/单位换算 → tool_required, 需要 tool agent
3. 复合问题（推荐+做法） → multi_step, 需要 decompose
4. 对比分析/多步推理 → complex_reasoning, 需要多轮 retriever + tool

needs_retrieval 判断规则（非常重要）:
- true: 问题涉及具体菜品名称、做法、食材、烹饪方法等，需要从食谱知识库中查找信息
- false: 问题只需要工具即可回答，不需要食谱文档。包括：
  * 纯单位换算（如"500g等于多少斤"）
  * 纯食材替换（如"没有料酒用什么代替"）
  * 纯数学计算（如"250*3等于多少"）
  * 纯营养数据查询（如"鸡蛋的热量"，不需要具体食谱上下文）
""")

    def plan(self, query: str, chat_history: str = "") -> ExecutionPlan:
        """
        制定执行计划

        Args:
            query: 用户问题
            chat_history: 对话历史

        Returns:
            ExecutionPlan
        """
        chain = self.planning_prompt | self.llm | StrOutputParser()
        response = chain.invoke({
            "query": query,
            "chat_history": chat_history or "无"
        }).strip()

        try:
            start = response.find('{')
            end = response.rfind('}') + 1
            if start >= 0 and end > start:
                data = json.loads(response[start:end])
            else:
                return self._default_plan()
        except Exception as e:
            logger.warning(f"Planner 解析失败: {e}")
            return self._default_plan()

        steps = []
        for s in data.get("steps", []):
            steps.append(PlanStep(
                step_id=s.get("step_id", 0),
                agent=s.get("agent", "generator"),
                action=s.get("action", "generate"),
                description=s.get("description", ""),
                priority=s.get("priority", 1)
            ))

        plan = ExecutionPlan(
            query_type=data.get("query_type", "simple_qa"),
            complexity=data.get("complexity", 0.5),
            steps=steps,
            needs_tools=data.get("needs_tools", False),
            needs_decomposition=data.get("needs_decomposition", False),
            needs_retrieval=data.get("needs_retrieval", True),
            estimated_llm_calls=data.get("estimated_llm_calls", 2)
        )

        logger.info(f"执行计划: type={plan.query_type}, complexity={plan.complexity:.1f}, "
                    f"steps={len(plan.steps)}, tools={plan.needs_tools}, retrieval={plan.needs_retrieval}")
        return plan

    def _default_plan(self) -> ExecutionPlan:
        """默认计划：简单检索 + 生成"""
        return ExecutionPlan(
            query_type="simple_qa",
            complexity=0.3,
            steps=[
                PlanStep(1, "retriever", "search", "检索相关食谱"),
                PlanStep(2, "generator", "generate", "生成答案"),
            ],
            needs_tools=False,
            needs_decomposition=False,
            needs_retrieval=True,
            estimated_llm_calls=2
        )
