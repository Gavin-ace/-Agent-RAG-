"""
Agent Orchestrator - 多 Agent 编排器
协调 Planner / Retriever / Tool / Generator / Critic 五个 Agent 的协作
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from langchain_core.documents import Document

from .planner import PlannerAgent, ExecutionPlan
from .retriever_agent import RetrieverAgent, RetrievalResult
from .tool_agent import ToolAgent, ToolCallResult
from .generator_agent import GeneratorAgent, GenerationResult
from .critic_agent import CriticAgent, CriticVerdict

logger = logging.getLogger(__name__)


@dataclass
class AgentState:
    """Agent 协作状态"""
    query: str = ""
    chat_history: str = ""
    plan: Optional[ExecutionPlan] = None
    retrieval_result: Optional[RetrievalResult] = None
    tool_result: Optional[ToolCallResult] = None
    generation_result: Optional[GenerationResult] = None
    critic_verdict: Optional[CriticVerdict] = None
    final_answer: str = ""
    execution_log: List[str] = field(default_factory=list)

    def log(self, message: str):
        self.execution_log.append(message)
        logger.info(f"[Orchestrator] {message}")


class AgentOrchestrator:
    """
    Agent 编排器
    实现五个 Agent 的协调工作流
    """

    def __init__(self, llm, retrieval_module, tool_registry,
                 grader=None, approval_threshold: float = 0.7):
        """
        Args:
            llm: LLM 实例
            retrieval_module: 检索模块
            tool_registry: 工具注册中心
            grader: SelfGrader（可选）
            approval_threshold: 答案通过阈值
        """
        self.planner = PlannerAgent(llm)
        self.retriever = RetrieverAgent(retrieval_module, grader)
        self.tool_agent = ToolAgent(llm, tool_registry)
        self.generator = GeneratorAgent(llm)
        self.critic = CriticAgent(llm, approval_threshold)

    def run(self, question: str, chat_history: str = "",
            filters: Optional[Dict[str, Any]] = None,
            top_k: int = 3) -> AgentState:
        """
        执行完整的 Agent 协作流程

        Args:
            question: 用户问题
            chat_history: 对话历史
            filters: 元数据过滤条件
            top_k: 检索数量

        Returns:
            AgentState 包含完整执行状态
        """
        state = AgentState(query=question, chat_history=chat_history)

        # ========== Step 1: Planner 制定计划 ==========
        state.log("Step 1: Planner 制定执行计划")
        state.plan = self.planner.plan(question, chat_history)
        state.log(f"计划: type={state.plan.query_type}, complexity={state.plan.complexity:.1f}, "
                 f"steps={len(state.plan.steps)}, needs_retrieval={state.plan.needs_retrieval}")

        # ========== Step 2: Retriever 检索（条件化）==========
        if state.plan.needs_retrieval:
            state.log("Step 2: Retriever 检索相关文档")
            state.retrieval_result = self.retriever.search(
                question, top_k=top_k, filters=filters
            )
            state.log(f"检索: strategy={state.retrieval_result.strategy_used}, "
                     f"docs={len(state.retrieval_result.docs)}")
        else:
            state.log("Step 2: 跳过检索（问题不需要食谱文档）")
            state.retrieval_result = RetrievalResult(docs=[], strategy_used="skipped")

        # ========== Step 3: Tool Agent（如果需要）==========
        if state.plan.needs_tools:
            state.log("Step 3: Tool Agent 判断是否需要工具")
            # 构建上下文给 Tool Agent（可能为空）
            context = "\n".join([d.page_content[:1000] for d in state.retrieval_result.docs[:2]])
            state.tool_result = self.tool_agent.decide_and_execute(question, context)

            if state.tool_result:
                state.log(f"工具调用: {state.tool_result.tool_name}({state.tool_result.input_str})")
            else:
                state.log("不需要工具调用")
        else:
            state.log("Step 3: 跳过（计划中不需要工具）")

        # ========== Step 4: Generator 生成答案 ==========
        state.log("Step 4: Generator 生成答案")

        # 确定答案类型
        answer_type = "basic"
        if state.plan.query_type == "multi_step":
            answer_type = "step_by_step"

        tool_output = state.tool_result.output if state.tool_result else ""
        state.generation_result = self.generator.generate(
            question,
            state.retrieval_result.docs,
            answer_type=answer_type,
            tool_result=tool_output
        )
        state.log(f"生成: type={state.generation_result.answer_type}, "
                 f"sources={state.generation_result.sources}")

        # ========== Step 5: Critic 审查 ==========
        state.log("Step 5: Critic 审查答案质量")
        final_answer, verdict = self.critic.review_and_iterate(
            question,
            state.generation_result.answer,
            state.retrieval_result.docs,
            self.generator
        )
        state.critic_verdict = verdict
        state.final_answer = final_answer
        state.log(f"审查: approved={verdict.approved}, overall={verdict.overall_score:.2f}, "
                 f"revisions={self.critic.revision_count}")

        return state

    def run_simple(self, question: str, docs: List[Document],
                    tool_result: str = "") -> str:
        """
        简化执行：跳过 Planner，直接检索+生成

        Args:
            question: 用户问题
            docs: 已检索到的文档
            tool_result: 工具结果（可选）

        Returns:
            最终答案
        """
        # 生成
        answer_type = "with_tools" if tool_result else "basic"
        gen_result = self.generator.generate(
            question, docs, answer_type=answer_type, tool_result=tool_result
        )

        # 审查
        final_answer, verdict = self.critic.review_and_iterate(
            question, gen_result.answer, docs, self.generator
        )

        return final_answer
