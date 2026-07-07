"""
ReAct Agent 模块
实现 Reasoning + Acting 循环，支持工具调用和多步推理
"""

import logging
import json
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)


@dataclass
class AgentStep:
    """Agent 执行步骤"""
    step_type: str  # 'thought', 'action', 'observation', 'answer'
    content: str
    tool_name: str = ""
    tool_input: str = ""
    tool_output: str = ""


@dataclass
class AgentResult:
    """Agent 执行结果"""
    answer: str
    steps: List[AgentStep] = field(default_factory=list)
    total_steps: int = 0
    tools_used: List[str] = field(default_factory=list)
    success: bool = True


class ReActAgent:
    """
    ReAct Agent
    实现 Thought → Action → Observation 循环
    """

    def __init__(self, llm, tool_registry, max_steps: int = 6):
        """
        Args:
            llm: LLM 实例
            tool_registry: 工具注册中心
            max_steps: 最大执行步数
        """
        self.llm = llm
        self.tool_registry = tool_registry
        self.max_steps = max_steps

        self.react_prompt = ChatPromptTemplate.from_template("""
你是一个专业的烹饪助手，可以使用工具来帮助回答用户的问题。

可用工具:
{tools_description}

请严格按照以下格式思考和行动:

Thought: 分析当前情况，决定下一步行动
Action: 工具名称
Action Input: 工具输入参数

当你得到足够信息后，给出最终答案:

Thought: 我已经收集到足够信息，可以回答了
Final Answer: 最终答案

重要规则:
1. 每次只使用一个工具
2. 如果不需要工具，直接给出 Final Answer
3. 如果工具返回的信息不够，可以再次调用或其他工具
4. 不要编造工具不存在的功能
5. 最终答案要完整、实用、基于工具返回的真实数据

对话历史:
{chat_history}

用户问题: {question}

之前的步骤:
{scratchpad}

继续（Thought: 或 Final Answer:）:
""")

    def _format_tools_description(self) -> str:
        """格式化工具描述"""
        return self.tool_registry.get_tools_description()

    def _parse_action(self, text: str) -> Optional[Dict[str, str]]:
        """
        从 LLM 输出中解析 Action 和 Action Input

        Returns:
            {"tool": "tool_name", "input": "input_str"} 或 None
        """
        lines = text.strip().split('\n')
        action = None
        action_input = None

        for line in lines:
            line = line.strip()
            if line.startswith('Action:'):
                action = line[len('Action:'):].strip()
            elif line.startswith('Action Input:'):
                action_input = line[len('Action Input:'):].strip()

        if action and action_input is not None:
            return {"tool": action, "input": action_input}
        return None

    def _parse_final_answer(self, text: str) -> Optional[str]:
        """从 LLM 输出中解析 Final Answer"""
        marker = "Final Answer:"
        idx = text.find(marker)
        if idx >= 0:
            return text[idx + len(marker):].strip()
        return None

    def _format_scratchpad(self, steps: List[AgentStep]) -> str:
        """格式化执行历史"""
        lines = []
        for step in steps:
            if step.step_type == 'thought':
                lines.append(f"Thought: {step.content}")
            elif step.step_type == 'action':
                lines.append(f"Action: {step.tool_name}")
                lines.append(f"Action Input: {step.tool_input}")
            elif step.step_type == 'observation':
                lines.append(f"Observation: {step.tool_output}")
        return "\n".join(lines)

    def run(self, question: str, chat_history: str = "") -> AgentResult:
        """
        执行 ReAct 循环

        Args:
            question: 用户问题
            chat_history: 对话历史（可选）

        Returns:
            AgentResult
        """
        steps: List[AgentStep] = []
        tools_used: List[str] = []

        tools_desc = self._format_tools_description()

        for step_num in range(self.max_steps):
            scratchpad = self._format_scratchpad(steps)

            # 调用 LLM
            chain = self.react_prompt | self.llm | StrOutputParser()
            response = chain.invoke({
                "tools_description": tools_desc,
                "chat_history": chat_history or "无",
                "question": question,
                "scratchpad": scratchpad or "（开始）"
            }).strip()

            logger.debug(f"ReAct Step {step_num + 1}:\n{response}")

            # 检查是否有 Final Answer
            final_answer = self._parse_final_answer(response)
            if final_answer:
                steps.append(AgentStep(step_type='answer', content=final_answer))
                logger.info(f"ReAct Agent 完成，共 {step_num + 1} 步，使用工具: {tools_used}")
                return AgentResult(
                    answer=final_answer,
                    steps=steps,
                    total_steps=step_num + 1,
                    tools_used=tools_used,
                    success=True
                )

            # 解析 Thought
            thought_lines = []
            for line in response.split('\n'):
                if line.strip().startswith('Thought:'):
                    thought_lines.append(line.strip()[len('Thought:'):].strip())
            if thought_lines:
                steps.append(AgentStep(step_type='thought', content=thought_lines[-1]))

            # 解析 Action
            action = self._parse_action(response)
            if action:
                tool_name = action["tool"]
                tool_input = action["input"]

                steps.append(AgentStep(
                    step_type='action',
                    content=f"调用工具 {tool_name}",
                    tool_name=tool_name,
                    tool_input=tool_input
                ))

                # 执行工具
                tool = self.tool_registry.get(tool_name)
                if tool:
                    tool_output = tool.run(tool_input)
                    if tool_name not in tools_used:
                        tools_used.append(tool_name)
                else:
                    tool_output = f"错误: 未找到工具 '{tool_name}'。可用工具: {', '.join([t.name for t in self.tool_registry.list_tools()])}"

                steps.append(AgentStep(
                    step_type='observation',
                    content=tool_output,
                    tool_output=tool_output
                ))
            else:
                # 无法解析，添加 observation 提示
                steps.append(AgentStep(
                    step_type='observation',
                    content="请按正确格式输出: Thought: ... / Action: ... / Action Input: ..."
                ))

        # 超过最大步数
        logger.warning(f"ReAct Agent 达到最大步数 {self.max_steps}")
        last_answer = "抱歉，经过多步推理仍未找到满意答案。请尝试简化您的问题。"
        for step in reversed(steps):
            if step.step_type == 'thought':
                last_answer = f"基于已有信息：{step.content}\n\n请尝试用更具体的问题提问。"
                break

        return AgentResult(
            answer=last_answer,
            steps=steps,
            total_steps=self.max_steps,
            tools_used=tools_used,
            success=False
        )

    def run_with_context(self, question: str, context_docs: list,
                          chat_history: str = "") -> AgentResult:
        """
        带检索上下文的 ReAct 执行
        将检索到的文档作为初始 Observation 注入

        Args:
            question: 用户问题
            context_docs: 检索到的文档列表
            chat_history: 对话历史

        Returns:
            AgentResult
        """
        # 将检索文档格式化为初始上下文
        context_parts = []
        for i, doc in enumerate(context_docs[:3], 1):
            dish_name = doc.metadata.get('dish_name', '未知')
            context_parts.append(f"【文档{i}】{dish_name}: {doc.page_content[:1000]}")

        context_text = "\n".join(context_parts)

        # 预填充一个 observation 步骤
        pre_steps = [
            AgentStep(
                step_type='observation',
                content=f"已检索到的相关食谱信息:\n{context_text}",
                tool_output=context_text
            )
        ]

        # 修改问题，加入上下文提示
        enhanced_question = f"{question}\n\n（系统已预先检索到相关食谱信息，可在回答中参考。如需更多信息可调用工具）"

        # 使用预填充步骤开始
        steps = pre_steps
        tools_used = []

        tools_desc = self._format_tools_description()

        for step_num in range(self.max_steps):
            scratchpad = self._format_scratchpad(steps)

            chain = self.react_prompt | self.llm | StrOutputParser()
            response = chain.invoke({
                "tools_description": tools_desc,
                "chat_history": chat_history or "无",
                "question": enhanced_question,
                "scratchpad": scratchpad
            }).strip()

            final_answer = self._parse_final_answer(response)
            if final_answer:
                steps.append(AgentStep(step_type='answer', content=final_answer))
                return AgentResult(
                    answer=final_answer,
                    steps=steps,
                    total_steps=step_num + 1,
                    tools_used=tools_used,
                    success=True
                )

            # 解析 Thought
            for line in response.split('\n'):
                if line.strip().startswith('Thought:'):
                    steps.append(AgentStep(step_type='thought',
                                          content=line.strip()[len('Thought:'):].strip()))

            action = self._parse_action(response)
            if action:
                tool_name = action["tool"]
                tool_input = action["input"]
                steps.append(AgentStep(step_type='action', content="",
                                      tool_name=tool_name, tool_input=tool_input))

                tool = self.tool_registry.get(tool_name)
                if tool:
                    tool_output = tool.run(tool_input)
                    if tool_name not in tools_used:
                        tools_used.append(tool_name)
                else:
                    tool_output = f"错误: 未找到工具 '{tool_name}'"

                steps.append(AgentStep(step_type='observation', content="",
                                      tool_output=tool_output))

        return AgentResult(
            answer="经过多步推理，已基于检索信息和工具计算为您整理答案。",
            steps=steps,
            total_steps=self.max_steps,
            tools_used=tools_used,
            success=False
        )
