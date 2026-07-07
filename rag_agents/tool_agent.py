"""
Tool Agent - 工具专家
负责调用外部工具完成特定任务
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)


@dataclass
class ToolCallResult:
    """工具调用结果"""
    tool_name: str
    input_str: str
    output: str
    success: bool = True


class ToolAgent:
    """
    Tool Agent
    负责判断是否需要工具、选择工具、执行工具调用
    """

    def __init__(self, llm, tool_registry):
        """
        Args:
            llm: LLM 实例
            tool_registry: 工具注册中心
        """
        self.llm = llm
        self.tool_registry = tool_registry

        self.tool_selection_prompt = ChatPromptTemplate.from_template("""
你是一个工具选择专家。根据用户问题，判断是否需要调用工具，如果需要则选择合适的工具。

用户问题: {query}
检索到的信息: {context}

可用工具:
{tools_description}

请返回 JSON 格式（不要包含其他内容）:
{{
  "needs_tool": true/false,
  "tool_name": "工具名称",
  "tool_input": "工具输入参数",
  "reasoning": "选择原因"
}}

如果不需要工具:
{{"needs_tool": false, "tool_name": "", "tool_input": "", "reasoning": "原因"}}

工具选择指南:
- 营养/热量查询 → nutrition_lookup
- 单位换算（斤/克/汤匙等） → unit_converter
- 食材替换建议 → ingredient_substitute
- 数学计算 → calculator
""")

    def decide_and_execute(self, query: str, context: str = "") -> Optional[ToolCallResult]:
        """
        判断是否需要工具，如果需要则执行

        Args:
            query: 用户问题
            context: 检索到的上下文信息

        Returns:
            ToolCallResult 或 None（不需要工具）
        """
        tools_desc = self.tool_registry.get_tools_description()

        chain = self.tool_selection_prompt | self.llm | StrOutputParser()
        response = chain.invoke({
            "query": query,
            "context": context[:500] if context else "无",
            "tools_description": tools_desc
        }).strip()

        try:
            import json
            start = response.find('{')
            end = response.rfind('}') + 1
            if start >= 0 and end > start:
                data = json.loads(response[start:end])
            else:
                return None
        except Exception as e:
            logger.warning(f"Tool Agent 解析失败: {e}")
            return None

        if not data.get("needs_tool", False):
            logger.info(f"Tool Agent: 不需要工具 ({data.get('reasoning', '')})")
            return None

        tool_name = data.get("tool_name", "")
        tool_input = data.get("tool_input", "")

        if not tool_name:
            return None

        tool = self.tool_registry.get(tool_name)
        if not tool:
            logger.warning(f"Tool Agent: 工具 '{tool_name}' 不存在")
            return ToolCallResult(
                tool_name=tool_name,
                input_str=tool_input,
                output=f"错误: 工具 '{tool_name}' 不存在",
                success=False
            )

        # 执行工具
        logger.info(f"Tool Agent: 调用 {tool_name}({tool_input})")
        output = tool.run(tool_input)

        return ToolCallResult(
            tool_name=tool_name,
            input_str=tool_input,
            output=output,
            success=True
        )

    def execute_specific(self, tool_name: str, tool_input: str) -> ToolCallResult:
        """直接执行指定工具"""
        tool = self.tool_registry.get(tool_name)
        if not tool:
            return ToolCallResult(
                tool_name=tool_name,
                input_str=tool_input,
                output=f"错误: 工具 '{tool_name}' 不存在",
                success=False
            )

        output = tool.run(tool_input)
        return ToolCallResult(
            tool_name=tool_name,
            input_str=tool_input,
            output=output,
            success=True
        )

    def batch_execute(self, calls: List[Dict[str, str]]) -> List[ToolCallResult]:
        """
        批量执行工具调用

        Args:
            calls: [{"tool": "name", "input": "input_str"}, ...]

        Returns:
            List[ToolCallResult]
        """
        results = []
        for call in calls:
            result = self.execute_specific(call["tool"], call["input"])
            results.append(result)
        return results
