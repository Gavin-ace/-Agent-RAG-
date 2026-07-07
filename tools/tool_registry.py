"""
工具注册中心
定义 Tool 基类和 ToolRegistry 管理器
"""

import logging
from typing import Callable, Any, Dict, List, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Tool:
    """工具定义"""
    name: str
    description: str
    func: Callable[[str], str]
    parameters_hint: str = ""  # 参数格式提示

    def run(self, input_str: str) -> str:
        """执行工具"""
        try:
            result = self.func(input_str)
            logger.debug(f"工具 {self.name} 执行成功: {result[:100]}")
            return result
        except Exception as e:
            error_msg = f"工具 {self.name} 执行失败: {e}"
            logger.error(error_msg)
            return error_msg


class ToolRegistry:
    """工具注册中心"""

    def __init__(self):
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool):
        """注册工具"""
        self._tools[tool.name] = tool
        logger.info(f"注册工具: {tool.name}")

    def get(self, name: str) -> Optional[Tool]:
        """获取工具"""
        return self._tools.get(name)

    def list_tools(self) -> List[Tool]:
        """列出所有工具"""
        return list(self._tools.values())

    def get_tools_description(self) -> str:
        """获取所有工具的描述（用于 prompt）"""
        lines = []
        for tool in self._tools.values():
            line = f"- {tool.name}: {tool.description}"
            if tool.parameters_hint:
                line += f"\n  参数格式: {tool.parameters_hint}"
            lines.append(line)
        return "\n".join(lines)

    def get_tools_schema(self) -> List[Dict[str, str]]:
        """获取工具 schema（用于 LLM function calling）"""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters_hint": tool.parameters_hint
            }
            for tool in self._tools.values()
        ]
