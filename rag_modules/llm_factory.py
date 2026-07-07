"""
LLM 工厂模块
根据环境变量中配置的 API key 自动检测并创建对应的 LLM 实例
支持: OpenAI / 智谱 / DeepSeek / Moonshot / 通义千问
"""

import os
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)


# ============================================================================
# 提供商配置表
# ============================================================================

PROVIDERS = {
    "openai": {
        "name": "OpenAI",
        "env_key": "OPENAI_API_KEY",
        "default_model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1",
    },
    "zhipuai": {
        "name": "智谱 GLM",
        "env_key": "ZHIPUAI_API_KEY",
        "default_model": "glm-4-flash",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
    },
    "deepseek": {
        "name": "DeepSeek",
        "env_key": "DEEPSEEK_API_KEY",
        "default_model": "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
    },
    "moonshot": {
        "name": "Moonshot (Kimi)",
        "env_key": "MOONSHOT_API_KEY",
        "default_model": "moonshot-v1-8k",
        "base_url": "https://api.moonshot.cn/v1",
    },
    "qwen": {
        "name": "通义千问",
        "env_key": "DASHSCOPE_API_KEY",
        "default_model": "qwen-turbo",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    },
    "mimo": {
        "name": "小米 MiMo",
        "env_key": "MIMO_API_KEY",  # 也支持直接用 MIMO_API_KEY
        "default_model": "mimo-v2.5-pro",  # 通过小米自有 API 时的模型名
        "base_url": "https://token-plan-cn.xiaomimimo.com/v1",  # 小米自有 API（如有）
    },
}


# ============================================================================
# 检测函数
# ============================================================================

def detect_provider() -> Optional[str]:
    """
    根据环境变量自动检测可用的 LLM 提供商

    按优先级检查:
    1. OPENAI_API_KEY → openai
    2. ZHIPUAI_API_KEY → zhipuai
    3. DEEPSEEK_API_KEY → deepseek
    4. MOONSHOT_API_KEY → moonshot
    5. DASHSCOPE_API_KEY → qwen
    6. SILICONFLOW_API_KEY / MIMO_API_KEY → mimo

    Returns:
        提供商名称，如 "openai" / "zhipuai"，未找到返回 None
    """
    for provider_id, config in PROVIDERS.items():
        # 主 API key
        if os.getenv(config["env_key"]):
            logger.info(f"检测到 LLM 提供商: {config['name']} ({config['env_key']})")
            return provider_id
        # 备选 API key（如 MiMo 支持 SILICONFLOW_API_KEY 或 MIMO_API_KEY）
        alt_key = config.get("env_key_alt")
        if alt_key and os.getenv(alt_key):
            logger.info(f"检测到 LLM 提供商: {config['name']} ({alt_key})")
            return provider_id

    return None


def get_provider_info(provider_id: str) -> Dict[str, Any]:
    """获取提供商配置信息"""
    return PROVIDERS.get(provider_id, {})


# ============================================================================
# 创建 LLM 实例
# ============================================================================

def create_llm(
    provider: str = "auto",
    model: str = "",
    temperature: float = 0.1,
    max_tokens: int = 2048,
    timeout: int = 120,
):
    """
    创建 LLM 实例（统一入口）

    Args:
        provider: 提供商名称，"auto" 表示自动检测
        model: 模型名称，为空则用提供商默认模型
        temperature: 生成温度
        max_tokens: 最大输出 token 数
        timeout: API 超时时间（秒）

    Returns:
        LangChain ChatModel 实例

    Raises:
        ValueError: 未找到可用的 API key
    """
    # 自动检测提供商
    if provider == "auto":
        provider = detect_provider()
        if not provider:
            raise ValueError(
                "未检测到任何 LLM API key。请在 .env 中配置以下任一环境变量:\n"
                + "\n".join(
                    f"  {cfg['env_key']}=<your_key>  # {cfg['name']}"
                    for cfg in PROVIDERS.values()
                )
            )

    config = PROVIDERS.get(provider)
    if not config:
        raise ValueError(f"未知的 LLM 提供商: {provider}。支持: {list(PROVIDERS.keys())}")

    # 获取 API key（支持备选 key）
    api_key = os.getenv(config["env_key"])
    if not api_key:
        alt_key = config.get("env_key_alt")
        if alt_key:
            api_key = os.getenv(alt_key)
    if not api_key:
        raise ValueError(f"未设置 {config['env_key']}" +
                         (f" 或 {config['env_key_alt']}" if config.get("env_key_alt") else ""))

    # 获取模型名和 base_url（支持备选，如 MIMO_API_KEY 走小米自有 API）
    is_alt_key = not os.getenv(config["env_key"]) and config.get("env_key_alt") and os.getenv(config["env_key_alt"])
    if is_alt_key and config.get("default_model_alt"):
        model = model or config["default_model_alt"]
        # 使用备选 base_url（如有）
        if config.get("base_url_alt"):
            config = {**config, "base_url": config["base_url_alt"]}
    else:
        model = model or config["default_model"]

    logger.info(f"创建 LLM: {config['name']} / {model} (timeout={timeout}s)")

    # 按提供商分发创建（智谱走专用实现，其余走 OpenAI 兼容）
    if provider == "zhipuai":
        return _create_zhipuai(api_key, model, temperature, max_tokens, timeout)
    else:
        return _create_openai_compatible(api_key, model, config, temperature, max_tokens, timeout)


# ============================================================================
# 各提供商创建函数
# ============================================================================

def _create_openai_compatible(
    api_key: str, model: str, config: Dict,
    temperature: float, max_tokens: int, timeout: int
):
    """创建 OpenAI 兼容的 LLM（OpenAI/DeepSeek/Moonshot/Qwen 都走这个）"""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        raise ImportError(
            "使用 OpenAI/DeepSeek/Moonshot/Qwen 模型需要安装 langchain-openai:\n"
            "  pip install langchain-openai"
        )

    return ChatOpenAI(
        api_key=api_key,
        model=model,
        base_url=config["base_url"],
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )


def _create_zhipuai(
    api_key: str, model: str,
    temperature: float, max_tokens: int, timeout: int
):
    """创建智谱 GLM LLM（带超时覆盖）"""
    from langchain_community.chat_models import ChatZhipuAI

    # ChatZhipuAI 内部硬编码 timeout=60，需要用子类覆盖
    class ChatZhipuAILongTimeout(ChatZhipuAI):
        _custom_timeout: int = timeout

        def _generate(self, *args, **kwargs):
            import json as _json
            import httpx
            from langchain_core.messages import AIMessage
            from langchain_community.chat_models.zhipuai import _truncate_params

            messages = kwargs.get("messages") or (args[0] if args else [])
            stop = kwargs.get("stop", None)
            params = self._default_params
            if stop:
                params["stop"] = stop
            _truncate_params(params)
            payload = {**params, "messages": [m.dict() for m in messages]}

            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.zhipuai_api_key}",
            }

            with httpx.Client(headers=headers, timeout=self._custom_timeout) as client:
                response = client.post(self.zhipuai_api_base, json=payload)
                response.raise_for_status()
                data = response.json()

            if "error" in data:
                raise ValueError(f"API Error: {data['error']}")

            message_data = data["choices"][0]["message"]
            message = AIMessage(
                content=message_data.get("content", ""),
                additional_kwargs={},
                response_metadata={"token_usage": data.get("usage", {})},
            )
            return message

    return ChatZhipuAILongTimeout(
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )
