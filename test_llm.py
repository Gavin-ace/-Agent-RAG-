"""
LLM 连接测试脚本
测试当前配置的模型是否能正常调用
"""

import os
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

# Windows 终端编码兼容
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
load_dotenv()


def test_connection():
    print("=" * 50)
    print("  LLM Connection Test")
    print("=" * 50)

    # 1. 检测 API key
    print("\n[1/4] Detecting API key...")
    from rag_modules.llm_factory import detect_provider, PROVIDERS

    provider = detect_provider()
    if not provider:
        print("[FAIL] No API key found!")
        print("Set one of these in .env:")
        for cfg in PROVIDERS.values():
            print(f"  {cfg['env_key']}=<your_key>  # {cfg['name']}")
        return False

    info = PROVIDERS[provider]
    api_key = os.getenv(info["env_key"]) or os.getenv(info.get("env_key_alt", ""), "")
    masked_key = api_key[:8] + "..." + api_key[-4:] if len(api_key) > 12 else "***"
    print(f"[OK] Provider: {info['name']}")
    print(f"     Key: {masked_key}")
    print(f"     Model: {info['default_model']}")
    print(f"     URL: {info['base_url']}")

    # 2. 创建 LLM 实例
    print("\n[2/4] Creating LLM instance...")
    try:
        from rag_modules.llm_factory import create_llm
        llm = create_llm(provider=provider)
        print(f"[OK] LLM created: {type(llm).__name__}")
    except Exception as e:
        print(f"[FAIL] LLM creation failed: {e}")
        return False

    # 3. 发送测试请求
    print("\n[3/4] Sending test request...")
    test_prompt = "Say hello in one sentence."
    print(f"     Input: \"{test_prompt}\"")

    start_time = time.time()
    try:
        from langchain_core.messages import HumanMessage
        response = llm.invoke([HumanMessage(content=test_prompt)])
        elapsed = time.time() - start_time

        content = response.content if hasattr(response, 'content') else str(response)
        print(f"[OK] Response ({elapsed:.1f}s):")
        print(f"     {content[:200]}")

    except Exception as e:
        elapsed = time.time() - start_time
        print(f"[FAIL] Request failed ({elapsed:.1f}s): {e}")

        err_str = str(e).lower()
        if "timeout" in err_str or "timed out" in err_str:
            print("  -> Timeout, check network/proxy")
        elif "401" in err_str or "unauthorized" in err_str:
            print("  -> Invalid API key")
        elif "403" in err_str or "forbidden" in err_str:
            print("  -> No permission, check key/balance")
        elif "404" in err_str:
            print("  -> Wrong API URL or model name")
        elif "connection" in err_str or "resolve" in err_str:
            print("  -> Network connection failed")
        return False

    # 4. 测试流式输出
    print("\n[4/4] Testing stream output...")
    try:
        chunks = []
        for chunk in llm.stream([HumanMessage(content="Say OK")]):
            c = chunk.content if hasattr(chunk, 'content') else str(chunk)
            chunks.append(c)
            print(c, end="", flush=True)
        print()
        print(f"[OK] Stream works ({len(chunks)} chunks)")
    except Exception as e:
        print(f"[WARN] Stream failed: {e} (non-fatal)")

    # 总结
    print("\n" + "=" * 50)
    print("  [OK] LLM connection test PASSED!")
    print(f"  Provider: {info['name']}")
    print(f"  Model: {info['default_model']}")
    print("=" * 50)
    return True


if __name__ == "__main__":
    success = test_connection()
    sys.exit(0 if success else 1)
