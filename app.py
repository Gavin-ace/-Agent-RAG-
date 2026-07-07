"""
尝尝咸淡 RAG 系统 - Streamlit 可视化界面
集成 Self-RAG / Query分解 / ReAct Agent / Multi-Agent / 答案反思 / 多轮对话
"""

import os
import sys
import time
import logging
from pathlib import Path
from typing import List, Dict, Any

sys.path.append(str(Path(__file__).parent))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ============================================================================
# 页面配置
# ============================================================================
st.set_page_config(
    page_title="尝尝咸淡 RAG",
    page_icon="🍳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS
st.markdown("""
<style>
/* 全局字体 */
.stApp {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}

/* 聊天气泡 */
.chat-user {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 12px 16px;
    border-radius: 18px 18px 4px 18px;
    margin: 8px 0;
    max-width: 80%;
    float: right;
    clear: both;
}
.chat-assistant {
    background: #f0f2f6;
    color: #1a1a2e;
    padding: 12px 16px;
    border-radius: 18px 18px 18px 4px;
    margin: 8px 0;
    max-width: 80%;
    float: left;
    clear: both;
}

/* 侧边栏卡片 */
.sidebar-card {
    background: #ffffff;
    border: 1px solid #e0e0e0;
    border-radius: 12px;
    padding: 16px;
    margin: 8px 0;
    box-shadow: 0 2px 4px rgba(0,0,0,0.05);
}

/* 标签样式 */
.tag {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 12px;
    margin: 2px;
}
.tag-relevant { background: #d4edda; color: #155724; }
.tag-ambiguous { background: #fff3cd; color: #856404; }
.tag-irrelevant { background: #f8d7da; color: #721c24; }
.tag-tool { background: #d1ecf1; color: #0c5460; }
.tag-agent { background: #e2d5f1; color: #4a1a8a; }

/* 指标卡片 */
.metric-card {
    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    border-radius: 12px;
    padding: 16px;
    text-align: center;
    margin: 4px;
}
.metric-value {
    font-size: 28px;
    font-weight: bold;
    color: #2d3436;
}
.metric-label {
    font-size: 12px;
    color: #636e72;
    margin-top: 4px;
}

/* 步骤时间线 */
.step-timeline {
    border-left: 3px solid #667eea;
    padding-left: 16px;
    margin: 8px 0;
}
.step-item {
    position: relative;
    margin: 12px 0;
    padding: 8px 12px;
    background: #f8f9fa;
    border-radius: 8px;
}
.step-item::before {
    content: "";
    position: absolute;
    left: -23px;
    top: 12px;
    width: 10px;
    height: 10px;
    background: #667eea;
    border-radius: 50%;
}

/* 工具调用卡片 */
.tool-card {
    background: linear-gradient(135deg, #e0f7fa 0%, #b2ebf2 100%);
    border-radius: 10px;
    padding: 12px;
    margin: 6px 0;
    border-left: 4px solid #00acc1;
}

/* 隐藏 Streamlit 默认元素 */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ============================================================================
# 初始化 Session State
# ============================================================================
def init_session_state():
    """初始化 session state"""
    defaults = {
        "messages": [],
        "system_initialized": False,
        "knowledge_base_built": False,
        "rag_system": None,
        "use_agent_mode": False,
        "show_debug": False,
        "stats": {},
        "processing": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ============================================================================
# RAG 系统初始化
# ============================================================================
@st.cache_resource
def load_rag_system():
    """加载 RAG 系统（缓存）"""
    from main import RecipeRAGSystem
    from config import RAGConfig

    config = RAGConfig()
    system = RecipeRAGSystem(config=config, enable_agents=True)
    system.initialize_system()
    system.build_knowledge_base()
    return system


def ensure_system():
    """确保系统已初始化"""
    if not st.session_state.system_initialized:
        with st.spinner("正在初始化 RAG 系统（首次加载需要下载模型）..."):
            try:
                st.session_state.rag_system = load_rag_system()
                st.session_state.system_initialized = True
                st.session_state.knowledge_base_built = True
                stats = st.session_state.rag_system.data_module.get_statistics()
                st.session_state.stats = stats
            except Exception as e:
                st.error(f"系统初始化失败: {e}")
                st.stop()
    return st.session_state.rag_system


# ============================================================================
# 侧边栏
# ============================================================================
def render_sidebar():
    """渲染侧边栏"""
    with st.sidebar:
        st.markdown("## 🍳 尝尝咸淡 RAG")
        st.caption("Agent 增强版食谱问答系统")
        st.divider()

        # ---- 系统状态 ----
        st.markdown("### 📊 系统状态")
        if st.session_state.system_initialized:
            stats = st.session_state.stats
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{stats.get('total_documents', 0)}</div>
                    <div class="metric-label">食谱文档</div>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{stats.get('total_chunks', 0)}</div>
                    <div class="metric-label">文本块</div>
                </div>
                """, unsafe_allow_html=True)

            categories = stats.get('categories', {})
            if categories:
                st.markdown("**菜品分类:**")
                cat_text = " | ".join([f"{k}({v})" for k, v in list(categories.items())[:6]])
                st.caption(cat_text)
        else:
            st.info("系统未初始化")

        st.divider()

        # ---- 模式设置 ----
        st.markdown("### ⚙️ 模式设置")

        st.session_state.use_agent_mode = st.toggle(
            "🤖 Agent 模式",
            value=st.session_state.use_agent_mode,
            help="开启后使用 ReAct Agent + 工具调用模式"
        )

        if st.session_state.use_agent_mode:
            st.markdown("""
            <div class="sidebar-card">
                <b>Agent 模式已开启</b><br>
                <small>• 自动调用营养查询/单位换算等工具<br>
                • 支持多步推理和计算<br>
                • 适合复杂问题（热量计算、食材替换等）</small>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="sidebar-card">
                <b>标准模式</b><br>
                <small>• Self-RAG 检索质量审查<br>
                • 答案忠实度反思<br>
                • 多轮对话上下文管理<br>
                • 适合普通菜品查询</small>
            </div>
            """, unsafe_allow_html=True)

        st.session_state.show_debug = st.toggle(
            "🔍 调试信息",
            value=st.session_state.show_debug,
            help="显示检索结果、评分等调试信息"
        )

        st.divider()

        # ---- 快捷功能 ----
        st.markdown("### 🚀 快捷功能")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ 清空对话", use_container_width=True):
                st.session_state.messages = []
                if st.session_state.rag_system:
                    st.session_state.rag_system.conversation_manager.clear()
                st.rerun()

        with col2:
            if st.button("🔄 重置系统", use_container_width=True):
                st.session_state.clear()
                st.cache_resource.clear()
                st.rerun()

        st.divider()

        # ---- 示例问题 ----
        st.markdown("### 💡 试试这些问题")
        examples = [
            ("宫保鸡丁怎么做？", False),
            ("推荐几个简单的素菜", False),
            ("红烧肉的热量是多少？", True),
            ("500g五花肉等于多少斤？", True),
            ("没有料酒用什么代替？", True),
            ("推荐一个简单的菜并告诉我做法", False),
        ]

        for q, need_agent in examples:
            agent_tag = " 🤖" if need_agent else ""
            if st.button(f"{q}{agent_tag}", key=f"ex_{q}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": q})
                st.session_state["_example_need_agent"] = need_agent
                st.rerun()

        st.divider()

        # ---- 工具列表 ----
        if st.session_state.system_initialized:
            st.markdown("### 🔧 可用工具")
            tools_info = [
                ("nutrition_lookup", "营养查询", "🥩"),
                ("unit_converter", "单位换算", "⚖️"),
                ("ingredient_substitute", "食材替换", "🔄"),
                ("calculator", "计算器", "🔢"),
            ]
            for name, desc, icon in tools_info:
                st.markdown(f"{icon} **{desc}** — `{name}`")

        st.divider()
        st.caption("基于 LangChain + FAISS + 智谱GLM-4-flash")


# ============================================================================
# 消息处理
# ============================================================================
def process_message(user_input: str, use_agent: bool = False):
    """处理用户消息"""
    rag = ensure_system()

    # 记录用户消息
    st.session_state.messages.append({"role": "user", "content": user_input})

    # 处理
    debug_info = {}
    start_time = time.time()

    try:
        # 用容器捕获过程信息
        import io
        from contextlib import redirect_stdout

        captured_output = io.StringIO()

        with redirect_stdout(captured_output):
            answer = rag.ask_question(
                user_input,
                stream=False,
                use_agent=use_agent
            )

        elapsed = time.time() - start_time

        # 解析捕获的输出作为调试信息
        process_log = captured_output.getvalue()
        debug_info = {
            "elapsed": f"{elapsed:.1f}s",
            "process_log": process_log,
            "mode": "Agent" if use_agent else "标准",
        }

        # 记录助手消息
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "debug": debug_info
        })

    except Exception as e:
        elapsed = time.time() - start_time
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"抱歉，处理时出错: {e}",
            "debug": {"elapsed": f"{elapsed:.1f}s", "error": str(e)}
        })


# ============================================================================
# 渲染消息
# ============================================================================
def render_message(msg: Dict):
    """渲染单条消息"""
    role = msg["role"]
    content = msg["content"]

    if role == "user":
        st.markdown(f"""
        <div style="display: flex; justify-content: flex-end; margin: 12px 0;">
            <div class="chat-user">{content}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        with st.chat_message("assistant", avatar="🍳"):
            st.markdown(content)

            # 调试信息
            if st.session_state.show_debug and "debug" in msg:
                debug = msg["debug"]
                with st.expander("🔍 调试信息", expanded=False):
                    st.markdown(f"**模式:** {debug.get('mode', '?')} | "
                               f"**耗时:** {debug.get('elapsed', '?')}")

                    process_log = debug.get("process_log", "")
                    if process_log:
                        st.code(process_log, language="text")

                    if "error" in debug:
                        st.error(debug["error"])


def render_chat_history():
    """渲染完整聊天历史"""
    for msg in st.session_state.messages:
        render_message(msg)


# ============================================================================
# 主界面
# ============================================================================
def main():
    """主界面"""

    # 侧边栏
    render_sidebar()

    # ---- 主区域标题 ----
    st.markdown("""
    <div style="text-align: center; padding: 10px 0 20px 0;">
        <h1 style="margin: 0; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                   -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
            🍳 尝尝咸淡
        </h1>
        <p style="color: #636e72; margin: 4px 0 0 0;">
            Agent 增强版 RAG 食谱问答系统
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ---- 功能标签 ----
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    tags = [
        ("Self-RAG", "🔍"),
        ("问题拆解", "🧩"),
        ("ReAct", "🤖"),
        ("Multi-Agent", "👥"),
        ("答案反思", "💭"),
        ("多轮对话", "💬"),
    ]
    for col, (tag, icon) in zip([col1, col2, col3, col4, col5, col6], tags):
        with col:
            st.markdown(f"""
            <div style="text-align: center; padding: 8px; background: #f8f9fa;
                        border-radius: 10px; margin: 2px;">
                <div style="font-size: 20px;">{icon}</div>
                <div style="font-size: 11px; color: #636e72;">{tag}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ---- 聊天区域 ----
    chat_container = st.container()
    with chat_container:
        render_chat_history()

    # ---- 处理示例点击 ----
    if "_example_need_agent" in st.session_state:
        need_agent = st.session_state.pop("_example_need_agent")
        # 最后一条用户消息已经在 messages 中，处理它
        last_user_msg = st.session_state.messages[-1]["content"]
        process_message(last_user_msg, use_agent=need_agent)
        st.rerun()

    # ---- 输入框 ----
    if st.session_state.pop("_clear_input", False):
        st.session_state.user_input = ""

    col_input, col_agent, col_send = st.columns([6, 1, 1])

    with col_input:
        user_input = st.text_input(
            "输入问题",
            placeholder="问我任何食谱问题... (如: 宫保鸡丁怎么做)",
            label_visibility="collapsed",
            key="user_input"
        )

    with col_agent:
        agent_btn = st.button("🤖 Agent", use_container_width=True,
                             help="使用 Agent 模式处理")

    with col_send:
        send_btn = st.button("发送 ➤", use_container_width=True, type="primary")

    # ---- 处理输入 ----
    if send_btn or agent_btn:
        if user_input.strip():
            use_agent = agent_btn or st.session_state.use_agent_mode
            process_message(user_input.strip(), use_agent=use_agent)
            st.session_state["_clear_input"] = True
            st.rerun()
        else:
            st.warning("请输入问题")

    # ---- 回车提交 ----
    if user_input and user_input.strip():
        # 检测是否是新输入（与最后一条用户消息不同）
        last_user = ""
        for msg in reversed(st.session_state.messages):
            if msg["role"] == "user":
                last_user = msg["content"]
                break
        # 不自动提交，需要点按钮
        pass

    # ---- 底部信息 ----
    st.divider()
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.caption("📚 数据来源: HowToCook 开源食谱")
    with col_b:
        st.caption("🧠 Embedding: BAAI/bge-small-zh-v1.5")
    with col_c:
        st.caption("💬 LLM: 智谱 GLM-4-flash")


if __name__ == "__main__":
    main()
