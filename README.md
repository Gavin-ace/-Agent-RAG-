# 🍳 尝尝咸淡 — Agent 增强的菜品做法 RAG 系统

> "尝尝咸淡"——一句接地气的中国话，意思是你来试试、品品味道。本项目是一个基于 **RAG（检索增强生成）** 和 **多 Agent 协作** 的智能菜谱问答系统，让你用自然语言就能问出想要的菜品做法。

基于 [HowToCook](https://github.com/Anduin2017/HowToCook) 开源菜谱数据集（323 道菜，9 大分类），系统能回答诸如"宫保鸡丁怎么做？""推荐几道素菜""500克猪肉是几斤？"等问题，并提供营养查询、单位换算、食材替代等实用工具。

---

## ✨ 核心特性

### 🔍 混合检索 + RRF 融合
- **FAISS 向量检索**（语义相似）+ **BM25 稀疏检索**（关键词匹配）
- **倒数排序融合（RRF）** 合并两路结果，兼顾语义理解和精确匹配
- 支持按分类、难度等元数据过滤

### 📄 父子文档模型
- 按 Markdown 标题层级（`#` / `##` / `###`）切分文档
- 小块（child chunks）用于精确检索匹配，完整父文档送入 LLM 生成回答

### 🤖 多 Agent 协作流水线
5 个专业 Agent 由 `AgentOrchestrator` 统一调度：

| Agent | 职责 |
|-------|------|
| **PlannerAgent** | 分析查询复杂度，制定执行计划 |
| **RetrieverAgent** | 执行检索并进行质量检查 |
| **ToolAgent** | 决定是否调用工具及调用哪个工具 |
| **GeneratorAgent** | 基于 4 种提示模板生成回答 |
| **CriticAgent** | 从忠实性、完整性、准确性 3 个维度评审回答 |

### 🔧 ReAct Agent 工具调用
实现 **思考 → 行动 → 观察** 循环（最多 6 步），可调用 4 个工具：
- 🥗 **营养查询** — 30+ 种食材的每百克营养数据
- ⚖️ **单位换算** — 克、斤、两、公斤、毫升、杯等互转
- 🔄 **食材替代** — 15+ 种常见食材的替代建议
- 🔢 **安全计算器** — 正则白名单，无 eval()

### 🧠 长期记忆 + 时间衰减
- FAISS 支持的跨会话持久化记忆
- 对话记忆（半衰期 ~7 天）和用户偏好记忆（半衰期 ~35 天）
- 检索评分：`final_score = 0.7 × similarity + 0.3 × freshness`

### 💬 多轮对话管理
- 滑动窗口短期记忆（最近 5 轮）
- 指代消解：自动解析"它""那个"等代词
- 筛选继承：自动继承上一轮的分类/难度筛选条件

### 📊 Self-RAG 质量评分 + 回答反思
- 检索后对文档进行相关性评分，质量不足时自动重试
- 生成后逐条验证回答中的声明，忠实性不足时重新生成

### 🌐 多 LLM 提供商支持
自动检测环境变量，支持以下大模型：
- **智谱 AI**（GLM-4-flash，默认）
- **OpenAI**（GPT 系列）
- **DeepSeek**
- **Moonshot**（Kimi）
- **通义千问**（Qwen）
- **MiMo**（小米）

---

## 📁 项目结构

```
C8/
├── main.py                        # CLI 主入口
├── app.py                         # Streamlit Web UI
├── config.py                      # 全局配置（RAGConfig）
├── requirements.txt               # Python 依赖
├── eval_rag.py                    # 离线评估脚本
├── eval_metrics.py                # 评估指标计算
├── eval_testset.json              # 40 条测试用例
│
├── rag_modules/                   # 核心 RAG 模块
│   ├── data_preparation.py        # 文档加载与 Markdown 切分
│   ├── index_construction.py      # FAISS 向量索引构建
│   ├── retrieval_optimization.py  # 混合检索 + RRF
│   ├── generation_integration.py  # LLM 生成与查询路由
│   ├── self_grader.py             # Self-RAG 质量评分
│   ├── query_decomposer.py        # 复杂查询分解
│   ├── answer_reflector.py        # 回答反思与修正
│   ├── conversation_manager.py    # 多轮对话管理
│   ├── react_agent.py             # ReAct Agent 循环
│   ├── long_term_memory.py        # 长期记忆（时间衰减）
│   └── llm_factory.py             # 多提供商 LLM 工厂
│
├── rag_agents/                    # 多 Agent 编排
│   ├── agent_orchestrator.py      # Agent 调度器
│   ├── planner.py                 # 规划 Agent
│   ├── retriever_agent.py         # 检索 Agent
│   ├── tool_agent.py              # 工具 Agent
│   ├── generator_agent.py         # 生成 Agent
│   └── critic_agent.py            # 评审 Agent
│
├── tools/                         # 工具系统
│   ├── nutrition_tool.py          # 营养查询
│   ├── unit_converter.py          # 单位换算
│   ├── ingredient_substitute.py   # 食材替代
│   └── calculator.py              # 安全计算器
│
├── vector_index/                  # 预构建的 FAISS 索引
└── memory_store/                  # 持久化长期记忆
```

---

## 🚀 快速开始

### 1. 环境要求

- Python 3.9+
- 至少一个 LLM API Key（推荐智谱 AI）

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置 API Key

在项目根目录创建 `.env` 文件，填入至少一个 API Key：

```env
# 推荐使用智谱 AI（默认）
ZHIPUAI_API_KEY=your_zhipuai_key_here

# 或者使用其他提供商
OPENAI_API_KEY=your_openai_key_here
DEEPSEEK_API_KEY=your_deepseek_key_here
MOONSHOT_API_KEY=your_moonshot_key_here
DASHSCOPE_API_KEY=your_qwen_key_here
MIMO_API_KEY=your_mimo_key_here
```

### 4. 准备菜谱数据

将菜谱 Markdown 文件放入 `../../data/C8/cook/` 目录（相对于项目根目录），按分类组织为子目录。也可使用项目中预构建的 FAISS 索引。

### 5. 运行

**命令行模式：**
```bash
python main.py
```
输入问题即可获得回答，输入 `agent` 切换 Agent 模式，输入 `quit` 退出。

**Web UI 模式：**
```bash
streamlit run app.py
```
启动 Streamlit 界面，支持气泡对话、模式切换、示例问题等功能。

---

## 📊 评估系统

项目内置完整的评估体系，包含 **40 条测试用例**，覆盖 6 大场景：

| 场景 | 示例 |
|------|------|
| 简单查询 | "宫保鸡丁怎么做？" |
| 分类推荐 | "推荐几道家常菜" |
| 多意图 | "红烧肉的做法和热量" |
| 模糊查询 | "来道清淡的汤" |
| 工具调用 | "500克是几斤？" |
| 边界情况 | "如何造火箭？" |

**三级评估指标：**

- **检索质量**：Hit Rate、MRR、NDCG、Precision、Recall
- **生成质量**：忠实性、回答相关性、完整性、准确性、实用性
- **端到端**：菜品准确率、组件覆盖率、响应延迟

```bash
python eval_rag.py                        # 完整评估
python eval_rag.py --metrics retrieval    # 仅检索指标
python eval_rag.py --category simple_lookup  # 单一场景
python eval_rag.py --compare base.json curr.json  # 对比两次报告
```

支持 [LangSmith](https://smith.langchain.com/) 集成，用于在线追踪和评估。

---

## 🛠️ 技术栈

| 组件 | 技术 |
|------|------|
| LLM 框架 | LangChain 0.3 |
| 向量检索 | FAISS (CPU) |
| 稀疏检索 | rank_bm25 |
| Embedding | BAAI/bge-small-zh-v1.5 |
| 前端界面 | Streamlit |
| 可观测性 | LangSmith |
| 文档解析 | Unstructured + Markdown |

---

## 📖 更多文档

- [技术文档](PROJECT_DOC.md) — 详细的系统设计与实现说明
- [架构设计](ARCHITECTURE.md) — 系统架构图与数据流
- [执行追踪示例](DETAILED_TRACE.md) — 完整的查询处理链路
- [长期记忆衰减策略](LONG_TERM_MEMORY_DECAY.md) — 记忆管理机制
- [重启恢复指南](RESUME_GUIDE.md) — 系统状态恢复说明

---

## 📄 开源协议

本项目菜谱数据来源于 [HowToCook](https://github.com/Anduin2017/HowToCook) 开源项目。

---

## 🙏 致谢

- [HowToCook](https://github.com/Anduin2017/HowToCook) — 提供菜谱数据集
- [LangChain](https://github.com/langchain-ai/langchain) — LLM 应用开发框架
- [FAISS](https://github.com/facebookresearch/faiss) — 高效向量检索
- [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) — 中文 Embedding 模型
