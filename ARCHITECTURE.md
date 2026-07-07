# 🍳 尝尝咸淡 RAG 系统 - 架构与流程图

## 一、项目总体架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                        用户交互层                                    │
│  ┌──────────────┐    ┌──────────────────────────────────────────┐   │
│  │  main.py     │    │  app.py (Streamlit Web UI)               │   │
│  │  命令行交互   │    │  聊天界面 / 侧边栏 / 调试信息             │   │
│  └──────┬───────┘    └──────────────┬───────────────────────────┘   │
│         │                           │                                │
│         └───────────┬───────────────┘                                │
│                     ▼                                                │
│         ┌───────────────────────┐                                    │
│         │  RecipeRAGSystem      │  ← 核心系统类 (main.py)            │
│         │  ask_question()       │                                    │
│         └───────────┬───────────┘                                    │
└─────────────────────┼───────────────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     6大优化能力层                                     │
│                                                                     │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐  │
│  │ ①Self-RAG│ │②Query   │ │③ReAct   │ │④Multi-  │ │⑤Answer  │  │
│  │ 检索质量  │ │Decompose│ │Agent    │ │Agent    │ │Reflection│  │
│  │ 自审查    │ │问题拆解  │ │工具推理  │ │多Agent  │ │答案反思   │  │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘  │
│                           ┌──────────┐  ┌──────────────┐             │
│                           │⑥Conversation│ ⑦LongTerm   │             │
│                           │ Manager  │  │ Memory      │             │
│                           │ 短期记忆  │  │ 长期记忆     │             │
│                           └──────────┘  └──────────────┘             │
└─────────────────────────┬───────────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     Agent 协作层 (rag_agents/)                       │
│                                                                     │
│  ┌───────────┐   ┌───────────┐   ┌───────────┐   ┌───────────┐     │
│  │  Planner  │──▶│ Retriever │──▶│   Tool    │──▶│ Generator │     │
│  │  规划Agent │   │ 检索Agent │   │  工具Agent│   │ 生成Agent │     │
│  └───────────┘   └───────────┘   └───────────┘   └─────┬─────┘     │
│                                                         │           │
│                       ┌─────────────────────────────────┘           │
│                       ▼                                              │
│                 ┌───────────┐                                        │
│                 │  Critic   │  ← 审查答案质量，不合格则退回重生成      │
│                 │ 审查Agent │                                        │
│                 └───────────┘                                        │
│                                                                     │
│           ┌──────────────────────────────┐                           │
│           │    AgentOrchestrator         │  ← 编排器，协调5个Agent    │
│           └──────────────────────────────┘                           │
└─────────────────────────┬───────────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     RAG 核心模块层 (rag_modules/)                     │
│                                                                     │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐         │
│  │DataPreparation │  │IndexConstruct  │  │RetrievalOptim  │         │
│  │ 数据准备       │  │ 索引构建       │  │ 检索优化       │         │
│  │ MD加载/分块    │  │ FAISS向量索引  │  │ 混合检索+RRF   │         │
│  └────────────────┘  └────────────────┘  └────────────────┘         │
│                                                                     │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐         │
│  │GenerationInteg │  │  SelfGrader    │  │QueryDecomposer │         │
│  │ 生成集成       │  │  检索质量评分   │  │ 问题拆解       │         │
│  │ GLM-4-flash    │  │  CRAGGrader    │  │AnswerSynth     │         │
│  └────────────────┘  └────────────────┘  └────────────────┘         │
│                                                                     │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐         │
│  │AnswerReflector │  │ConversationMgr │  │  ReActAgent    │         │
│  │ 答案反思       │  │ 短期记忆(5轮)  │  │ ReAct推理循环  │         │
│  └────────────────┘  └────────────────┘  └────────────────┘         │
│                                                                     │
│  ┌────────────────┐                                                  │
│  │ LongTermMemory │  ← 长期记忆 (FAISS持久化, 跨会话, 时间衰退)      │
│  │ 对话记忆+偏好  │    对话半衰期7天, 偏好半衰期35天                  │
│  └────────────────┘                                                  │
└─────────────────────────┬───────────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     工具层 (tools/)                                   │
│                                                                     │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐         │
│  │NutritionLookup │  │ UnitConverter  │  │IngredientSubst │         │
│  │ 营养/热量查询  │  │ 单位换算       │  │ 食材替换建议   │         │
│  └────────────────┘  └────────────────┘  └────────────────┘         │
│                           ┌────────────────┐                         │
│                           │  Calculator    │                         │
│                           │  数学计算器    │                         │
│                           └────────────────┘                         │
│                                                                     │
│                    ┌────────────────────┐                            │
│                    │   ToolRegistry     │  ← 工具注册中心            │
│                    └────────────────────┘                            │
└─────────────────────────┬───────────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     数据与存储层                                      │
│                                                                     │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐         │
│  │ data/C8/cook   │  │ vector_index/  │  │ memory_store/  │         │
│  │ Markdown食谱   │  │ FAISS食谱索引  │  │ FAISS记忆索引  │         │
│  │ (HowToCook)    │  │ index.faiss    │  │ index.faiss    │         │
│  │ 323篇          │  │ index.pkl      │  │ index.pkl      │         │
│  └────────────────┘  └────────────────┘  │ registry.json  │         │
│                                           └────────────────┘         │
│                                                                     │
│  ┌────────────────┐                                                  │
│  │  .env          │                                                  │
│  │  API密钥       │                                                  │
│  └────────────────┘                                                  │
│                                                                     │
│  技术栈: LangChain + FAISS + BM25 + HuggingFace(bge-small-zh)       │
│  LLM: 智谱GLM-4-flash    Embedding: BAAI/bge-small-zh-v1.5         │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 二、系统初始化流程

```
RecipeRAGSystem.__init__()
    │
    ├── 1. 加载配置 (RAGConfig)
    │       data_path, embedding_model, llm_model, top_k ...
    │
    ├── 2. 检查数据路径是否存在
    │
    └── 3. 检查 ZHIPUAI_API_KEY 环境变量

initialize_system()
    │
    ├── 1. DataPreparationModule(data_path)     ← 数据准备模块
    │
    ├── 2. IndexConstructionModule(model_name)  ← 索引构建模块
    │       └── 加载 HuggingFace Embedding 模型 (bge-small-zh)
    │
    ├── 3. GenerationIntegrationModule(llm)     ← 生成集成模块
    │       └── 初始化 ChatZhipuAI (GLM-4-flash)
    │
    └── 4. _init_agent_modules()                ← Agent模块初始化
            ├── SelfGrader(llm)                 ← 检索质量评分
            ├── CRAGGrader(llm)                 ← CRAG质量检查
            ├── QueryDecomposer(llm)            ← 问题拆解
            ├── AnswerSynthesizer(llm)          ← 答案合成
            ├── ConversationManager(llm)        ← 短期记忆(滑动窗口5轮)
            ├── LongTermMemory(llm, embeddings) ← 长期记忆(FAISS持久化)
            ├── AnswerReflector(llm)            ← 答案反思
            ├── AnswerQualityChecker(llm)       ← 答案质量检查
            ├── ToolRegistry + 注册4个工具      ← 工具注册
            │   ├── NutritionLookupTool
            │   ├── UnitConverterTool
            │   ├── IngredientSubstituteTool
            │   └── CalculatorTool
            ├── ReActAgent(llm, tools)          ← ReAct Agent
            └── AgentOrchestrator(llm, tools)   ← Multi-Agent编排器

build_knowledge_base()
    │
    ├── 1. 尝试加载已有 FAISS 索引
    │       └── vector_index/index.faiss + index.pkl
    │
    ├── 2. 若无索引:
    │       ├── data_module.load_documents()    ← 加载Markdown食谱
    │       ├── data_module.chunk_documents()   ← Markdown结构感知分块
    │       └── index_module.build_vector_index(chunks) ← 构建FAISS索引
    │           └── save_index()                ← 保存到磁盘
    │
    ├── 3. 初始化 RetrievalOptimizationModule(vectorstore, chunks)
    │       ├── 设置向量检索器 (FAISS)
    │       └── 设置 BM25 检索器
    │
    └── 4. 更新 AgentOrchestrator 的检索模块
```

---

## 三、核心问答流程 (ask_question)

这是最重要的流程图，展示一个问题从输入到回答的完整路径：

```
用户输入问题
    │
    ▼
┌─────────────────────────────┐
│ ⑥ 短期记忆 - 指代消解        │  "那个菜怎么做" → "宫保鸡丁怎么做"
│ ConversationManager          │
│ .resolve_reference()         │
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│ ⑦ 长期记忆 - 检索相关记忆    │  跨会话对话 + 用户偏好
│ LongTermMemory               │  → memory_context 注入后续流程
│ .get_memory_context()        │
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│ ② Query Decomposition       │  判断是否为复合问题
│ QueryDecomposer.analyze()    │
└──────────────┬──────────────┘
               │
        ┌──────┴──────┐
        ▼             ▼
   单一问题       复合问题 (needs_decomposition=true)
        │             │
        │             ▼
        │     ┌───────────────────┐
        │     │ 对每个子问题:      │
        │     │  ├── hybrid_search │
        │     │  ├── get_parent_doc│
        │     │  └── generate answer│
        │     └─────────┬─────────┘
        │               ▼
        │     ┌───────────────────┐
        │     │ AnswerSynthesizer │  合成最终答案
        │     │ .synthesize()     │
        │     └─────────┬─────────┘
        │               │
        │               ▼
        │            返回答案
        │
        ▼
┌─────────────────────────────┐
│ 查询路由 (query_router)      │
│ 判断类型:                    │
│  list / detail / general     │
└──────────────┬──────────────┘
               │
    ┌──────────┼──────────┐
    ▼          ▼          ▼
  list      detail     general
    │          │          │
    │          ▼          ▼
    │    ┌──────────────────┐
    │    │ 查询重写 (rewrite)│  模糊查询 → 更精确的查询
    │    └────────┬─────────┘
    │             │
    └──────┬──────┘
           ▼
┌─────────────────────────────────────────────────────────────┐
│                    路由到处理模式                              │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │ ReAct模式   │  │ Multi-Agent │  │ 增强标准流程          │  │
│  │             │  │ 模式        │  │ (默认)               │  │
│  │ route=react │  │ use_agent   │  │                     │  │
│  │ 或 user     │  │ =True       │  │                     │  │
│  │ 指定agent   │  │             │  │                     │  │
│  └──────┬──────┘  └──────┬──────┘  └──────────┬──────────┘  │
│         │                │                     │             │
└─────────┼────────────────┼─────────────────────┼─────────────┘
          │                │                     │
          ▼                ▼                     ▼
   ┌─────────────┐  ┌─────────────┐     ┌──────────────────┐
   │ 见流程四     │  │ 见流程五     │     │ 见流程六          │
   │ ReAct Agent │  │ Multi-Agent │     │ 增强标准流程      │
   └─────────────┘  └─────────────┘     └──────────────────┘
```

---

## 四、ReAct Agent 流程 (流程四)

```
_run_react_agent(question)
    │
    ├── 1. conversation_manager.get_context_string() ← 短期记忆
    ├── 2. long_term_memory.get_memory_context()     ← 长期记忆(跨会话)
    ├── 3. planner.plan(question, chat_history)       ← Planner先分析问题
    │       └── 判断 needs_retrieval:
    │           ├── true  → 检索食谱 → run_with_context()
    │           └── false → 跳过检索 → run() (纯工具问题)
    │
    └── 4. react_agent.run / run_with_context(question, docs, history)
            │
            ▼
    ┌───────────────────────────────────────────────────┐
    │          ReAct 循环 (最多 max_steps=6 步)          │
    │                                                   │
    │   ┌───────────────────────────────────────────┐   │
    │   │  预注入: 检索到的文档作为初始 Observation    │   │
    │   └──────────────────┬────────────────────────┘   │
    │                      ▼                            │
    │   ┌──────────────────────────────────────────┐    │
    │   │  LLM 生成 Thought / Action / Final Answer │    │
    │   └──────────────────┬───────────────────────┘    │
    │                      │                            │
    │              ┌───────┴───────┐                    │
    │              ▼               ▼                    │
    │         Final Answer    Action + Action Input     │
    │              │               │                    │
    │              │               ▼                    │
    │              │     ┌──────────────────┐           │
    │              │     │ 执行工具 tool.run()│          │
    │              │     └────────┬─────────┘           │
    │              │              ▼                     │
    │              │     Observation (工具返回结果)       │
    │              │              │                     │
    │              │              └──▶ 继续循环 ──▶     │
    │              ▼                                   │
    │         返回 AgentResult                         │
    │         (answer, steps, tools_used)              │
    └───────────────────────────────────────────────────┘

    Thought示例: "用户问热量，我需要查询营养信息"
    Action:       nutrition_lookup
    Action Input: "宫保鸡丁 热量"
    Observation:  "宫保鸡丁每100g约180大卡..."
    Final Answer: "宫保鸡丁每100g约180大卡，主要热量来自..."
```

---

## 五、Multi-Agent 协作流程 (流程五)

```
_run_multi_agent(question)
    │
    └── agent_orchestrator.run(question, history, filters, top_k)
            │
            ▼
    ┌───────────────────────────────────────────────────────────────┐
    │                   AgentOrchestrator 编排流程                    │
    │                                                               │
    │  Step 1: Planner Agent (规划)                                  │
    │  ┌─────────────────────────────────────────────────────────┐  │
    │  │ 分析问题 → 制定执行计划                                    │  │
    │  │ 输出: ExecutionPlan                                       │  │
    │  │  - query_type: simple_qa / tool_required / multi_step    │  │
    │  │  - complexity: 0.0 ~ 1.0                                  │  │
    │  │  - needs_tools: true/false                                │  │
    │  │  - needs_retrieval: true/false  ← 是否需要检索食谱        │  │
    │  │  - steps: [retriever → tool → generator → critic]        │  │
    │  └─────────────────────────┬───────────────────────────────┘  │
    │                            ▼                                  │
    │  Step 2: Retriever Agent (条件化检索)                          │
    │  ┌─────────────────────────────────────────────────────────┐  │
    │  │ plan.needs_retrieval?                                    │  │
    │  │  - true  → 执行检索策略:                                  │  │
    │  │      有 filters → metadata_filtered_search               │  │
    │  │      默认 → hybrid_search (向量+BM25+RRF)                │  │
    │  │      质量低 → 扩大检索范围                                │  │
    │  │  - false → 跳过检索 (纯工具问题)                          │  │
    │  │ 输出: RetrievalResult (docs, strategy, scores)           │  │
    │  └─────────────────────────┬───────────────────────────────┘  │
    │                            ▼                                  │
    │  Step 3: Tool Agent (工具调用, 如果 plan.needs_tools)          │
    │  ┌─────────────────────────────────────────────────────────┐  │
    │  │ LLM判断是否需要工具 → 选择工具 → 执行                      │  │
    │  │ 可用工具: nutrition / unit_converter / substitute / calc  │  │
    │  │ 输出: ToolCallResult 或 None                              │  │
    │  └─────────────────────────┬───────────────────────────────┘  │
    │                            ▼                                  │
    │  Step 4: Generator Agent (生成)                                │
    │  ┌─────────────────────────────────────────────────────────┐  │
    │  │ 根据 answer_type 选择 prompt:                            │  │
    │  │  - basic → 基础问答                                      │  │
    │  │  - step_by_step → 分步骤指导                             │  │
    │  │  - with_tools → 工具增强回答                             │  │
    │  │ 输出: GenerationResult (answer, sources)                 │  │
    │  └─────────────────────────┬───────────────────────────────┘  │
    │                            ▼                                  │
    │  Step 5: Critic Agent (审查) ──────────────────────────┐      │
    │  ┌─────────────────────────────────────────────────┐   │      │
    │  │ 三维评分:                                        │   │      │
    │  │  - faithfulness (忠实度) 0-10                     │   │      │
    │  │  - completeness (完整性) 0-10                     │   │      │
    │  │  - accuracy (准确性) 0-10                         │   │      │
    │  │                                                  │   │      │
    │  │ overall >= 0.7 → approved ✓                      │   │      │
    │  │ overall < 0.7  → rejected ✗                      │   │      │
    │  └──────────────────────┬──────────────────────────┘   │      │
    │                         │                               │      │
    │                  ┌──────┴──────┐                        │      │
    │                  ▼             ▼                        │      │
    │              approved      rejected                    │      │
    │                  │             │                        │      │
    │                  │             ▼                        │      │
    │                  │   ┌─────────────────────┐            │      │
    │                  │   │ Generator.generate   │◀──────────┘      │
    │                  │   │ _with_feedback()     │  反馈后重新生成   │
    │                  │   │ (最多2次修订)         │                  │
    │                  │   └─────────┬───────────┘                  │
    │                  │             │                               │
    │                  ▼             ▼                               │
    │              返回 AgentState (final_answer, execution_log)     │
    └───────────────────────────────────────────────────────────────┘
```

---

## 六、增强标准流程 (流程六 - 默认流程)

```
_run_enhanced_pipeline(query, rewritten_query, route_type, filters)
    │
    ▼
┌───────────────────────────────────────────────────────────┐
│ Step 1: 检索 + Self-RAG 质量审查                            │
│                                                           │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ 有 filters?                                         │  │
│  │  ├── Yes → metadata_filtered_search(query, filters) │  │
│  │  └── No  → hybrid_search(query)                     │  │
│  │         向量检索 + BM25检索 → RRF重排                 │  │
│  └──────────────────────┬──────────────────────────────┘  │
│                         ▼                                  │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ ① Self-RAG: SelfGrader.evaluate_and_decide()        │  │
│  │  评估检索质量 overall_score                          │  │
│  │                                                     │  │
│  │  ┌─────────────────┐    ┌─────────────────────┐     │  │
│  │  │ 质量通过(>=0.7)  │    │ 质量不通过(<0.7)     │     │  │
│  │  │ 继续 ↓           │    │ 用 rewrite_suggestion│     │  │
│  │  │                  │    │ 重新检索             │     │  │
│  │  │                  │    │ 二次检查             │     │  │
│  │  └──────────────────┘    └─────────────────────┘     │  │
│  └──────────────────────┬──────────────────────────────┘  │
│                         ▼                                  │
│ Step 2: 获取完整父文档                                      │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ data_module.get_parent_documents(child_chunks)       │  │
│  │ 子块 → 父文档 (按相关性排序去重)                       │  │
│  └──────────────────────┬──────────────────────────────┘  │
│                         ▼                                  │
│ Step 3: 生成答案                                            │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ 根据 route_type 选择生成方式:                         │  │
│  │  - list   → generate_list_answer()    列表推荐       │  │
│  │  - detail → generate_step_by_step()   分步指导       │  │
│  │  - general→ generate_basic_answer()   基础回答       │  │
│  └──────────────────────┬──────────────────────────────┘  │
│                         ▼                                  │
│ Step 4: ⑤ 答案反思                                         │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ AnswerReflector.reflect_and_refine()                 │  │
│  │  - 评估忠实度 faithfulness_score                     │  │
│  │  - 不合格 → refine 精炼答案                          │  │
│  └──────────────────────┬──────────────────────────────┘  │
│                         ▼                                  │
│ Step 5: 记录对话轮次 (短期 + 长期)                          │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ ConversationManager.add_turn()  ← 短期记忆(内存)     │  │
│  │ LongTermMemory.save_conversation() ← 长期记忆(磁盘)  │  │
│  │ LongTermMemory.extract_and_save_preferences()        │  │
│  │   └── LLM自动提取用户偏好并持久化                     │  │
│  └──────────────────────┬──────────────────────────────┘  │
│                         ▼                                  │
│                     返回最终答案                             │
└───────────────────────────────────────────────────────────┘
```

---

## 七、数据处理流程

```
原始数据 (data/C8/cook/*.md)
    │
    ▼
┌───────────────────────────────────────────────────────┐
│ DataPreparationModule                                 │
│                                                       │
│  load_documents()                                     │
│  ├── 遍历所有 .md 文件                                │
│  ├── 读取 Markdown 内容                               │
│  ├── 生成 parent_id (基于相对路径的MD5)                │
│  └── _enhance_metadata()                              │
│      ├── category: 从路径提取 (荤菜/素菜/汤品/...)     │
│      ├── dish_name: 从文件名提取                       │
│      └── difficulty: 从星级符号提取 (★~★★★★★)         │
│                                                       │
│  chunk_documents()                                    │
│  ├── MarkdownHeaderTextSplitter                       │
│  │   ├── #   → 主标题 (菜品名称)                       │
│  │   ├── ##  → 二级标题 (必备原料/操作)                │
│  │   └── ### → 三级标题 (简易/复杂版本)                │
│  ├── 为每个 chunk 生成 chunk_id (UUID)                 │
│  ├── 建立 parent_child_map (子块ID → 父文档ID)        │
│  └── 标记 doc_type: parent / child                    │
└───────────────────────────────────────────────────────┘
    │
    ▼
┌───────────────────────────────────────────────────────┐
│ IndexConstructionModule                               │
│                                                       │
│  build_vector_index(chunks)                           │
│  ├── Embedding: BAAI/bge-small-zh-v1.5                │
│  ├── FAISS.from_documents(chunks, embeddings)         │
│  └── save_index() → vector_index/                     │
│      ├── index.faiss                                  │
│      └── index.pkl                                    │
└───────────────────────────────────────────────────────┘
```

---

## 八、检索流程

```
用户查询
    │
    ▼
┌───────────────────────────────────────────────────────┐
│ RetrievalOptimizationModule                           │
│                                                       │
│  hybrid_search(query, top_k)                          │
│  ├── 向量检索: FAISS similarity_search                 │
│  ├── BM25检索: BM25Retriever.invoke                   │
│  └── RRF重排:                                          │
│      score(doc) = Σ 1/(k + rank_i + 1)                │
│      按 score 降序排列 → 取 top_k                      │
│                                                       │
│  metadata_filtered_search(query, filters, top_k)      │
│  ├── 先 hybrid_search(query, top_k * 3)               │
│  └── 按 metadata 过滤 (category, difficulty ...)      │
└───────────────────────────────────────────────────────┘
```

---

## 九、Streamlit Web UI 架构 (app.py)

```
┌───────────────────────────────────────────────────────────────┐
│ Streamlit App                                                  │
│                                                               │
│  ┌─────────────────────┐  ┌─────────────────────────────────┐ │
│  │ 侧边栏 (Sidebar)    │  │ 主区域 (Main)                    │ │
│  │                     │  │                                 │ │
│  │ 📊 系统状态         │  │  🍳 尝尝咸淡 标题               │ │
│  │  - 文档数/文本块数   │  │  功能标签: Self-RAG/问题拆解/    │ │
│  │  - 菜品分类          │  │    ReAct/Multi-Agent/反思/对话   │ │
│  │                     │  │                                 │ │
│  │ ⚙️ 模式设置         │  │  💬 聊天区域                    │ │
│  │  - Agent模式开关     │  │  - 用户消息 (右侧气泡)          │ │
│  │  - 调试信息开关      │  │  - 助手回复 (左侧气泡)          │ │
│  │                     │  │  - 调试信息 (可展开)             │ │
│  │ 🚀 快捷功能         │  │                                 │ │
│  │  - 清空对话          │  │  📝 输入区域                    │ │
│  │  - 重置系统          │  │  [输入框] [🤖Agent] [发送➤]     │ │
│  │                     │  │                                 │ │
│  │ 💡 示例问题         │  │  底部: 数据来源/模型信息         │ │
│  │  - 宫保鸡丁怎么做    │  │                                 │ │
│  │  - 红烧肉的热量      │  │                                 │ │
│  │  - ...              │  │                                 │ │
│  │                     │  │                                 │ │
│  │ 🔧 可用工具列表      │  │                                 │ │
│  └─────────────────────┘  └─────────────────────────────────┘ │
│                                                               │
│  @st.cache_resource 缓存 RAG 系统实例                          │
│  process_message() → rag.ask_question() → 记录到 session_state │
└───────────────────────────────────────────────────────────────┘
```

---

## 十、关键数据流总结

```
┌─────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│  用户    │───▶│ 问题理解  │───▶│  检索    │───▶│  生成    │───▶ 回答
│  问题    │    │          │    │          │    │          │
└─────────┘    └──────────┘    └──────────┘    └──────────┘
                 │               │               │
                 ├── 指代消解     ├── 向量检索     ├── 基础生成
                 ├── 路由判断     ├── BM25检索     ├── 分步指导
                 ├── 查询重写     ├── RRF重排      ├── 列表推荐
                 ├── 问题拆解     ├── 元数据过滤   ├── 工具增强
                 └── 复杂度评估   └── 质量审查     └── 答案反思
                                   (Self-RAG)      (Reflection)

                  ◀─────── Critic 审查不合格则退回重生成 ──────▶
```

---

## 十一、记忆系统架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                        记忆系统                                      │
│                                                                     │
│  ┌─────────────────────────┐    ┌──────────────────────────────┐    │
│  │  短期记忆                │    │  长期记忆 (带时间衰退)        │    │
│  │  ConversationManager    │    │  LongTermMemory              │    │
│  │                         │    │                              │    │
│  │  存储: 内存 List[]      │    │  存储: FAISS 向量库 (磁盘)    │    │
│  │  容量: 最多 5 轮        │    │  容量: 无限 (自动清理过期)    │    │
│  │  生命周期: 当前会话      │    │  生命周期: 跨会话, 按衰退衰减 │    │
│  │  用途:                  │    │  用途:                        │    │
│  │   - 指代消解            │    │   - 跨会话对话回忆            │    │
│  │   - 过滤条件继承        │    │   - 用户偏好记忆              │    │
│  │   - 上下文注入          │    │   - 个性化推荐               │    │
│  └────────────┬────────────┘    └──────────────┬───────────────┘    │
│               │                                │                    │
│               ▼                                ▼                    │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                    时间衰退策略                               │   │
│  │                                                             │   │
│  │  衰退公式: freshness = e^(-λ × age_days)                    │   │
│  │                                                             │   │
│  │  ┌──────────────┬──────────┬──────────┬──────────────────┐  │   │
│  │  │ 记忆类型      │ λ        │ 半衰期   │ 过期(清除)阈值   │  │   │
│  │  ├──────────────┼──────────┼──────────┼──────────────────┤  │   │
│  │  │ conversation │ 0.10     │ ~7天     │ freshness<0.05   │  │   │
│  │  │              │          │          │ (~30天过期)       │  │   │
│  │  │ preference   │ 0.02     │ ~35天    │ freshness<0.10   │  │   │
│  │  │              │          │          │ (~115天过期)      │  │   │
│  │  └──────────────┴──────────┴──────────┴──────────────────┘  │   │
│  │                                                             │   │
│  │  检索加权: final_score = α×similarity + (1-α)×freshness     │   │
│  │           α = 0.7 (相似度权重)                               │   │
│  │                                                             │   │
│  │  自动清理: 系统启动时 cleanup_expired()                      │   │
│  │           freshness < 阈值 → 从 FAISS 索引永久删除           │   │
│  │                                                             │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                     │
│  问答流程中的记忆使用:                                                │
│                                                                     │
│  ask_question("推荐一个菜")                                          │
│      │                                                              │
│      ├── ① 短期: resolve_reference() → 指代消解                     │
│      ├── ② 长期: get_memory_context() → 衰退加权检索                │
│      │     → "用户偏好: 不吃辣" (freshness=0.92, 新鲜)              │
│      │     → "上次聊过宫保鸡丁做法" (freshness=0.35, 衰减中)        │
│      │                                                              │
│      ├── ③ memory_context 注入到 Planner/ReAct/Generator            │
│      ├── ④ 处理问题，生成答案                                       │
│      │                                                              │
│      └── ⑤ 记录:                                                    │
│          ├── 短期: add_turn()                                       │
│          ├── 长期: save_conversation() (带 timestamp)               │
│          └── 长期: extract_and_save_preferences()                   │
│                                                                     │
│  长期记忆存储结构:                                                    │
│  ./memory_store/                                                    │
│    ├── index.faiss          ← FAISS 向量索引                        │
│    ├── index.pkl            ← 元数据                                │
│    └── memory_registry.json ← 元数据注册表 (支持遍历/清理)          │
│                                                                     │
│  记忆类型:                                                           │
│    conversation: "用户问: ... / 系统答: ..."  (衰退快)              │
│    preference:   "用户偏好: 不吃辣"            (衰退慢)              │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 十二、文件依赖关系

```
main.py (RecipeRAGSystem)
 ├── config.py (RAGConfig, DEFAULT_CONFIG)
 ├── rag_modules/
 │   ├── data_preparation.py    (DataPreparationModule)
 │   ├── index_construction.py  (IndexConstructionModule)
 │   ├── retrieval_optimization.py (RetrievalOptimizationModule)
 │   ├── generation_integration.py (GenerationIntegrationModule)
 │   ├── self_grader.py         (SelfGrader, CRAGGrader)
 │   ├── query_decomposer.py    (QueryDecomposer, AnswerSynthesizer)
 │   ├── conversation_manager.py(ConversationManager, ConversationTurn)
 │   ├── answer_reflector.py    (AnswerReflector, AnswerQualityChecker)
 │   ├── react_agent.py         (ReActAgent)
 │   └── long_term_memory.py    (LongTermMemory)
 ├── rag_agents/
 │   ├── agent_orchestrator.py  (AgentOrchestrator, AgentState)
 │   ├── planner.py             (PlannerAgent, ExecutionPlan)
 │   ├── retriever_agent.py     (RetrieverAgent, RetrievalResult)
 │   ├── tool_agent.py          (ToolAgent, ToolCallResult)
 │   ├── generator_agent.py     (GeneratorAgent, GenerationResult)
 │   └── critic_agent.py        (CriticAgent, CriticVerdict)
 └── tools/
     ├── tool_registry.py       (Tool, ToolRegistry)
     ├── nutrition_tool.py      (NutritionLookupTool)
     ├── unit_converter.py      (UnitConverterTool)
     ├── ingredient_substitute.py (IngredientSubstituteTool)
     └── calculator.py          (CalculatorTool)

app.py (Streamlit UI)
 └── main.py (RecipeRAGSystem)
```
