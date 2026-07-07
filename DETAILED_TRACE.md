# 🍳 尝尝咸淡 RAG 系统 - 详细步骤与数据流追踪

> 本文档用 3 个具体问题作为例子，追踪从用户输入到最终回答的**每一步数据流向**。
> 每一步标注了：调用的函数、所在文件:行号、输入数据、输出数据、LLM调用次数。

---

## 📌 目录

- [例子A: 标准流程 - "宫保鸡丁怎么做"](#例子a-标准流程)
- [例子B: ReAct Agent - "红烧肉的热量是多少"](#例子b-react-agent-流程)
- [例子C: 复合问题 - "推荐一个简单的菜并告诉我做法"](#例子c-复合问题流程)
- [附录: 各模块内部细节](#附录各模块内部细节)

---

# 例子A: 标准流程

**用户输入:** `"宫保鸡丁怎么做"`

这是最常见的情况，走**增强标准流程**（默认路径）。

---

## Step 0: 系统启动与初始化（一次性）

```
main.py:565  main()
    │
    ▼
main.py:568  RecipeRAGSystem(enable_agents=True)
    │  创建系统实例，检查:
    │  ├── data_path = "../../data/C8/cook"  是否存在
    │  └── ZHIPUAI_API_KEY  环境变量是否设置
    │
    ▼
main.py:515  run_interactive()
    │
    ▼
main.py:89   initialize_system()
    │
    ├── main.py:95   DataPreparationModule(data_path)
    │   └── 仅记录路径，不加载数据
    │
    ├── main.py:99   IndexConstructionModule(model_name="BAAI/bge-small-zh-v1.5")
    │   └── index_construction.py:36  HuggingFaceEmbeddings(model_name)
    │       └── 下载/加载本地 Embedding 模型 (约90MB)
    │       └── 输出: self.embeddings (可用于向量化的模型)
    │
    ├── main.py:106  GenerationIntegrationModule(model_name="glm-4-flash")
    │   └── generation_integration.py:45  ChatZhipuAI(api_key, model, temperature=0.1)
    │       └── 创建 LLM 客户端 (不立即调用)
    │       └── 输出: self.llm (ChatZhipuAI 实例)
    │
    └── main.py:114  _init_agent_modules()
        │
        ├── SelfGrader(llm, max_retries=2)
        │   └── 创建3个 PromptTemplate (grading/rewrite/batch)
        │
        ├── CRAGGrader(llm, faithfulness_threshold=0.7)
        │   └── 创建2个 PromptTemplate (claim_extract/fact_check)
        │
        ├── QueryDecomposer(llm)
        │   └── 创建 analysis_prompt
        │
        ├── AnswerSynthesizer(llm)
        │   └── 创建 synthesize_prompt
        │
        ├── ConversationManager(llm, max_history=5)
        │   └── 创建 _resolve_prompt
        │   └── 初始化 history = []
        │
        ├── LongTermMemory(llm, embeddings, save_path="./memory_store")
        │   └── 加载 FAISS 向量库 + memory_registry.json
        │   └── 启动时自动 cleanup_expired():
        │       ├── 对话记忆: freshness < 0.05 → 删除 (~30天过期)
        │       └── 偏好记忆: freshness < 0.10 → 删除 (~115天过期)
        │   └── 创建 preference_extract_prompt (偏好提取)
        │   └── 输出: self.long_term_memory
        │
        ├── AnswerReflector(llm, faithfulness_threshold=0.7, max_retries=2)
        │   └── 创建3个 PromptTemplate (extract/verify/refine)
        │
        ├── AnswerQualityChecker(llm)
        │   └── 创建 quality_prompt
        │
        ├── ToolRegistry() + 注册4个工具
        │   ├── NutritionLookupTool.create()    → name="nutrition_lookup"
        │   ├── UnitConverterTool.create()      → name="unit_converter"
        │   ├── IngredientSubstituteTool.create()→ name="ingredient_substitute"
        │   └── CalculatorTool.create()         → name="calculator"
        │   └── 输出: self.tool_registry (内含4个Tool对象)
        │
        ├── ReActAgent(llm, tool_registry, max_steps=6)
        │   └── 创建 react_prompt
        │
        └── AgentOrchestrator(llm, retrieval_module=None, tool_registry, grader, threshold=0.7)
            ├── PlannerAgent(llm)        → 创建 planning_prompt
            ├── RetrieverAgent(None, grader)
            ├── ToolAgent(llm, tool_registry)  → 创建 tool_selection_prompt
            ├── GeneratorAgent(llm)      → 创建4个prompt (basic/step/list/tool)
            └── CriticAgent(llm, 0.7)   → 创建 review_prompt
```

```
main.py:157  build_knowledge_base()
    │
    ├── index_construction.py:95  load_index()
    │   └── 检查 ./vector_index/ 目录是否存在
    │   ├── 存在 → FAISS.load_local("./vector_index", embeddings)
    │   │   └── 加载 index.faiss + index.pkl
    │   │   └── 输出: self.vectorstore (FAISS向量存储，含所有食谱的向量)
    │   └── 不存在 → 返回 None，后续会构建新索引
    │
    ├── main.py:163  data_module.load_documents()
    │   └── data_preparation.py:46
    │   ├── 遍历 data/C8/cook/**/*.md (所有Markdown食谱文件)
    │   ├── 每个文件:
    │   │   ├── 读取内容
    │   │   ├── 生成 parent_id = MD5(相对路径)
    │   │   └── _enhance_metadata():
    │   │       ├── category: 从路径提取 (如 meat_dish → "荤菜")
    │   │       ├── dish_name: 文件名 (如 "宫保鸡丁")
    │   │       └── difficulty: 从★符号提取
    │   └── 输出: self.documents (List[Document]，每个是一个完整食谱)
    │
    ├── main.py:164  data_module.chunk_documents()
    │   └── data_preparation.py:140
    │   ├── MarkdownHeaderTextSplitter:
    │   │   ├── "# " → 主标题 (菜品名)
    │   │   ├── "## " → 二级标题 (必备原料/操作/...)
    │   │   └── "### " → 三级标题
    │   ├── 每个chunk:
    │   │   ├── 生成 chunk_id = UUID
    │   │   ├── 记录 parent_id (指向父文档)
    │   │   ├── 标记 doc_type = "child"
    │   │   └── 建立 parent_child_map[child_id] = parent_id
    │   └── 输出: self.chunks (List[Document]，按标题分割的小块)
    │
    ├── main.py:175  RetrievalOptimizationModule(vectorstore, chunks)
    │   └── retrieval_optimization.py:17
    │   ├── vectorstore.as_retriever(search_type="similarity", k=5)  → 向量检索器
    │   └── BM25Retriever.from_documents(chunks, k=5)               → BM25检索器
    │
    └── main.py:178  更新 agent_orchestrator.retriever.retrieval_module = retrieval_module
```

初始化完成后的**系统状态**:
```
data_module.documents:  [N个完整食谱Document]
data_module.chunks:     [M个分块Document，M > N]
index_module.vectorstore: FAISS向量存储 (M个向量)
retrieval_module: 向量检索器 + BM25检索器
generation_module.llm:  ChatZhipuAI (glm-4-flash)
tool_registry: 4个工具
conversation_manager.history: [] (空)
```

---

## Step 1: 用户输入

```
main.py:532  user_input = "宫保鸡丁怎么做"
main.py:548  ask_question("宫保鸡丁怎么做", stream=False, use_agent=False)
```

---

## Step 2: 指代消解 (多轮对话)

```
main.py:214  conversation_manager.resolve_reference("宫保鸡丁怎么做")
    │
    └── conversation_manager.py:120
        ├── has_reference("宫保鸡丁怎么做")
        │   └── 检查是否包含 "那/这/它/呢/换一个" 等指代词
        │   └── "宫保鸡丁怎么做" 不包含 → return False
        │
        └── return "宫保鸡丁怎么做" (原样返回，无需消解)
```

**LLM调用: 0次**

---

## Step 2.5: 长期记忆检索（带时间衰退）

```
main.py:228  long_term_memory.get_memory_context("宫保鸡丁怎么做")
    │
    └── long_term_memory.py:retrieve()
        │
        ├── 1. FAISS similarity_search_with_relevance_scores(query, k*3)
        │      → 返回 [(doc, sim_score), ...]
        │
        ├── 2. 对每个结果计算衰退加权分数:
        │      freshness = e^(-λ × age_days)
        │      final_score = 0.7 × sim_score + 0.3 × freshness
        │
        │      示例:
        │      ┌─────────────────────┬──────────┬───────────┬─────────────┐
        │      │ 记忆                 │ sim_score│ freshness │ final_score │
        │      ├─────────────────────┼──────────┼───────────┼─────────────┤
        │      │ 偏好:不吃辣 (3天前)  │ 0.65     │ 0.74      │ 0.68        │
        │      │ 对话:宫保鸡丁 (10天前)│ 0.82     │ 0.37      │ 0.69  ←最高 │
        │      │ 对话:红烧肉 (25天前)  │ 0.70     │ 0.08      │ 0.52        │
        │      └─────────────────────┴──────────┴───────────┴─────────────┘
        │
        ├── 3. 按 final_score 降序排列，取 top-k
        │
        ├── 4. 按类型分组输出
        │
        └── 输出:
            "【用户偏好】
             - 用户偏好: 不吃辣
             【相关历史对话】
             - 用户问: 宫保鸡丁怎么做 / 系统答: ..."

    memory_context 注入到后续流程:
    - Planner 的 chat_history 参数
    - ReAct Agent 的 chat_history 参数
    - Generator 的 query 参数 (拼接为 "记忆上下文\n\n当前问题: ...")
```

**LLM调用: 0次（纯向量检索 + 数学计算）**

**启动时自动清理: cleanup_expired()**
```
遍历 memory_registry.json:
  对话记忆 freshness < 0.05 (约30天) → 标记删除
  偏好记忆 freshness < 0.10 (约115天) → 标记删除
  → 用存活记忆重建 FAISS 索引
```

---

## Step 3: Query Decomposition (问题拆解)

```
main.py:219  query_decomposer.analyze("宫保鸡丁怎么做")
    │
    └── query_decomposer.py:87
        │
        ├── LLM调用: analysis_prompt
        │   输入:
        │   ┌──────────────────────────────────────────────┐
        │   │ 用户问题: 宫保鸡丁怎么做                      │
        │   │ 对话历史: 无                                  │
        │   │ (prompt要求LLM判断是否需要拆解)               │
        │   └──────────────────────────────────────────────┘
        │
        ├── LLM返回:
        │   ┌──────────────────────────────────────────────┐
        │   │ {                                             │
        │   │   "needs_decomposition": false,               │
        │   │   "reasoning": "单一菜品做法查询，无需拆解",    │
        │   │   "sub_queries": []                           │
        │   │ }                                             │
        │   └──────────────────────────────────────────────┘
        │
        └── 输出: DecompositionResult(
                needs_decomposition=False,
                sub_queries=[],
                original_query="宫保鸡丁怎么做"
            )
```

**LLM调用: 1次**

因为 `needs_decomposition=False`，进入单一问题处理:

```
main.py:225  _handle_single_query("宫保鸡丁怎么做", "宫保鸡丁怎么做", stream=False, use_agent=False)
```

---

## Step 4: 查询路由

```
main.py:232  generation_module.query_router("宫保鸡丁怎么做")
    │
    └── generation_integration.py:207
        │
        ├── LLM调用: query_router prompt
        │   输入:
        │   ┌──────────────────────────────────────────────────────────┐
        │   │ 分类为 list / detail / general                          │
        │   │ list: 用户想要菜品列表                                   │
        │   │ detail: 用户想要具体制作方法                              │
        │   │ general: 其他一般问题                                     │
        │   │                                                          │
        │   │ 用户问题: 宫保鸡丁怎么做                                  │
        │   └──────────────────────────────────────────────────────────┘
        │
        ├── LLM返回: "detail"
        │
        └── 输出: route_type = "detail"
```

**LLM调用: 1次（累计2次）**

---

## Step 5: 查询重写

```
main.py:237  route_type == "detail" (不是"list") → 执行查询重写
main.py:239  generation_module.query_rewrite("宫保鸡丁怎么做")
    │
    └── generation_integration.py:143
        │
        ├── LLM调用: query_rewrite prompt
        │   输入:
        │   ┌──────────────────────────────────────────────────────┐
        │   │ 原始查询: 宫保鸡丁怎么做                              │
        │   │ 规则: 具体菜品名→保持原查询; 模糊→重写               │
        │   └──────────────────────────────────────────────────────┘
        │
        ├── LLM返回: "宫保鸡丁怎么做" (已有具体菜名，无需重写)
        │
        └── 输出: rewritten_query = "宫保鸡丁怎么做"
```

**LLM调用: 1次（累计3次）**

---

## Step 6: 过滤条件提取

```
main.py:242  _extract_filters_from_query("宫保鸡丁怎么做")
    │
    └── main.py:463
        ├── 遍历支持的分类: 荤菜/素菜/汤品/甜品/早餐/主食/水产/调料/饮品
        │   └── "宫保鸡丁怎么做" 不含任何分类关键词 → filters = {}
        ├── 遍历难度: 非常简单/简单/中等/困难/非常困难
        │   └── 不含任何难度关键词
        └── 输出: filters = {}

main.py:243  conversation_manager.inherit_filters("宫保鸡丁怎么做", {})
    │
    └── conversation_manager.py:153
        ├── current_filters = {} (空)
        ├── 上一轮对话: 无 (history为空)
        └── 输出: inherited_filters = {}
```

**LLM调用: 0次**

---

## Step 7: 路由到增强标准流程

```
use_agent=False, route_type="detail" (不是"react") → 进入增强标准流程:
main.py:258  _run_enhanced_pipeline(...)
```

---

## Step 8: 检索 (向量 + BM25 + RRF重排)

```
main.py:278  retrieval_module.hybrid_search("宫保鸡丁怎么做", top_k=5)
    │
    └── retrieval_optimization.py:49
        │
        ├── 向量检索:
        │   vector_retriever.invoke("宫保鸡丁怎么做")
        │   └── FAISS similarity_search (embedding → 找最近的5个向量)
        │   └── 返回: vector_docs = [DocA, DocB, DocC, DocD, DocE]
        │       (每个Doc是一个chunk，包含宫保鸡丁/其他类似菜品的片段)
        │
        ├── BM25检索:
        │   bm25_retriever.invoke("宫保鸡丁怎么做")
        │   └── 关键词匹配 "宫保鸡丁" "怎么做" "制作"
        │   └── 返回: bm25_docs = [DocA, DocF, DocC, DocG, DocH]
        │
        └── RRF重排:
            ┌─────────────────────────────────────────────────────┐
            │ RRF公式: score(doc) = Σ 1/(k + rank + 1), k=10     │
            │                                                     │
            │ DocA: 向量rank=0 + BM25rank=0                       │
            │   score = 1/(10+0+1) + 1/(10+0+1) = 0.091+0.091    │
            │   = 0.182  ★最高分                                   │
            │                                                     │
            │ DocC: 向量rank=2 + BM25rank=2                       │
            │   score = 1/(10+2+1) + 1/(10+2+1) = 0.077+0.077    │
            │   = 0.154                                           │
            │                                                     │
            │ DocB: 向量rank=1                                    │
            │   score = 1/(10+1+1) = 0.083                        │
            │                                                     │
            │ ... 按score降序排列，取前5                           │
            └─────────────────────────────────────────────────────┘
            │
            └── 输出: relevant_chunks = [DocA(宫保鸡丁), DocC(宫保鸡丁配料),
                                          DocB(宫保鸡丁变体), ...] (top 5)
```

**LLM调用: 0次（纯计算）**

---

## Step 9: Self-RAG 质量审查

```
main.py:284  self_grader.evaluate_and_decide("宫保鸡丁怎么做", relevant_chunks)
    │
    └── self_grader.py:193
        │
        ├── grade_batch(query, docs)  ← 批量评分，一次LLM调用
        │   │
        │   ├── LLM调用: batch_grading_prompt
        │   │   输入:
        │   │   ┌──────────────────────────────────────────────────┐
        │   │   │ 用户问题: 宫保鸡丁怎么做                         │
        │   │   │                                                  │
        │   │   │ 文档片段列表:                                    │
        │   │   │ [文档 0] (宫保鸡丁) 鸡胸肉切丁，加入盐、料酒... │
        │   │   │ [文档 1] (宫保鸡丁) 必备原料: 鸡胸肉250g...     │
        │   │   │ [文档 2] (辣子鸡) 鸡肉切块...                    │
        │   │   │ [文档 3] (鱼香肉丝) 猪肉切丝...                  │
        │   │   │ [文档 4] (宫保鸡丁) 起锅烧油，放入花椒...        │
        │   │   └──────────────────────────────────────────────────┘
        │   │
        │   ├── LLM返回:
        │   │   ┌──────────────────────────────────────────────────┐
        │   │   │ [                                                │
        │   │   │   {"index":0, "score":"relevant",   "reason":"直接包含做法"}, │
        │   │   │   {"index":1, "score":"relevant",   "reason":"包含原料信息"}, │
        │   │   │   {"index":2, "score":"irrelevant", "reason":"辣子鸡不是宫保鸡丁"}, │
        │   │   │   {"index":3, "score":"irrelevant", "reason":"鱼香肉丝无关"}, │
        │   │   │   {"index":4, "score":"relevant",   "reason":"包含烹饪步骤"}  │
        │   │   │ ]                                                │
        │   │   └──────────────────────────────────────────────────┘
        │   │
        │   └── 输出: results = [relevant, relevant, irrelevant, irrelevant, relevant]
        │
        ├── 计算整体分数:
        │   relevant_count = 3
        │   overall_score = 3/5 = 0.6
        │
        ├── 决策:
        │   needs_retrieval = (0.6 < 0.33) = False  ← 质量通过！
        │
        └── 输出: SelfGradingResult(
                overall_score=0.6,
                needs_retrieval=False,    ← 不需要重试
                rewrite_suggestion="宫保鸡丁怎么做"
            )
```

**LLM调用: 1次（累计4次）**

质量通过(0.6 >= 0.33)，**不需要重新检索**。

如果质量不通过 (overall_score < 0.33)，会:
```
├── 生成 rewrite_suggestion (用LLM重写查询)
├── 用新查询重新 hybrid_search
└── 再次 grade_batch 二次检查
```

---

## Step 10: 获取完整父文档

```
main.py:307  data_module.get_parent_documents(relevant_chunks)
    │
    └── data_preparation.py:315
        │
        │  输入: relevant_chunks (5个child chunks)
        │
        ├── 遍历每个chunk，提取 parent_id
        │   DocA → parent_id="abc123" (宫保鸡丁.md)
        │   DocB → parent_id="abc123" (宫保鸡丁.md) ← 同一父文档
        │   DocC → parent_id="abc123" (宫保鸡丁.md) ← 同一父文档
        │   DocD → parent_id="def456" (辣子鸡.md)
        │   DocE → parent_id="ghi789" (鱼香肉丝.md)
        │
        ├── 统计父文档相关性:
        │   parent_relevance = {
        │       "abc123": 3,   ← 被3个chunk引用
        │       "def456": 1,
        │       "ghi789": 1
        │   }
        │
        ├── 按相关性排序:
        │   sorted = ["abc123", "def456", "ghi789"]
        │
        ├── 从 self.documents 中找到对应的完整父文档:
        │   abc123 → Document(宫保鸡丁.md完整内容, metadata={dish_name:"宫保鸡丁", ...})
        │   def456 → Document(辣子鸡.md完整内容, ...)
        │   ghi789 → Document(鱼香肉丝.md完整内容, ...)
        │
        └── 输出: relevant_docs = [宫保鸡丁全文, 辣子鸡全文, 鱼香肉丝全文]
            (按相关性排序，宫保鸡丁排第一)
```

**LLM调用: 0次（纯数据操作）**

---

## Step 11: 生成答案

```
main.py:317  route_type == "detail"
main.py:319  generation_module.generate_step_by_step_answer("宫保鸡丁怎么做", relevant_docs)
    │
    └── generation_integration.py:90
        │
        ├── _build_context(relevant_docs)
        │   ┌─────────────────────────────────────────────────────────┐
        │   │ 【食谱 1】宫保鸡丁 | 分类: 荤菜 | 难度: 中等            │
        │   │ # 宫保鸡丁                                              │
        │   │ ## 必备原料                                             │
        │   │ - 鸡胸肉 250g                                          │
        │   │ - 花生米 50g                                           │
        │   │ - 干辣椒 10个                                          │
        │   │ - 花椒 1小勺                                           │
        │   │ - 葱姜蒜 适量                                          │
        │   │ ## 操作                                                 │
        │   │ 1. 鸡胸肉切丁，加盐、料酒、淀粉腌制15分钟              │
        │   │ 2. 调碗汁: 生抽2勺、醋1勺、糖1勺、淀粉1勺、水3勺      │
        │   │ 3. 起锅烧油，放入花椒、干辣椒爆香                      │
        │   │ 4. 放入鸡丁翻炒至变色                                  │
        │   │ 5. 倒入碗汁，翻炒均匀                                  │
        │   │ 6. 加入花生米，快速翻炒出锅                            │
        │   │ ...                                                     │
        │   │                                                         │
        │   │ 【食谱 2】辣子鸡 | 分类: 荤菜                           │
        │   │ ...                                                     │
        │   └─────────────────────────────────────────────────────────┘
        │
        ├── LLM调用: step_by_step_prompt
        │   输入:
        │   ┌─────────────────────────────────────────────────────────┐
        │   │ 你是一位专业的烹饪导师。请根据食谱信息，为用户提供详细  │
        │   │ 的分步骤指导。                                         │
        │   │                                                         │
        │   │ 用户问题: 宫保鸡丁怎么做                                │
        │   │                                                         │
        │   │ 相关食谱信息:                                           │
        │   │ (上面构建的context)                                     │
        │   │                                                         │
        │   │ 请灵活组织回答，建议包含:                               │
        │   │ 🥘 菜品介绍 / 🛒 所需食材 / 👨‍🍳 制作步骤 / 💡 制作技巧  │
        │   └─────────────────────────────────────────────────────────┘
        │
        ├── LLM返回:
        │   ┌─────────────────────────────────────────────────────────┐
        │   │ ## 🥘 菜品介绍                                         │
        │   │ 宫保鸡丁是经典川菜，麻辣鲜香，鸡肉嫩滑...              │
        │   │                                                         │
        │   │ ## 🛒 所需食材                                         │
        │   │ - 鸡胸肉 250g                                          │
        │   │ - 花生米 50g                                           │
        │   │ - 干辣椒 10个、花椒 1小勺                              │
        │   │ - 葱姜蒜 适量                                          │
        │   │ - 调料: 生抽、醋、糖、淀粉、料酒                       │
        │   │                                                         │
        │   │ ## 👨‍🍳 制作步骤                                         │
        │   │ 1. 鸡胸肉切1.5cm丁，加盐、料酒、淀粉腌制15分钟        │
        │   │ 2. 调碗汁: 生抽2勺、醋1勺、糖1勺、淀粉1勺、水3勺      │
        │   │ 3. 起锅烧油，放入花椒、干辣椒爆香                      │
        │   │ 4. 放入鸡丁大火翻炒至变色                              │
        │   │ 5. 倒入碗汁，翻炒至汤汁浓稠                            │
        │   │ 6. 加入花生米，快速翻炒出锅                            │
        │   │                                                         │
        │   │ ## 💡 制作技巧                                         │
        │   │ - 鸡丁要切均匀，腌制时间不能太短                       │
        │   │ - 花生米最后放，保持酥脆                               │
        │   │ - 碗汁提前调好，避免手忙脚乱                           │
        │   └─────────────────────────────────────────────────────────┘
        │
        └── 输出: answer = "## 🥘 菜品介绍\n宫保鸡丁是经典川菜..."
```

**LLM调用: 1次（累计5次）**

---

## Step 12: 答案反思 (Answer Reflection)

```
main.py:330  answer_reflector.reflect_and_refine("宫保鸡丁怎么做", answer, relevant_docs)
    │
    └── answer_reflector.py:230
        │
        └── 第1轮反思:
            │
            ├── reflect(question, answer, docs)
            │   │
            │   ├── Step 1: 提取声明 (extract_claims)
            │   │   │
            │   │   ├── LLM调用: extract_prompt
            │   │   │   输入: "## 🥘 菜品介绍\n宫保鸡丁是经典川菜..."
            │   │   │
            │   │   ├── LLM返回:
            │   │   │   ["宫保鸡丁是经典川菜",
            │   │   │    "鸡肉需要切1.5cm丁",
            │   │   │    "腌制时间15分钟",
            │   │   │    "花生米最后放保持酥脆"]
            │   │   │
            │   │   └── claims = [4个声明]
            │   │
            │   ├── Step 2: 验证每个声明 (verify_claim × 4)
            │   │   │
            │   │   ├── 声明1: "宫保鸡丁是经典川菜"
            │   │   │   LLM调用: verify_prompt
            │   │   │   输入: context + claim
            │   │   │   返回: {supported: true, evidence: "食谱分类为川菜", confidence: 0.9}
            │   │   │
            │   │   ├── 声明2: "鸡肉需要切1.5cm丁"
            │   │   │   LLM调用: verify_prompt
            │   │   │   返回: {supported: true, evidence: "鸡胸肉切丁", confidence: 0.8}
            │   │   │
            │   │   ├── 声明3: "腌制时间15分钟"
            │   │   │   LLM调用: verify_prompt
            │   │   │   返回: {supported: true, evidence: "腌制15分钟", confidence: 0.95}
            │   │   │
            │   │   └── 声明4: "花生米最后放保持酥脆"
            │   │       LLM调用: verify_prompt
            │   │       返回: {supported: true, evidence: "加入花生米快速翻炒", confidence: 0.85}
            │   │
            │   ├── 计算忠实度:
            │   │   supported_count = 4/4 = 1.0
            │   │   score = 1.0
            │   │   needs_regen = (1.0 < 0.7) = False  ← 通过！
            │   │
            │   └── 输出: ReflectionResult(faithfulness_score=1.0, needs_regeneration=False)
            │
            └── 答案忠实度1.0，直接返回原答案
```

**LLM调用: 1(提取) + 4(验证) = 5次（累计10次）**

> **注意**: 反思阶段的LLM调用较多。如果答案的声明都能在文档中找到支持，就通过。
> 如果有声明不被支持（score < 0.7），会进入精炼流程:
> ```
> ├── regenerate_with_feedback(): 用LLM基于反馈重新生成答案
> └── 最多重试 max_retries=2 次
> ```

---

## Step 13: 记录对话（短期 + 长期）

```
main.py:352  _record_turn("宫保鸡丁怎么做", "detail", {}, ["宫保鸡丁"], refined_answer)
    │
    ├── 短期记忆:
    │   conversation_manager.add_turn(ConversationTurn(...))
    │   └── history = [Turn1] (内存，最多5轮)
    │
    └── 长期记忆:
        ├── long_term_memory.save_conversation(
        │       query="宫保鸡丁怎么做",
        │       answer="## 🥘 菜品介绍\n宫保鸡丁是经典川菜...",
        │       dish_names=["宫保鸡丁"],
        │       route_type="detail"
        │   )
        │   └── FAISS.add_documents([Document(
        │           page_content="用户问: 宫保鸡丁怎么做\n系统答: ...",
        │           metadata={memory_type:"conversation", timestamp:...}
        │       )])
        │   └── 持久化到 ./memory_store/index.faiss
        │
        └── long_term_memory.extract_and_save_preferences(
                query="宫保鸡丁怎么做",
                answer="## 🥘 菜品介绍..."
            )
            ├── LLM分析对话 → 提取偏好
            │   (本例中无明确偏好表达 → 返回 [])
            └── 如果用户说"我不吃辣" → 保存偏好 "用户偏好: 不吃辣"
```

---

## Step 14: 返回答案

```
main.py:340  return "## 🥘 菜品介绍\n宫保鸡丁是经典川菜..." (最终答案)
```

---

## 例子A 总结: LLM调用统计

| 步骤 | 操作 | LLM调用次数 |
|------|------|:-----------:|
| Step 3 | Query Decomposition | 1 |
| Step 4 | Query Router | 1 |
| Step 5 | Query Rewrite | 1 |
| Step 9 | Self-RAG 批量评分 | 1 |
| Step 11 | 生成答案 | 1 |
| Step 12 | 反思-提取声明 | 1 |
| Step 12 | 反思-验证声明×4 | 4 |
| **合计** | | **10次** |

---

# 例子B: ReAct Agent 流程

**用户输入:** `"红烧肉的热量是多少"`

这个例子走 **ReAct Agent** 模式，因为路由判断为 `tool_required` 或用户手动开启 Agent 模式。

---

## Step 1-3: 同例子A (指代消解 + Query Decomposition)

跳过详细说明，简要:
- 指代消解: 原样返回
- Query Decomposition: needs_decomposition=False

---

## Step 4: 查询路由

```
generation_module.query_router("红烧肉的热量是多少")
    │
    ├── LLM返回: "detail" (或 "general")
    │
    └── 输出: route_type = "detail"
```

因为用户开启了 Agent 模式 (`use_agent=True`) 或路由为 `react`:

```
main.py:250  use_agent=True → 进入 _run_react_agent("红烧肉的热量是多少", stream=False)
```

---

## Step 5: ReAct Agent 执行

```
main.py:342  _run_react_agent("红烧肉的热量是多少")
    │
    ├── main.py:347  retrieval_module.hybrid_search("红烧肉的热量是多少", top_k=3)
    │   └── 检索到: [红烧肉食谱chunk1, 红烧肉食谱chunk2, 红烧排骨chunk]
    │
    ├── main.py:348  data_module.get_parent_documents(chunks)
    │   └── 获取完整文档: [红烧肉.md全文]
    │
    ├── main.py:351  conversation_manager.get_context_string()
    │   └── 格式化历史: "用户: ...\n助手: ..." 或 ""
    │
    └── main.py:352  react_agent.run_with_context("红烧肉的热量是多少", docs, history)
        │
        └── react_agent.py:237
            │
            ├── 预注入: 将检索文档作为初始 Observation
            │   ┌────────────────────────────────────────────────────────┐
            │   │ Observation: 已检索到的相关食谱信息:                   │
            │   │ 【文档1】红烧肉: 五花肉500g切块，冷水下锅焯水...      │
            │   │ 【文档2】红烧肉调味: 生抽2勺、老抽1勺、冰糖30g...     │
            │   └────────────────────────────────────────────────────────┘
            │
            ├── ━━━━━━━━━━ ReAct 循环开始 ━━━━━━━━━━
            │
            │ ═══════════ Step 1: Thought + Action ═══════════
            │
            ├── LLM调用: react_prompt
            │   输入:
            │   ┌──────────────────────────────────────────────────────────┐
            │   │ 可用工具:                                              │
            │   │ - nutrition_lookup: 查询食材的营养信息（热量、蛋白质...）│
            │   │ - unit_converter: 烹饪单位换算...                       │
            │   │ - ingredient_substitute: 查找食材的替代方案...          │
            │   │ - calculator: 数学计算器...                             │
            │   │                                                         │
            │   │ 用户问题: 红烧肉的热量是多少                            │
            │   │                                                         │
            │   │ 之前的步骤:                                             │
            │   │ Observation: 已检索到的相关食谱信息:                    │
            │   │ 【文档1】红烧肉: 五花肉500g...                         │
            │   │                                                         │
            │   │ 继续（Thought: 或 Final Answer:）:                     │
            │   └──────────────────────────────────────────────────────────┘
            │
            ├── LLM返回:
            │   ┌──────────────────────────────────────────────────────────┐
            │   │ Thought: 用户想知道红烧肉的热量。食谱中提到使用五花肉  │
            │   │ 500g，我需要先查询五花肉的营养信息，然后计算总量。      │
            │   │                                                         │
            │   │ Action: nutrition_lookup                                │
            │   │ Action Input: 五花肉 500g                              │
            │   └──────────────────────────────────────────────────────────┘
            │
            ├── 解析:
            │   thought = "用户想知道红烧肉的热量..."
            │   action = {tool: "nutrition_lookup", input: "五花肉 500g"}
            │
            ├── 执行工具:
            │   tool_registry.get("nutrition_lookup") → nutrition_tool
            │   nutrition_tool.run("五花肉 500g")
            │   └── nutrition_tool.py:66
            │       ├── 解析: ingredient="五花肉", amount=500
            │       ├── 查找 NUTRITION_DB["五花肉"]
            │       │   = {calories: 395, protein: 14.0, fat: 37.0, carbs: 0.8}
            │       ├── 计算: ratio = 500/100 = 5.0
            │       └── 返回:
            │           "五花肉 (500g) 的营养信息:\n
            │            热量: 1975.0 kcal\n
            │            蛋白质: 70.0g\n
            │            脂肪: 185.0g\n
            │            碳水化合物: 4.0g"
            │
            │ ═══════════ Step 2: Thought + Final Answer ═══════════
            │
            ├── LLM调用: react_prompt (第二次)
            │   输入:
            │   ┌──────────────────────────────────────────────────────────┐
            │   │ 可用工具: ... (同上)                                   │
            │   │                                                         │
            │   │ 用户问题: 红烧肉的热量是多少                            │
            │   │                                                         │
            │   │ 之前的步骤:                                             │
            │   │ Observation: 已检索到的相关食谱信息:                    │
            │   │ 【文档1】红烧肉: 五花肉500g...                         │
            │   │ Thought: 用户想知道红烧肉的热量...                     │
            │   │ Action: nutrition_lookup                                │
            │   │ Action Input: 五花肉 500g                              │
            │   │ Observation: 五花肉 (500g) 的营养信息:                 │
            │   │   热量: 1975.0 kcal / 蛋白质: 70.0g / 脂肪: 185.0g    │
            │   │                                                         │
            │   │ 继续（Thought: 或 Final Answer:）:                     │
            │   └──────────────────────────────────────────────────────────┘
            │
            ├── LLM返回:
            │   ┌──────────────────────────────────────────────────────────┐
            │   │ Thought: 我已经获得了五花肉500g的营养数据，可以回答了。 │
            │   │ 但红烧肉还加了冰糖、生抽等调料，会有额外热量。我应该    │
            │   │ 说明这是五花肉本身的热量，加上调料后会略高。            │
            │   │                                                         │
            │   │ Final Answer:                                         │
            │   │ ## 红烧肉的热量                                       │
            │   │                                                         │
            │   │ 以500g五花肉为主要食材计算:                           │
            │   │ - **总热量**: 约 1975 kcal                            │
            │   │ - 蛋白质: 70g                                         │
            │   │ - 脂肪: 185g                                          │
            │   │ - 碳水: 4g                                            │
            │   │                                                         │
            │   │ ⚠️ 实际热量会更高，因为红烧肉还需加入:                │
            │   │ - 冰糖 30g (~119 kcal)                                │
            │   │ - 生抽 2勺 (~10 kcal)                                 │
            │   │ - 食用油 (~135 kcal)                                  │
            │   │                                                         │
            │   │ 综合一餐份量(约200g成品)的热量约为 **800-900 kcal**。 │
            │   └──────────────────────────────────────────────────────────┘
            │
            ├── 解析 Final Answer
            │   answer = "## 红烧肉的热量\n\n以500g五花肉..."
            │
            └── 输出: AgentResult(
                    answer="## 红烧肉的热量...",
                    steps=[
                        AgentStep(observation, "已检索到的相关食谱信息..."),
                        AgentStep(thought, "用户想知道红烧肉的热量..."),
                        AgentStep(action, tool_name="nutrition_lookup", tool_input="五花肉 500g"),
                        AgentStep(observation, tool_output="五花肉 (500g)..."),
                        AgentStep(thought, "我已经获得了五花肉500g的营养数据..."),
                        AgentStep(answer, "## 红烧肉的热量...")
                    ],
                    total_steps=2,
                    tools_used=["nutrition_lookup"],
                    success=True
                )
```

**LLM调用: 2次** (react循环2步) + 工具调用1次

---

## Step 6: 记录对话并返回

```
main.py:365  _record_turn("红烧肉的热量是多少", "react", {}, [], result.answer)
main.py:367  return "## 红烧肉的热量\n..."
```

---

## 例子B 总结: ReAct Agent 数据流

```
用户: "红烧肉的热量是多少"
    │
    ▼
[检索] hybrid_search → [红烧肉chunk1, chunk2, chunk3]
    │
    ▼
[预注入] chunks → Observation
    │
    ▼
┌─────────── ReAct Loop ──────────┐
│                                  │
│  LLM(第1次):                     │
│    Thought → 需要查热量          │
│    Action: nutrition_lookup      │
│    Input: "五花肉 500g"          │
│         │                        │
│         ▼                        │
│  [工具执行]                      │
│    NUTRITION_DB["五花肉"]         │
│    × 5.0 = 1975 kcal            │
│         │                        │
│         ▼                        │
│  LLM(第2次):                     │
│    Thought → 数据够了            │
│    Final Answer: 红烧肉约1975kcal│
│                                  │
└──────────────────────────────────┘
    │
    ▼
返回答案 + 记录对话
```

---

# 例子C: 复合问题流程

**用户输入:** `"推荐一个简单的菜并告诉我做法"`

这个例子走 **Query Decomposition** 路径，因为包含两个意图（推荐+做法）。

---

## Step 1: 指代消解

```
无指代词 → 原样返回
```

---

## Step 2: Query Decomposition

```
query_decomposer.analyze("推荐一个简单的菜并告诉我做法")
    │
    ├── LLM调用: analysis_prompt
    │   输入: "推荐一个简单的菜并告诉我做法"
    │
    ├── LLM返回:
    │   ┌──────────────────────────────────────────────────────┐
    │   │ {                                                     │
    │   │   "needs_decomposition": true,                        │
    │   │   "reasoning": "用户同时需要菜品推荐和具体做法，     │
    │   │                 包含两个不同意图",                     │
    │   │   "sub_queries": [                                    │
    │   │     {"query": "简单的家常菜推荐", "intent": "list",   │
    │   │      "priority": 1},                                  │
    │   │     {"query": "推荐菜品的详细做法", "intent": "detail",│
    │   │      "priority": 2}                                   │
    │   │   ]                                                   │
    │   }                                                       │
    │   └──────────────────────────────────────────────────────┘
    │
    └── 输出: DecompositionResult(
            needs_decomposition=True,
            sub_queries=[
                SubQuery("简单的家常菜推荐", intent="list", priority=1),
                SubQuery("推荐菜品的详细做法", intent="detail", priority=2)
            ]
        )
```

**LLM调用: 1次**

---

## Step 3: 处理子问题

```
main.py:394  _handle_decomposed_query("推荐一个简单的菜并告诉我做法", decomposition)
    │
    └── main.py:398  遍历 sub_queries:
        │
        │ ═══════ 子问题1: "简单的家常菜推荐" (intent="list") ═══════
        │
        ├── retrieval_module.hybrid_search("简单的家常菜推荐", top_k=5)
        │   └── 检索到: [番茄炒蛋chunk, 蛋炒饭chunk, 凉拌黄瓜chunk, ...]
        │
        ├── data_module.get_parent_documents(chunks)
        │   └── [番茄炒蛋.md全文, 蛋炒饭.md全文, 凉拌黄瓜.md全文]
        │
        ├── intent == "list" → generation_module.generate_list_answer()
        │   │
        │   └── generation_integration.py:250
        │       ├── 提取菜名: ["番茄炒蛋", "蛋炒饭", "凉拌黄瓜"]
        │       └── 返回: "为您推荐以下菜品:\n1. 番茄炒蛋\n2. 蛋炒饭\n3. 凉拌黄瓜"
        │
        └── sub_answers[0] = SubAnswer(
                sub_query="简单的家常菜推荐",
                intent="list",
                docs=[番茄炒蛋, 蛋炒饭, 凉拌黄瓜],
                answer="为您推荐以下菜品:..."
            )
        │
        │ ═══════ 子问题2: "推荐菜品的详细做法" (intent="detail") ═══════
        │
        ├── retrieval_module.hybrid_search("推荐菜品的详细做法", top_k=5)
        │   └── 检索到: [番茄炒蛋做法chunk, ...]
        │
        ├── data_module.get_parent_documents(chunks)
        │   └── [番茄炒蛋.md全文]
        │
        ├── intent == "detail" → generation_module.generate_step_by_step_answer()
        │   │
        │   ├── LLM调用: step_by_step_prompt
        │   │   输入: "推荐菜品的详细做法" + 番茄炒蛋食谱全文
        │   │
        │   └── 返回: "## 🥘 番茄炒蛋\n## 🛒 所需食材\n..."
        │
        └── sub_answers[1] = SubAnswer(
                sub_query="推荐菜品的详细做法",
                intent="detail",
                docs=[番茄炒蛋.md全文],
                answer="## 🥘 番茄炒蛋\n..."
            )
```

**LLM调用: 1次 (子问题2的生成)**

---

## Step 4: 答案合成

```
main.py:431  answer_synthesizer.synthesize("推荐一个简单的菜并告诉我做法", valid_answers)
    │
    └── query_decomposer.py:174
        │
        ├── LLM调用: synthesize_prompt
        │   输入:
        │   ┌──────────────────────────────────────────────────────────┐
        │   │ 用户原始问题: 推荐一个简单的菜并告诉我做法              │
        │   │                                                         │
        │   │ 子问题及答案:                                           │
        │   │ ─────────────────────────────                           │
        │   │ 子问题 1: 简单的家常菜推荐                              │
        │   │ 类型: list                                              │
        │   │ 答案: 为您推荐以下菜品: 1.番茄炒蛋 2.蛋炒饭 3.凉拌黄瓜│
        │   │ ─────────────────────────────                           │
        │   │ 子问题 2: 推荐菜品的详细做法                            │
        │   │ 类型: detail                                            │
        │   │ 答案: ## 🥘 番茄炒蛋\n## 🛒 所需食材\n...              │
        │   │ ─────────────────────────────                           │
        │   │                                                         │
        │   │ 整合要求: 直接回答原始问题，不要提及子问题              │
        │   └──────────────────────────────────────────────────────────┘
        │
        ├── LLM返回:
        │   ┌──────────────────────────────────────────────────────────┐
        │   │ 为您推荐一道简单易做的家常菜 —— **番茄炒蛋** 🍅🥚      │
        │   │                                                         │
        │   │ ## 🛒 所需食材                                         │
        │   │ - 番茄 2个                                              │
        │   │ - 鸡蛋 3个                                              │
        │   │ - 盐、糖、葱花 适量                                     │
        │   │                                                         │
        │   │ ## 👨‍🍳 制作步骤                                         │
        │   │ 1. 番茄切块，鸡蛋打散加少许盐                          │
        │   │ 2. 热锅凉油，倒入蛋液炒至凝固盛出                      │
        │   │ 3. 锅中留油，放入番茄翻炒出汁                          │
        │   │ 4. 加少许糖提鲜，倒入鸡蛋翻炒均匀                      │
        │   │ 5. 撒葱花出锅                                           │
        │   │                                                         │
        │   │ 这道菜10分钟即可完成，非常适合新手！                   │
        │   └──────────────────────────────────────────────────────────┘
        │
        └── 输出: final_answer = "为您推荐一道简单易做的家常菜..."
```

**LLM调用: 1次（累计3次）**

---

## 例子C 总结: 复合问题数据流

```
用户: "推荐一个简单的菜并告诉我做法"
    │
    ▼
Query Decomposition (LLM×1)
    │
    ├── needs_decomposition = true
    │
    ▼
┌──────────── 子问题处理 ─────────────┐
│                                      │
│  子问题1: "简单的家常菜推荐"          │
│    intent = list                     │
│    hybrid_search → [番茄炒蛋, ...]   │
│    generate_list_answer              │
│    → "推荐: 番茄炒蛋/蛋炒饭/..."     │
│                                      │
│  子问题2: "推荐菜品的详细做法"        │
│    intent = detail                   │
│    hybrid_search → [番茄炒蛋全文]    │
│    generate_step_by_step (LLM×1)     │
│    → "## 🥘 番茄炒蛋\n步骤..."       │
│                                      │
└──────────────────┬───────────────────┘
                   │
                   ▼
Answer Synthesizer (LLM×1)
    │
    ├── 输入: 原始问题 + 两个子答案
    │
    └── 输出: "为您推荐番茄炒蛋...\n## 🛒 食材\n..."
```

---

# 例子D: 长期记忆 - 跨会话场景

**场景**: 用户第1次会话问了"宫保鸡丁怎么做"，关闭程序。第2次会话说"上次那个菜需要什么食材"。

---

## 第1次会话（存入记忆）

```
用户: "宫保鸡丁怎么做"
    │
    ├── 短期记忆: resolve_reference() → 无指代，原样返回
    ├── 长期记忆: get_memory_context() → 无历史记忆
    │
    ├── ... 走标准流程，生成答案 ...
    │
    └── _record_turn():
        ├── 短期: conversation_manager.add_turn()  ← 会话结束即丢失
        └── 长期:
            ├── save_conversation() → FAISS 存入:
            │   Document("用户问: 宫保鸡丁怎么做\n系统答: ...",
            │            {memory_type:"conversation", timestamp:...})
            └── extract_and_save_preferences() → 无偏好表达，跳过

    程序关闭 → 短期记忆丢失 → 长期记忆持久化在 ./memory_store/
```

## 第2次会话（召回记忆）

```
用户: "上次那个菜需要什么食材"
    │
    ├── 短期记忆: resolve_reference()
    │   ├── has_reference("上次那个菜需要什么食材")
    │   │   └── 包含"上次" → True
    │   │   └── 但 history 为空（新会话）→ 无法消解
    │   └── 返回原样: "上次那个菜需要什么食材"
    │
    ├── 长期记忆: get_memory_context("上次那个菜需要什么食材")
    │   └── FAISS 检索 → 找到:
    │       Document("用户问: 宫保鸡丁怎么做\n系统答: ...",
    │                {memory_type: "conversation"})
    │   └── 输出:
    │       "【相关历史对话】
    │        - 用户问: 宫保鸡丁怎么做 / 系统答: 宫保鸡丁是经典川菜..."
    │
    ├── memory_context 注入:
    │   query_for_gen = "【相关历史对话】...宫保鸡丁做法...\n\n当前问题: 上次那个菜需要什么食材"
    │
    ├── Planner 分析 → simple_qa, needs_retrieval=true
    ├── 检索 → 检索到宫保鸡丁食谱
    ├── Generator 生成:
    │   LLM 看到:
    │   - 记忆上下文: 上次聊过宫保鸡丁
    │   - 当前问题: 上次那个菜需要什么食材
    │   - 检索文档: 宫保鸡丁食谱
    │   → 理解"上次那个菜"= 宫保鸡丁
    │   → 回答: "宫保鸡丁需要的食材有: 鸡胸肉250g、花生米50g..."
    │
    └── _record_turn() → 再次存入长期记忆
```

---

## 例子D 总结: 长期记忆数据流（含时间衰退）

```
┌──────────── 第1次会话 ────────────┐     ┌──────────── 第2次会话 (10天后) ────┐
│                                    │     │                                    │
│  用户: "宫保鸡丁怎么做"            │     │  用户: "上次那个菜需要什么食材"    │
│         │                          │     │         │                          │
│         ▼                          │     │         ▼                          │
│  _record_turn()                    │     │  get_memory_context()              │
│    ├── 短期: add_turn()            │     │    ├── FAISS 检索到候选记忆        │
│    └── 长期: save_conversation()   │     │    ├── 计算衰退加权分数:           │
│            │                       │     │    │   sim=0.82, freshness=0.37    │
│            ▼                       │     │    │   final=0.7×0.82+0.3×0.37    │
│     ┌─────────────┐                │     │    │       = 0.69                  │
│     │ memory_store │                │     │    └── 按分数排序，注入 context   │
│     │ FAISS+registry│               │     │         │                          │
│     └─────────────┘                │     │         ▼                          │
│                                    │     │  LLM 理解 "上次那个菜" = 宫保鸡丁 │
│  如果30天内没有被检索到:           │     │  生成: "宫保鸡丁需要鸡胸肉250g..."│
│  freshness < 0.05 → 启动时自动清除 │     │                                    │
└────────────────────────────────────┘     └────────────────────────────────────┘
```

**时间衰退在检索中的作用:**
```
场景: 用户10天前问过宫保鸡丁，25天前问过红烧肉
      现在问 "上次那个菜需要什么食材"

纯相似度排序:                       衰退加权排序:
  1. 红烧肉 (sim=0.70)               1. 宫保鸡丁 (final=0.69)  ← 正确
  2. 宫保鸡丁 (sim=0.82)             2. 红烧肉 (final=0.52)

衰退让"更近的记忆"排在"更相似但更旧的记忆"前面
```

---

# 附录: 各模块内部细节

## A. 混合检索 (Hybrid Search) 详解

```
retrieval_optimization.py:49  hybrid_search(query, top_k)

输入: query="宫保鸡丁怎么做", top_k=5

┌─── 向量检索 ──────────────────────────────────────────┐
│                                                        │
│  1. Embedding编码:                                     │
│     query → bge-small-zh → [0.12, -0.34, 0.56, ...]  │
│     (384维浮点向量)                                    │
│                                                        │
│  2. FAISS相似度搜索:                                   │
│     在所有M个chunk向量中找最近的5个                    │
│     使用 L2距离 或 内积相似度                          │
│                                                        │
│  3. 返回:                                              │
│     [DocA(宫保鸡丁步骤), DocB(宫保鸡丁原料),           │
│      DocC(宫保鸡丁变体), DocD(辣子鸡), DocE(花生米)] │
│                                                        │
└────────────────────────────────────────────────────────┘

┌─── BM25检索 ──────────────────────────────────────────┐
│                                                        │
│  1. 关键词分词:                                        │
│     "宫保鸡丁怎么做" → ["宫保", "鸡丁", "怎么", "做"] │
│                                                        │
│  2. BM25打分:                                          │
│     对每个chunk计算BM25得分                            │
│     score = Σ IDF(term) × TF(term) × (k1+1) / ...    │
│                                                        │
│  3. 返回:                                              │
│     [DocA(宫保鸡丁步骤), DocF(鸡丁切法),               │
│      DocB(宫保鸡丁原料), DocG(川菜), DocH(炒菜技巧)]  │
│                                                        │
└────────────────────────────────────────────────────────┘

┌─── RRF重排 ───────────────────────────────────────────┐
│                                                        │
│  对每个出现在两个列表中的doc:                          │
│  score(doc) = 1/(10+向量rank+1) + 1/(10+BM25rank+1)   │
│                                                        │
│  DocA: 1/(10+0+1) + 1/(10+0+1) = 0.091 + 0.091       │
│      = 0.182  ← 两个列表都排第一，最高分              │
│                                                        │
│  DocB: 1/(10+1+1) + 1/(10+2+1) = 0.083 + 0.077       │
│      = 0.160                                           │
│                                                        │
│  DocD: 1/(10+3+1) + 0 = 0.071                         │
│      = 0.071  ← 只在向量检索中出现                    │
│                                                        │
│  按score降序排列，取前5个                              │
│                                                        │
└────────────────────────────────────────────────────────┘

输出: [DocA, DocB, DocC, ...] (按RRF分数排序的top_k文档)
```

## B. Self-RAG 评分逻辑详解

```
self_grader.py:193  evaluate_and_decide(query, docs)

输入: query="宫保鸡丁怎么做", docs=[Doc0, Doc1, Doc2, Doc3, Doc4]

┌─── 批量评分 (1次LLM调用) ─────────────────────────────┐
│                                                        │
│  LLM对每个doc打分:                                     │
│  ┌──────┬────────────┬──────────────────────────┐     │
│  │ 文档 │ 分数       │ 原因                     │     │
│  ├──────┼────────────┼──────────────────────────┤     │
│  │ Doc0 │ relevant   │ 包含宫保鸡丁完整做法     │     │
│  │ Doc1 │ relevant   │ 包含宫保鸡丁原料列表     │     │
│  │ Doc2 │ irrelevant │ 辣子鸡，与问题无关       │     │
│  │ Doc3 │ irrelevant │ 鱼香肉丝，与问题无关     │     │
│  │ Doc4 │ relevant   │ 包含烹饪步骤             │     │
│  └──────┴────────────┴──────────────────────────┘     │
│                                                        │
│  overall_score = 3(relevant) / 5(total) = 0.6         │
│                                                        │
│  阈值判断:                                             │
│  needs_retrieval = (0.6 < 0.33) = False               │
│  → 质量通过，不需要重新检索                           │
│                                                        │
│  如果 needs_retrieval = True:                          │
│  ├── 用LLM生成 rewrite_suggestion (更精确的查询)      │
│  ├── 用新查询重新 hybrid_search                        │
│  └── 再次 grade_batch (二次检查)                       │
│                                                        │
└────────────────────────────────────────────────────────┘
```

## C. 答案反思 (Reflection) 详解

```
answer_reflector.py:230  reflect_and_refine(question, answer, docs)

┌─── 提取声明 (1次LLM调用) ─────────────────────────────┐
│                                                        │
│  输入答案: "宫保鸡丁是经典川菜，需要鸡胸肉250g..."    │
│                                                        │
│  LLM提取事实性声明:                                    │
│  [                                                     │
│    "宫保鸡丁是经典川菜",                               │
│    "需要鸡胸肉250g",                                   │
│    "腌制时间15分钟",                                   │
│    "花生米最后放保持酥脆"                              │
│  ]                                                     │
│                                                        │
└────────────────────────────────────────────────────────┘

┌─── 逐个验证声明 (N次LLM调用) ─────────────────────────┐
│                                                        │
│  对每个声明，在参考文档中查找支持:                     │
│                                                        │
│  "宫保鸡丁是经典川菜"                                  │
│  → LLM检查文档 → supported=true (文档提到川菜分类)    │
│                                                        │
│  "需要鸡胸肉250g"                                      │
│  → LLM检查文档 → supported=true (文档有原料列表)      │
│                                                        │
│  "腌制时间15分钟"                                      │
│  → LLM检查文档 → supported=true (文档写明15分钟)      │
│                                                        │
│  "花生米最后放保持酥脆"                                │
│  → LLM检查文档 → supported=true (文档提到快速翻炒)    │
│                                                        │
│  supported_count = 4/4 = 1.0                           │
│  needs_regen = (1.0 < 0.7) = False → 通过             │
│                                                        │
└────────────────────────────────────────────────────────┘

如果 score < 0.7:
┌─── 精炼答案 (1次LLM调用) ─────────────────────────────┐
│                                                        │
│  输入:                                                 │
│  - 原始问题                                            │
│  - 原答案                                              │
│  - 参考文档                                            │
│  - 反馈: "以下声明缺乏文档支持: ..."                  │
│                                                        │
│  LLM生成精炼答案:                                      │
│  - 移除无依据的声明                                    │
│  - 对无依据内容标注 "根据现有食谱信息无法确定"        │
│  - 保留有依据的内容                                    │
│                                                        │
└────────────────────────────────────────────────────────┘
```

## D. Multi-Agent 协作详解 (agent_orchestrator.py)

```
agent_orchestrator.py:61  run(question, chat_history, filters, top_k)

┌──── Step 1: Planner Agent ────────────────────────────┐
│                                                        │
│  输入: "红烧肉的热量是多少"                            │
│                                                        │
│  LLM分析 → ExecutionPlan:                              │
│  {                                                     │
│    query_type: "tool_required",                        │
│    complexity: 0.6,                                    │
│    needs_tools: true,   ← 需要工具                    │
│    steps: [                                            │
│      {agent:"retriever", action:"search"},             │
│      {agent:"tool", action:"execute"},                 │
│      {agent:"generator", action:"generate"},           │
│      {agent:"critic", action:"review"}                 │
│    ]                                                   │
│  }                                                     │
│                                                        │
└────────────────────────────────────────────────────────┘

┌──── Step 2: Retriever Agent ──────────────────────────┐
│                                                        │
│  retriever_agent.py:40  search("红烧肉的热量", top_k) │
│                                                        │
│  策略选择:                                             │
│  - 无filters → hybrid_search (向量+BM25+RRF)          │
│  - 有grader → 检查质量                                │
│                                                        │
│  如果质量低(score<阈值):                               │
│  → 扩大检索范围 top_k * 2                             │
│                                                        │
│  输出: RetrievalResult(                                │
│    docs=[红烧肉chunk1, chunk2, ...],                   │
│    strategy_used="hybrid",                             │
│    relevance_scores=[1.0, 1.0, 0.5, 0.0, ...]        │
│  )                                                     │
│                                                        │
└────────────────────────────────────────────────────────┘

┌──── Step 3: Tool Agent (如果 needs_tools=true) ───────┐
│                                                        │
│  tool_agent.py:67  decide_and_execute(query, context)  │
│                                                        │
│  LLM判断:                                              │
│  ┌──────────────────────────────────────────────┐     │
│  │ {                                             │     │
│  │   "needs_tool": true,                        │     │
│  │   "tool_name": "nutrition_lookup",           │     │
│  │   "tool_input": "五花肉 500g",               │     │
│  │   "reasoning": "用户问热量，需要查营养数据"   │     │
│  │ }                                             │     │
│  └──────────────────────────────────────────────┘     │
│                                                        │
│  执行: nutrition_lookup("五花肉 500g")                 │
│  返回: "五花肉 (500g): 热量 1975kcal..."             │
│                                                        │
│  输出: ToolCallResult(                                 │
│    tool_name="nutrition_lookup",                       │
│    input_str="五花肉 500g",                            │
│    output="热量: 1975.0 kcal...",                      │
│    success=True                                        │
│  )                                                     │
│                                                        │
└────────────────────────────────────────────────────────┘

┌──── Step 4: Generator Agent ──────────────────────────┐
│                                                        │
│  generator_agent.py:102  generate(question, docs, ...) │
│                                                        │
│  answer_type 判断:                                     │
│  - plan.query_type="tool_required" → "with_tools"     │
│  - 有tool_result → tool_enhanced_prompt               │
│                                                        │
│  LLM生成:                                              │
│  输入: question + context + tool_result                │
│  输出: "## 红烧肉热量\n基于500g五花肉，热量约1975..."│
│                                                        │
│  输出: GenerationResult(                               │
│    answer="## 红烧肉热量...",                          │
│    answer_type="with_tools",                           │
│    sources=["红烧肉"]                                  │
│  )                                                     │
│                                                        │
└────────────────────────────────────────────────────────┘

┌──── Step 5: Critic Agent ─────────────────────────────┐
│                                                        │
│  critic_agent.py:153  review_and_iterate(...)          │
│                                                        │
│  ┌─── 审查循环 (最多 max_revisions=2 次) ────────┐   │
│  │                                                │   │
│  │  第1次审查:                                    │   │
│  │  LLM评分:                                     │   │
│  │  {                                             │   │
│  │    faithfulness: 9,  (忠实度)                  │   │
│  │    completeness: 8,  (完整性)                  │   │
│  │    accuracy: 9,      (准确性)                  │   │
│  │    overall: 8.7,                               │   │
│  │    approved: true,   ← overall(0.87) >= 0.7   │   │
│  │    issues: [],                                │   │
│  │    suggestions: ["可以增加调料的热量明细"]     │   │
│  │  }                                             │   │
│  │                                                │   │
│  │  approved = true → 退出循环                    │   │
│  │                                                │   │
│  │  如果 approved = false:                        │   │
│  │  ├── Generator.generate_with_feedback()        │   │
│  │  │   (LLM基于反馈重新生成)                     │   │
│  │  ├── 再次 review                               │   │
│  │  └── 最多重试2次                               │   │
│  │                                                │   │
│  └────────────────────────────────────────────────┘   │
│                                                        │
│  输出: CriticVerdict(                                  │
│    approved=True,                                      │
│    overall_score=0.87,                                 │
│    feedback=""                                         │
│  )                                                     │
│                                                        │
└────────────────────────────────────────────────────────┘
```

## E. 4个工具的输入输出速查

```
┌─────────────────────────────────────────────────────────────────────┐
│ 工具1: nutrition_lookup (营养查询)                                  │
│                                                                     │
│ 输入: "五花肉 500g"                                                │
│ 输出: "五花肉 (500g) 的营养信息:                                   │
│        热量: 1975.0 kcal / 蛋白质: 70.0g / 脂肪: 185.0g /         │
│        碳水化合物: 4.0g"                                            │
│                                                                     │
│ 内部: NUTRITION_DB 查表 → 按重量比例计算                           │
│ 支持: 五花肉/鸡胸肉/牛肉/虾/番茄/土豆/豆腐/鸡蛋等30+种食材       │
├─────────────────────────────────────────────────────────────────────┤
│ 工具2: unit_converter (单位换算)                                   │
│                                                                     │
│ 输入: "500g to 斤"                                                 │
│ 输出: "500.0g = 1.00斤"                                           │
│                                                                     │
│ 输入: "2汤匙 to ml"                                                │
│ 输出: "2.0汤匙 = 30.00ml"                                         │
│                                                                     │
│ 支持: 克/斤/两/kg/磅/盎司/ml/升/杯/汤匙/茶匙 等互转              │
├─────────────────────────────────────────────────────────────────────┤
│ 工具3: ingredient_substitute (食材替换)                            │
│                                                                     │
│ 输入: "料酒"                                                       │
│ 输出: "'料酒' 的替代方案:                                          │
│        1. 黄酒 (1:1, 效果几乎相同)                                 │
│        2. 啤酒 (1:1, 可去腥，风味略有不同)                         │
│        3. 白葡萄酒 (1:1, 适合海鲜类菜品)"                          │
│                                                                     │
│ 支持: 生抽/老抽/料酒/蚝油/白糖/鸡胸肉/五花肉/虾/番茄/土豆等      │
├─────────────────────────────────────────────────────────────────────┤
│ 工具4: calculator (计算器)                                         │
│                                                                     │
│ 输入: "250*3.5"                                                    │
│ 输出: "250*3.5 = 875"                                             │
│                                                                     │
│ 输入: "1200/4+100"                                                 │
│ 输出: "1200/4+100 = 400"                                          │
│                                                                     │
│ 限制: 只允许数字和 +、-、*、/ 运算符 (安全检查)                   │
└─────────────────────────────────────────────────────────────────────┘
```

## F. 多轮对话指代消解示例

```
第1轮:
  用户: "宫保鸡丁怎么做"
  系统: (走标准流程，回答宫保鸡丁做法)
  记录: ConversationTurn(user_query="宫保鸡丁怎么做", docs=["宫保鸡丁"], ...)

第2轮:
  用户: "那个菜需要什么食材"  ← 包含指代词"那个"
  │
  ├── has_reference("那个菜需要什么食材")
  │   └── len < 15 且包含 "那" → True
  │
  ├── resolve_reference("那个菜需要什么食材")
  │   └── LLM调用:
  │       输入: 对话历史 + "那个菜需要什么食材"
  │       分析: "那个" 指代上一轮的 "宫保鸡丁"
  │       输出: "宫保鸡丁需要什么食材"
  │
  └── 后续流程使用 "宫保鸡丁需要什么食材" 作为查询

第3轮:
  用户: "换一个其他的"  ← 包含继承关键词
  │
  ├── resolve_reference → "换一个其他的宫保鸡丁" (或类似)
  │
  ├── inherit_filters("换一个其他的", current_filters={})
  │   └── 上一轮 filters = {} (无过滤条件)
  │   └── 返回 {}
  │
  └── 如果上一轮 filters = {"category": "荤菜"}:
      └── 当前查询包含 "换" → 继承 {"category": "荤菜"}
          → 检索时只在荤菜分类中搜索
```

## G. 完整 LLM 调用次数对照表

| 场景 | 步骤 | LLM调用 | 说明 |
|------|------|:-------:|------|
| **标准流程** | 指代消解 | 0-1 | 有指代词时才调用 |
| | Query Decomposition | 1 | 判断是否需要拆解 |
| | Query Router | 1 | 判断 list/detail/general |
| | Query Rewrite | 0-1 | list类型跳过 |
| | Self-RAG 评分 | 1 | 批量评所有文档 |
| | Self-RAG 重试 | +2 | 质量低时: 重写+重评 |
| | 生成答案 | 1 | 选择对应prompt |
| | 反思-提取声明 | 1 | 从答案中提取事实 |
| | 反思-验证声明 | +N | N=声明数量 |
| | 反思-精炼 | +1 | 忠实度不够时 |
| **小计(标准)** | | **6~12次** | |
| | | | |
| **ReAct Agent** | 检索 | 0 | 纯计算 |
| | ReAct循环 | +N×1 | N=循环步数(最多6) |
| **小计(ReAct)** | | **2~8次** | |
| | | | |
| **Multi-Agent** | Planner | 1 | 制定计划 |
| | Retriever | 0 | 纯检索 |
| | Tool Agent | 1 | 判断+选工具 |
| | Generator | 1 | 生成答案 |
| | Critic审查 | 1~3 | 审查+修订循环 |
| **小计(Multi)** | | **4~6次** | |
| | | | |
| **复合问题** | Decomposition | 1 | 拆解 |
| | 子问题×N | +N×(检索+生成) | 每个子问题独立 |
| | 合成 | 1 | 合并子答案 |
| **小计(复合)** | | **3~7次** | |

---

## H. 系统中所有数据结构一览

```
// config.py
RAGConfig {
    data_path: str           // "../../data/C8/cook"
    index_save_path: str     // "./vector_index"
    embedding_model: str     // "BAAI/bge-small-zh-v1.5"
    llm_model: str           // "glm-4-flash"
    top_k: int               // 5
    temperature: float       // 0.1
    max_tokens: int          // 2048
}

// rag_modules/data_preparation.py
Document {
    page_content: str        // Markdown原文
    metadata: {
        source: str          // 文件路径
        parent_id: str       // 父文档ID (MD5)
        doc_type: str        // "parent" | "child"
        category: str        // "荤菜"/"素菜"/...
        dish_name: str       // "宫保鸡丁"
        difficulty: str      // "简单"/"中等"/...
        chunk_id: str        // UUID (仅child)
        chunk_index: int     // 在父文档中的位置 (仅child)
    }
}

// rag_modules/query_decomposer.py
DecompositionResult {
    needs_decomposition: bool
    sub_queries: List[SubQuery]
    original_query: str
    reasoning: str
}
SubQuery {
    query: str
    intent: str              // "list"/"detail"/"general"/"compare"
    priority: int
}

// rag_modules/self_grader.py
SelfGradingResult {
    results: List[GradingResult]
    overall_score: float     // 0-1
    needs_retrieval: bool
    rewrite_suggestion: str
}

// rag_modules/answer_reflector.py
ReflectionResult {
    faithfulness_score: float // 0-1
    claim_details: List[ClaimCheckResult]
    needs_regeneration: bool
    feedback: str
    refined_answer: str
}

// rag_agents/planner.py
ExecutionPlan {
    query_type: str          // "simple_qa"/"tool_required"/"multi_step"
    complexity: float        // 0-1
    steps: List[PlanStep]
    needs_tools: bool
    needs_decomposition: bool
}

// rag_agents/retriever_agent.py
RetrievalResult {
    docs: List[Document]
    strategy_used: str       // "hybrid"/"metadata_filtered"/"hybrid_expanded"
    query_used: str
    filters_applied: Dict
    relevance_scores: List[float]
}

// rag_agents/tool_agent.py
ToolCallResult {
    tool_name: str
    input_str: str
    output: str
    success: bool
}

// rag_agents/generator_agent.py
GenerationResult {
    answer: str
    answer_type: str         // "basic"/"step_by_step"/"list"/"with_tools"/"refined"
    sources: List[str]
    tool_info: str
}

// rag_agents/critic_agent.py
CriticVerdict {
    approved: bool
    faithfulness_score: float
    completeness_score: float
    accuracy_score: float
    overall_score: float
    issues: List[str]
    suggestions: List[str]
    feedback: str
}

// rag_agents/agent_orchestrator.py
AgentState {
    query: str
    chat_history: str
    plan: ExecutionPlan
    retrieval_result: RetrievalResult
    tool_result: ToolCallResult
    generation_result: GenerationResult
    critic_verdict: CriticVerdict
    final_answer: str
    execution_log: List[str]
}

// rag_modules/react_agent.py
AgentResult {
    answer: str
    steps: List[AgentStep]
    total_steps: int
    tools_used: List[str]
    success: bool
}
AgentStep {
    step_type: str           // "thought"/"action"/"observation"/"answer"
    content: str
    tool_name: str
    tool_input: str
    tool_output: str
}

// rag_modules/conversation_manager.py
ConversationTurn {
    user_query: str
    route_type: str
    filters: Dict
    retrieved_docs: List[str]
    answer: str
    timestamp: float
}
```
