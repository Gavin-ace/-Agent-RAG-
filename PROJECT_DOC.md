# 尝尝咸淡 RAG 系统 — 技术文档

## 一、项目概览

**项目名称：** 尝尝咸淡 — Agent 增强版食谱问答系统

**核心能力：** 用户用自然语言提问（如"宫保鸡丁怎么做"、"推荐几个素菜"、"500g等于多少斤"），系统从 323 道菜谱中检索相关信息，生成准确、完整的回答。

**技术栈：**

| 组件 | 技术选型 | 说明 |
|------|----------|------|
| LLM | 智谱 GLM-4-flash | 通过 `ChatZhipuAI` 调用，temperature=0.1 |
| Embedding | BAAI/bge-small-zh-v1.5 | 中文小模型，24M 参数，512 token 上限 |
| 向量数据库 | FAISS | Facebook 开源向量检索库 |
| 稀疏检索 | BM25 | 经典关键词匹配算法 |
| 编排框架 | LangChain | LCEL 链、Prompt 模板、Output Parser |
| 前端界面 | Streamlit | Python Web 框架 |
| 评估追踪 | LangSmith | 链路追踪、数据集管理、在线评估 |

**项目结构：**

```
C8/
├── main.py                    # 主程序入口，RecipeRAGSystem 类
├── config.py                  # 配置参数（RAGConfig）
├── app.py                     # Streamlit Web UI
├── eval_rag.py                # 本地离线评估脚本
├── eval_metrics.py            # 评估指标计算库
├── eval_testset.json          # 40 条测试用例
├── langsmith_eval.py          # LangSmith 在线评估脚本
├── rag_modules/               # 核心 RAG 模块
│   ├── data_preparation.py    # 数据加载与分块
│   ├── index_construction.py  # 向量索引构建
│   ├── retrieval_optimization.py  # 混合检索与 RRF 重排
│   ├── generation_integration.py  # LLM 生成与查询处理
│   ├── self_grader.py         # Self-RAG 检索质量评分
│   ├── query_decomposer.py    # 复合问题拆解
│   ├── answer_reflector.py    # 答案忠实度反思
│   ├── conversation_manager.py # 多轮对话管理
│   └── react_agent.py         # ReAct Agent 循环
├── rag_agents/                # Multi-Agent 模块
│   ├── agent_orchestrator.py  # 5-Agent 编排器
│   ├── planner.py             # 规划 Agent
│   ├── retriever_agent.py     # 检索 Agent
│   ├── tool_agent.py          # 工具选择 Agent
│   ├── generator_agent.py     # 生成 Agent
│   └── critic_agent.py        # 质量审查 Agent
└── tools/                     # 工具集
    ├── tool_registry.py       # 工具注册中心
    ├── nutrition_tool.py      # 营养查询
    ├── unit_converter.py      # 单位换算
    ├── ingredient_substitute.py # 食材替换
    └── calculator.py          # 计算器
```

---

## 二、RAG 核心流程

### 2.1 数据处理（data_preparation.py）

#### 数据来源
323 个 Markdown 文件，按目录分为 9 个分类：荤菜、素菜、汤品、甜品、早餐、主食、水产、调料、饮品。每个文件是一道菜谱，结构如下：

```markdown
# 宫保鸡丁的做法
预估烹饪难度：★★★
## 必备原料和工具
- 鸡胸肉 200g
- 花生米 50g
...
## 计算
...
## 操作
1. 鸡胸肉切丁...
2. ...
## 附加内容
...
```

#### 元数据提取
每篇文档自动提取：
- `dish_name`：从文件名获取（如"宫保鸡丁"）
- `category`：从目录名映射（如 `meat_dish` → "荤菜"）
- `difficulty`：从 ★ 字符数解析（1★=非常简单，5★=非常困难）
- `parent_id`：文件相对路径的 MD5 哈希（确定性 ID，跨运行稳定）

#### 分块策略：Parent-Child 模型

```
┌─────────────────────────────────────────────┐
│  Parent Document（完整菜谱，3000-8000 字符）  │
│  metadata: doc_type="parent", parent_id=xxx │
└─────────────────────────────────────────────┘
        │ MarkdownHeaderTextSplitter
        ▼
┌──────────┐  ┌──────────┐  ┌──────────┐
│ Chunk 1  │  │ Chunk 2  │  │ Chunk 3  │
│ # 标题   │  │ ## 原料  │  │ ## 操作  │
│ +元数据  │  │ +元数据  │  │ +元数据  │
│ child_id │  │ child_id │  │ child_id │
│ parent_id│  │ parent_id│  │ parent_id│
└──────────┘  └──────────┘  └──────────┘
```

- 使用 LangChain 的 `MarkdownHeaderTextSplitter`，按 `#`、`##`、`###` 三级标题切分
- `strip_headers=False`：保留标题在 chunk 中，提供上下文
- 每个 child chunk 通过 `parent_id` 关联到 parent document
- **检索时用 child（小块，精确匹配），生成时用 parent（完整菜谱，信息全面）**

### 2.2 向量索引（index_construction.py）

```
Markdown 文件 → 分块 → Embedding → FAISS 索引
                                      ↓
                              持久化到 ./vector_index
```

- **Embedding 模型**：`BAAI/bge-small-zh-v1.5`
  - 中文优化的小型模型（~24M 参数）
  - 最大 512 token，超出部分被截断
  - `normalize_embeddings=True`：归一化向量，便于余弦相似度计算
  - 运行在 CPU 上
- **向量库**：FAISS（Facebook AI Similarity Search）
  - 支持高效的稠密向量近似最近邻搜索
  - 索引可持久化到磁盘，下次启动直接加载

### 2.3 混合检索（retrieval_optimization.py）

系统同时使用两种检索方式，通过 RRF 融合排序：

```
用户查询
   ├──→ FAISS 向量检索（稠密，语义匹配）→ [doc1, doc3, doc5, doc7, doc9]
   ├──→ BM25 关键词检索（稀疏，词频匹配）→ [doc2, doc1, doc4, doc3, doc8]
   │
   └──→ RRF 融合排序 → [doc1, doc3, doc2, doc5, doc4] → 取 top_k 返回
```

#### RRF（Reciprocal Rank Fusion）算法

```
每个文档的 RRF 分数 = Σ 1/(k + rank + 1)

其中：
  k = 10（平滑参数）
  rank = 文档在某个检索器中的排名（从 0 开始）
  Σ = 对所有检索器的分数求和
```

示例：doc1 在向量检索排第 0、BM25 排第 1：
```
score(doc1) = 1/(10+0+1) + 1/(10+1+1) = 0.0909 + 0.0833 = 0.1742
```

- 向量检索擅长语义相似（"红烧肉怎么做" 能匹配到 "南派红烧肉"）
- BM25 擅长精确关键词匹配（"宫保鸡丁" 精确命中）
- RRF 融合两者优势，无需训练重排模型

#### 元数据过滤检索
支持按 `category`（分类）和 `difficulty`（难度）过滤：
```python
# 示例：只检索素菜中简单的菜
metadata_filtered_search("推荐菜谱", filters={"category": "素菜", "difficulty": "简单"})
```
先过检索再过滤，候选池扩大 3 倍以保证过滤后仍有足够结果。

### 2.4 生成（generation_integration.py）

#### 查询路由
LLM 先判断用户意图，选择不同生成策略：

| 路由类型 | 触发条件 | 生成方式 |
|----------|----------|----------|
| `list` | "推荐几个素菜"、"有什么汤" | 纯 Python 提取菜品名列表，不调 LLM |
| `detail` | "宫保鸡丁怎么做" | 结构化生成：菜品介绍→食材→步骤→技巧 |
| `general` | 其他问题 | 基础问答生成 |

#### 查询重写
对于模糊查询，LLM 会重写为更精确的版本：
- "做菜" → "简单易做的家常菜谱"
- "宫保鸡丁怎么做" → 保持不变（已经够具体）

#### 上下文构建
```python
_context = """
【食谱 1】 宫保鸡丁 | 分类: 荤菜 | 难度: 中等
# 宫保鸡丁的做法
## 必备原料和工具
...

【食谱 2】 辣子鸡 | 分类: 荤菜 | 难度: 困难
...
"""
```
上下文上限 8000 字符，超出部分截断。

---

## 六大优化策略

### 优化 1：Self-RAG — 检索质量自审查（self_grader.py）

**问题：** 检索结果可能不相关，导致 LLM 基于错误上下文生成答案。

**解决方案：** 检索后、生成前，用 LLM 对每个文档评分。

```
检索结果 → LLM 逐篇评分 → 计算整体质量分 → 决定是否重试
                              │
                              ├── relevant（相关）
                              ├── ambiguous（部分相关）
                              └── irrelevant（不相关）

整体分 = relevant 数量 / 总数

如果 < 0.33 → LLM 生成更精确的查询 → 重新检索（最多 2 次）
```

**评分 Prompt 示例：**
```
请判断以下文档是否与查询相关。

查询: {query}
文档: {doc_content}

返回 JSON:
{"score": "relevant/ambiguous/irrelevant", "reason": "原因"}
```

### 优化 2：Query Decomposition — 复合问题拆解（query_decomposer.py）

**问题：** "宫保鸡丁怎么做，热量是多少" 包含两个不同意图。

**解决方案：** LLM 分析是否需要拆解，拆成子问题分别处理后合并。

```
"宫保鸡丁怎么做，热量是多少"
         │
         ▼ LLM 分析
    needs_decomposition = true
         │
         ▼
  ┌──────────────┐  ┌──────────────────┐
  │ 子问题1:     │  │ 子问题2:          │
  │ 宫保鸡丁做法 │  │ 宫保鸡丁热量      │
  │ intent:detail│  │ intent:tool_req  │
  └──────┬───────┘  └────────┬─────────┘
         │                   │
         ▼                   ▼
    检索+生成            工具调用
         │                   │
         └─────────┬─────────┘
                   ▼
            AnswerSynthesizer
            合并两个子答案
```

### 优化 3：ReAct Agent — 工具增强推理（react_agent.py）

**问题：** "500g等于多少斤"、"红烧肉的热量" 这类问题需要调用工具，纯检索无法回答。

**解决方案：** 实现 ReAct（Reasoning + Acting）循环。

```
Thought: 用户问500g等于多少斤，需要单位换算工具
Action: unit_converter
Action Input: 500g等于多少斤
Observation: 500克 = 1斤
Final Answer: 500g等于1斤。
```

**ReAct 循环流程：**
```
┌─────────────────────────────────────┐
│ 1. 格式化 scratchpad（历史步骤）     │
│ 2. 调用 LLM 生成下一步              │
│ 3. 解析输出：                        │
│    ├── "Final Answer:" → 返回结果    │
│    └── "Action:" → 执行工具          │
│ 4. 记录 Observation → 回到步骤 1     │
│ 最多循环 6 步                        │
└─────────────────────────────────────┘
```

**上下文注入：** 执行 ReAct 前，先用 hybrid_search 检索相关菜谱，作为初始 Observation 注入 scratchpad，让 Agent 有上下文基础。

### 优化 4：Multi-Agent — 5 个 Agent 协作（rag_agents/）

对于复杂问题，使用 5 个专门 Agent 协作：

```
用户问题
    │
    ▼
┌──────────┐
│ Planner  │  分析问题复杂度，制定执行计划
│ Agent    │  → ExecutionPlan(query_type, needs_tools, steps)
└────┬─────┘
     │
     ▼
┌──────────┐
│Retriever │  执行检索，带质量检查
│ Agent    │  → RetrievalResult(docs, strategy, scores)
└────┬─────┘
     │
     ▼
┌──────────┐     ┌──────────────────┐
│  Tool    │────→│ 4 个工具:        │
│  Agent   │     │ 营养/换算/替换/计算│
└────┬─────┘     └──────────────────┘
     │
     ▼
┌──────────┐
│Generator │  根据计划和工具结果生成答案
│ Agent    │  → GenerationResult(answer, type)
└────┬─────┘
     │
     ▼
┌──────────┐     ┌──────────────────┐
│  Critic  │──→  │ 不通过？带反馈    │
│  Agent   │     │ 重新生成（最多2次）│
└──────────┘     └──────────────────┘
```

**各 Agent 职责：**

| Agent | 输入 | 输出 | 核心逻辑 |
|-------|------|------|----------|
| Planner | 用户问题 | ExecutionPlan | LLM 分析复杂度，决定是否需要工具 |
| Retriever | 查询 + 计划 | RetrievalResult | 执行检索 + 质量检查，低质量时扩大搜索 |
| Tool | 查询 + 上下文 | ToolCallResult | LLM 决定是否调用工具，选择哪个工具 |
| Generator | 问题 + 文档 + 工具结果 | GenerationResult | 4 种 prompt 模板，支持反馈重生成 |
| Critic | 问题 + 答案 + 文档 | CriticVerdict | 3 维评分（忠实/完整/准确），0-10 分 |

### 优化 5：Answer Reflection — 答案忠实度反思（answer_reflector.py）

**问题：** LLM 可能生成看似合理但与源文档不符的内容（幻觉）。

**解决方案：** 生成后提取声明，逐条验证。

```
生成的答案: "宫保鸡丁需要鸡肉200g、花生50g、辣椒30g，难度简单"
                    │
                    ▼ LLM 提取声明
  声明1: "宫保鸡丁需要鸡肉200g"
  声明2: "需要花生50g"
  声明3: "需要辣椒30g"
  声明4: "难度简单"
                    │
                    ▼ 逐条验证
  声明1 → 检索文档中有 → supported ✓
  声明2 → 检索文档中有 → supported ✓
  声明3 → 检索文档中是15g → NOT supported ✗
  声明4 → 检索文档中是★★★（中等）→ NOT supported ✗
                    │
                    ▼
  忠实度 = 2/4 = 0.5 < 0.7（阈值）
                    │
                    ▼ 生成反馈
  "以下声明缺乏支持：辣椒用量、难度等级"
                    │
                    ▼ 重新生成（最多 2 次）
  修正后的答案: "宫保鸡丁需要鸡肉200g、花生50g..."
```

### 优化 6：Conversation Manager — 多轮对话（conversation_manager.py）

**问题：** "它怎么做？"、"换一个" 这类指代和省略需要上下文理解。

**三个核心能力：**

**① 指代消解（Reference Resolution）**
```
第一轮: 用户: "宫保鸡丁怎么做" → 系统回答
第二轮: 用户: "它的热量呢"
         │
         ▼ LLM 分析
         "它" 指代 "宫保鸡丁"
         → 重写为 "宫保鸡丁的热量是多少"
```

**② 过滤条件继承（Filter Inheritance）**
```
第一轮: 用户: "推荐几个素菜" → filters: {category: 素菜}
第二轮: 用户: "换一个"
         │
         ▼ 检测到继承关键词
         → 继承上一轮 filters: {category: 素菜}
```

**③ 对话历史管理**
- 保留最近 5 轮对话
- 每轮记录：用户问题、路由类型、过滤条件、检索到的菜品、回答摘要
- 提供 `get_context_string()` 供 Agent 使用

---

## 三、工具系统（tools/）

### 工具注册机制

```python
class Tool:
    name: str              # 工具名
    description: str       # 描述（给 LLM 看）
    func: Callable         # 执行函数
    parameters_hint: str   # 参数说明

class ToolRegistry:
    def register(tool)     # 注册工具
    def get(name)          # 按名查找
    def get_tools_description()  # 格式化所有工具描述（注入 Prompt）
```

### 4 个工具详情

#### ① 营养查询（nutrition_tool.py）
```
输入: "五花肉 200g"
输出: 五花肉 (200g): 热量 1026.0kcal, 蛋白质 13.4g, 脂肪 105.8g, 碳水 1.2g
```
- 内置 30+ 种食材的每 100g 营养数据
- 模糊匹配食材名（"鸡胸" 匹配 "鸡胸肉"）
- 按重量等比计算

#### ② 单位换算（unit_converter.py）
```
输入: "500g等于多少斤"
输出: 500克(g) = 1.0斤
```
- 支持：克、斤、两、kg、磅、盎司、ml、升、杯、汤匙、茶匙
- 特殊烹饪换算："1汤匙生抽 ≈ 15ml / 8g"
- 自动推断目标单位（g→斤，ml→汤匙）

#### ③ 食材替换（ingredient_substitute.py）
```
输入: "没有料酒用什么代替"
输出: 料酒的替代方案:
      1. 白葡萄酒 — 比例 1:1 — 效果相近，可直接替换
      2. 啤酒 — 比例 1:1 — 适合炖肉...
```
- 15+ 种食材的替代方案数据库
- 包含替代比例和使用说明

#### ④ 计算器（calculator.py）
```
输入: "3+5*2"
输出: 计算结果: 3+5*2 = 13
```
- 安全计算：正则白名单 `^[\d\s+\-*/.()]+$`，防止代码注入
- 支持四则运算和括号

---

## 四、完整调用流程

用户在 Streamlit 界面输入 "宫保鸡丁怎么做" 后的完整流程：

```
用户输入: "宫保鸡丁怎么做"
    │
    ▼
[1] 指代消解 → 无指代，保持不变
    │
    ▼
[2] Query Decomposition → 无需拆解（单一意图）
    │
    ▼
[3] Query Router → "detail"（需要详细做法）
    │
    ▼
[4] Query Rewriter → 无需重写（已足够具体）
    │
    ▼
[5] 混合检索
    ├── FAISS 向量检索 top-5
    ├── BM25 关键词检索 top-5
    └── RRF 融合 → top-5
    │
    ▼
[6] Self-RAG 质量审查
    ├── 评分: relevant=4, ambiguous=1, irrelevant=0
    ├── 质量分 = 4/5 = 0.8 > 0.33
    └── 通过，无需重试
    │
    ▼
[7] Parent Document 还原
    ├── child chunk → parent_id → 完整菜谱
    └── 按匹配 chunk 数排序
    │
    ▼
[8] 生成答案（step_by_step 模式）
    ├── 菜品介绍
    ├── 所需食材
    ├── 制作步骤
    └── 制作技巧
    │
    ▼
[9] 答案反思
    ├── 提取声明 → 逐条验证
    ├── 忠实度 = 0.85 > 0.7
    └── 通过
    │
    ▼
[10] 记录对话 → ConversationManager
    │
    ▼
返回答案给用户
```

---

## 五、评估体系

### 5.1 本地离线评估（eval_rag.py）

**三层指标体系：**

| 层级 | 指标 | 含义 | 目标值 |
|------|------|------|--------|
| 检索质量 | Hit Rate@K | 正确文档是否在 top-K | ≥ 0.85 |
| | MRR | 第一个正确结果的倒数排名 | ≥ 0.75 |
| | NDCG@K | 排序质量（考虑位置权重） | ≥ 0.70 |
| | Precision@K | top-K 中相关文档比例 | ≥ 0.50 |
| | Recall@K | 相关文档被检索到的比例 | ≥ 0.80 |
| 生成质量 | Faithfulness | 答案声明是否有文档支撑 | ≥ 0.70 |
| | Answer Relevance | 答案是否针对问题 | ≥ 0.75 |
| | Completeness | 答案是否完整 | ≥ 7/10 |
| | Accuracy | 答案是否准确 | ≥ 7/10 |
| | Usefulness | 答案是否有用 | ≥ 7/10 |
| 端到端 | Dish Accuracy | 答案是否提到正确菜品 | ≥ 0.80 |
| | Component Coverage | 是否包含食材/步骤等 | ≥ 0.70 |
| | Latency | 单次查询耗时 | < 5s |

**测试集：** 40 条查询，覆盖 6 类场景：
- simple_lookup（12 条）：直接菜品查询
- category_recommend（6 条）：分类推荐
- multi_intent（6 条）：多意图复合查询
- vague（6 条）：模糊查询
- tool_required（5 条）：需要工具调用
- edge_case（5 条）：边界情况（错字、超域）

### 5.2 LangSmith 在线评估（langsmith_eval.py）

- 测试集上传为 LangSmith Dataset
- `@traceable` 装饰器自动记录每次调用的 trace
- 9 个 Evaluator 自动评分
- 结果在 LangSmith Dashboard 可视化，支持实验对比

---

## 六、关键设计模式总结

| 模式 | 说明 |
|------|------|
| **Parent-Child 文档模型** | 小块精确检索，大块完整生成 |
| **RRF 混合检索** | 稠密向量 + 稀疏 BM25，无需训练重排模型 |
| **Self-RAG 质量循环** | 检索→评分→不合格则重试 |
| **声明级忠实度验证** | 提取每条声明逐个验证，而非整体判断 |
| **反思-重生成循环** | 生成→验证→不合格带反馈重生成 |
| **ReAct 上下文注入** | Agent 启动前注入检索结果作为 Observation |
| **5-Agent 流水线** | Planner→Retriever→Tool→Generator→Critic |
| **对话过滤继承** | "换一个" 自动继承上一轮的分类/难度过滤 |
| **工具安全** | 计算器正则白名单，防止 eval() 注入 |
