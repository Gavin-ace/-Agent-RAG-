# 求职简历撰写指南 — Agent/RAG 开发岗

> 本文档汇总了项目「尝尝咸淡 RAG 系统」在求职简历中的写法、面试追问预判和技能关键词。
> 根据投递岗位和个人空间灵活裁剪。

---

## 一、简历项目经历（完整版，适合项目经历栏较宽裕时）

### Agent 增强的 RAG 智能问答系统

**技术栈：** Python、LangChain、FAISS、HuggingFace、Streamlit、智谱 GLM-4

**项目描述：**
设计并实现了一个基于 Multi-Agent 架构的 RAG 问答系统，覆盖从数据处理、索引构建、智能检索到答案生成的完整链路，并集成 6 项 RAG 优化策略。核心工作包括：

- **Multi-Agent 协作架构：** 设计 Planner → Retriever → Tool → Generator → Critic 五角色编排流程。Planner 先分析问题复杂度并决策是否需要检索，Critic 对答案做忠实度/完整性/准确性三维评分，不合格则携带反馈让 Generator 修订，最多迭代 2 轮
- **混合检索方案：** 实现向量检索（FAISS + bge-small-zh）+ BM25 关键词检索 + RRF 重排的三级检索策略，支持元数据过滤（分类/难度），检索 Hit Rate 达 74.3%
- **Self-RAG 质量自审查：** 检索后用 LLM 对每个文档做相关性评分（relevant/ambiguous/irrelevant），整体通过率低于阈值时自动重写查询并重试
- **ReAct 工具推理：** 实现 Thought → Action → Observation 循环，接入营养查询、单位换算、食材替换、计算器 4 个工具，支持多步推理（如查食谱 → 查营养 → 计算热量）
- **Query Decomposition + Answer Reflection：** 复合问题自动拆解为子问题分别处理后合成；生成后提取事实性声明逐条与文档验证，忠实度达 85.1%
- **双层记忆系统：** 短期记忆（滑动窗口 5 轮，指代消解+过滤继承）+ 长期记忆（FAISS 向量持久化，跨会话对话回忆 + LLM 自动提取用户偏好），支持"上次那个菜"类跨会话指代。采用指数衰退策略管理记忆生命周期（对话半衰期 7 天、偏好半衰期 35 天），检索时按 `0.7×相似度 + 0.3×新鲜度` 加权排序，过期记忆自动清除
- **评测体系：** 搭建 100 条覆盖多类场景的评测集，设计检索（Hit Rate/MRR/NDCG）、生成（忠实度/相关性/准确性）、端到端（菜品准确率）三维指标

**项目成果：** 简单查询场景 Hit Rate 100%、忠实度 94.7%；整体答案相关性 84.6%、准确性 83.1%

---

## 二、简历项目经历（压缩版，适合简历空间紧张时）

### Agent 增强的 RAG 智能问答系统

**技术栈：** Python、LangChain、FAISS、HuggingFace、GLM-4、Streamlit

- 设计 Planner/Retriever/Tool/Generator/Critic 五角色 Multi-Agent 协作架构，实现任务规划、条件化检索、工具调用、质量审查的全自动编排
- 实现向量 + BM25 + RRF 混合检索、Self-RAG 检索质量自审查、ReAct 工具推理循环、Query Decomposition 复合问题拆解、Answer Reflection 忠实度验证
- 设计双层记忆系统：短期记忆（滑动窗口，指代消解）+ 长期记忆（FAISS 持久化，跨会话对话回忆 + 用户偏好自动提取），采用指数衰退策略管理记忆生命周期，检索时相似度+新鲜度加权排序
- 搭建多维度评测体系（40 条用例 × 6 类场景），检索 Hit Rate 74.3%，生成忠实度 85.1%，答案相关性 84.6%

---

## 三、不同岗位的侧重点

### 1. 面向 Agent / LLM 应用开发岗（重点）

- Multi-Agent 五角色协作架构设计
- ReAct 工具调用循环实现
- Planner 任务规划与路由决策
- 工具注册中心（ToolRegistry）设计
- Critic 审查-修订迭代机制
- 双层记忆系统（短期滑动窗口 + 长期 FAISS 持久化）

### 2. 面向 RAG / NLP / 大模型应用岗

- RAG 全链路优化（检索质量审查、答案反思、查询重写）
- Self-RAG / CRAG 等学术前沿方法的工程落地
- 混合检索策略（向量 + BM25 + RRF）
- 评测体系建设（多维度指标、分类 breakdown）

### 3. 面向后端 / 全栈工程师

- 模块化架构设计（数据准备/索引构建/检索优化/生成集成 解耦）
- LangChain + FAISS + Streamlit 技术栈
- 向量索引持久化与增量加载
- 父子文档映射（检索子块 → 返回完整父文档）

---

## 四、面试高频追问预判

### 4.1 RAG 链路类

| 问题 | 参考回答 |
|------|---------|
| 你的 chunk 策略是什么？为什么？ | 用 MarkdownHeaderTextSplitter 按 `#/##/###` 分块，保留标题上下文。食谱天然有结构（原料/步骤/技巧），按标题切比固定长度语义更完整。同时维护父子文档映射，检索命中子块后返回完整父文档给 LLM |
| 向量检索和 BM25 分数怎么融合的？ | RRF（Reciprocal Rank Fusion）：每个 doc 的分数 = Σ 1/(k+rank+1)，k=10。两个列表中都出现的 doc 分数叠加，不依赖原始分数尺度，天然融合异构排序 |
| Self-RAG 的重试机制怎么实现的？ | 批量调 LLM 给每个文档打 relevant/ambiguous/irrelevant，计算 relevant 占比作为 overall_score。低于 0.33 时调 LLM 重写查询（更精确的关键词），重新检索后二次评分。最多重试 2 次 |
| 父子文档映射的作用？ | 检索时匹配小 chunk（精度高），生成时送完整父文档（上下文完整）。子块通过 parent_id 关联父文档，多个子块命中同一父文档时按命中次数排序去重 |

### 4.2 Agent 架构类

| 问题 | 参考回答 |
|------|---------|
| Multi-Agent 之间怎么传递上下文？ | 通过 AgentState 对象，每个 Agent 的输出写入 state 的对应字段（plan/retrieval_result/tool_result/generation_result），下游 Agent 从 state 读取。Orchestrator 负责调度，Agent 之间不直接通信 |
| Critic 不合格时怎么让 Generator 修订？ | Critic 返回 issues + suggestions 作为 feedback 文本，Generator 的 `generate_with_feedback` 方法把 feedback 拼入 prompt（"之前的回答存在问题：...请基于反馈重新生成"），重新调 LLM 生成 |
| ReAct 和 Multi-Agent 什么关系？什么时候用哪个？ | ReAct 是单 Agent 多步推理循环，适合需要连续调工具的场景（如查营养→算热量）；Multi-Agent 是多角色分工协作，适合需要质量把控的场景。Planner 根据问题类型路由：tool_required → ReAct，simple_qa → 标准流程 |
| Planner 怎么判断问题类型的？ | 调 LLM 做 few-shot 分类，输出 JSON（query_type/needs_tools/needs_retrieval/complexity）。重点是 needs_retrieval 字段：纯工具问题（单位换算/食材替换）跳过检索，避免无关文档干扰 |
| 为什么纯工具问题要跳过检索？ | 检索到的食谱文档对纯工具问题（如"500g等于多少斤"）没有帮助，反而会占用 context 窗口、增加延迟、可能误导 LLM。Planner 先判断 needs_retrieval，纯工具问题直接进 ReAct 循环调工具 |

### 4.3 记忆系统类

| 问题 | 参考回答 |
|------|---------|
| Agent 的记忆系统怎么设计的？ | 双层架构：①短期记忆 ConversationManager，内存滑动窗口最多 5 轮，用于指代消解和上下文注入，进程结束即丢失 ②长期记忆 LongTermMemory，基于 FAISS 向量持久化，跨会话可用，存储对话记录和用户偏好 |
| 短期和长期记忆怎么配合？ | 每次问答时，短期记忆做指代消解（"那个菜"→"宫保鸡丁"），长期记忆做语义检索召回相关历史（"上次聊过宫保鸡丁"）和用户偏好（"不吃辣"），两者合并注入 prompt。回答后同时写入两种记忆 |
| 长期记忆怎么存的？ | 每轮对话存为一个 Document（content="用户问:.../系统答:..."，metadata 含 memory_type/timestamp/dish_names），embedding 后写入 FAISS 向量库，持久化到磁盘。下次启动自动加载 |
| 怎么提取用户偏好？ | 每轮对话结束后，调 LLM 做偏好提取（prompt 要求只提取明确表达的偏好），输出 JSON 数组。提取后检查是否已有相同偏好（向量相似度去重），新偏好存入 FAISS |
| 跨会话指代消解怎么实现？ | 用户说"上次那个菜"，短期记忆 history 为空无法消解。此时长期记忆通过向量检索找到相关历史对话（"宫保鸡丁怎么做"），注入 prompt 后 LLM 能理解"上次那个菜"= 宫保鸡丁 |
| 记忆会不会无限膨胀？ | 采用指数衰退策略解决。对话记忆半衰期 7 天（λ=0.1），偏好记忆半衰期 35 天（λ=0.02）。检索时用 `final_score = 0.7×similarity + 0.3×freshness` 加权，让新鲜记忆优先。系统启动时自动清理 freshness 低于阈值的过期记忆（对话 ~30 天、偏好 ~115 天），通过元数据注册表追踪，重建 FAISS 索引实现物理删除 |
| 衰退公式怎么选的？ | 用指数衰减 `freshness = e^(-λ×age_days)`，半衰期 = ln2/λ。对话衰退快是因为用户通常不关心几周前的对话细节；偏好衰退慢是因为饮食偏好是长期稳定的。α=0.7 让相似度主导排序，但太旧的记忆会被新鲜记忆自然挤下去 |
| 为什么不直接用向量数据库的 TTL？ | FAISS 本身不支持 TTL 或文档删除。解决方案是维护一个 sidecar JSON 注册表记录所有记忆的元数据（type/timestamp），清理时遍历注册表，用存活记忆重建 FAISS 索引。这种模式也适用于其他不支持原生删除的向量库 |

### 4.4 时间衰退策略深度详解

> 本节为记忆系统中时间衰退机制的完整技术拆解，覆盖数学模型、参数设计、核心流程和调优策略，供面试深入追问时使用。

#### 4.4.1 核心数学模型

**指数衰退公式：**
```
freshness(t) = e^(-λ × age_days)
```
- `λ`（衰退率）：越大衰减越快，按记忆类型不同取值
- `age_days`：记忆存在天数 = (当前时间 - 创建时间) / 86400
- `freshness`：新鲜度分数，范围 [0, 1]，1=刚创建，趋近 0=很久以前

**半衰期公式：**
```
half_life = ln(2) / λ ≈ 0.693 / λ
```

**衰退曲线示意：**
```
freshness
  1.0 ┤●                          ● = conversation (λ=0.1)
      │ ╲                         ○ = preference   (λ=0.02)
  0.8 ┤  ╲
      │   ╲
  0.6 ┤    ╲  ○
      │     ╲  ╲
  0.5 ┤------╲--╲--------  ← 半衰期线
      │       ╲  ╲
  0.4 ┤        ╲  ╲
      │         ╲  ╲____
  0.2 ┤              ╲____○________
  0.0 ┤──────────────────────────→ age (days)
      0    7   14  21  28  35
```

#### 4.4.2 三组关键配置参数

**① 衰退率 λ（DECAY_RATES）**

| 记忆类型 | λ | 半衰期 | 设计意图 |
|----------|---|--------|----------|
| `conversation` | 0.1 | ~7 天 | 对话上下文时效性强，一周后基本无参考价值 |
| `preference` | 0.02 | ~35 天 | 用户偏好相对稳定（如"不吃辣"），保留更久 |
| `system` | 0.0 | ∞ | 系统初始化占位，永不衰退 |

**② 过期阈值（FRESHNESS_THRESHOLDS）**

| 记忆类型 | 阈值 | 过期天数 | 推导 |
|----------|------|----------|------|
| `conversation` | 0.05 | ~30 天 | e^(-0.1×30) ≈ 0.05 |
| `preference` | 0.10 | ~115 天 | e^(-0.02×115) ≈ 0.10 |
| `system` | 0.0 | 永不过期 | — |

**③ 检索权重 α（RETRIEVE_ALPHA）**

```
final_score = α × similarity + (1-α) × freshness
            = 0.7 × similarity + 0.3 × freshness
```
- α=0.7：语义相似度主导（食谱场景内容相关性更重要）
- 1-α=0.3：新鲜度辅助（太旧的记忆被自然挤下去）
- 调参方向：α 越大越"按内容匹配"，越小越"偏好新鲜记忆"

#### 4.4.3 三个核心流程

**流程一：存储阶段 — 记录时间戳**
```
用户对话 (query, answer)
    ├─→ save_conversation()
    │     metadata = {memory_type: "conversation", timestamp: time.time(), ...}
    │     → FAISS.add_documents()
    │
    └─→ extract_and_save_preferences()
          LLM 提取偏好 → 向量去重 → save_preference()
          metadata = {memory_type: "preference", timestamp: time.time(), ...}
```
关键：每条记忆写入时记录 `timestamp`，作为衰退计算起点。

**流程二：检索阶段 — 衰退加权排序**
```
FAISS.similarity_search(query, k×3)
    │
    ▼ 对每条记忆计算加权分数
    │
    │  freshness = e^(-λ × age_days)
    │  final_score = 0.7 × similarity + 0.3 × freshness
    │
    │  示例:
    │  ┌──────────────────────────────────────────────────┐
    │  │ doc_a: sim=0.85, age=2天,  freshness=0.82        │
    │  │   final = 0.7×0.85 + 0.3×0.82 = 0.841  ← 排名第1│
    │  │                                                  │
    │  │ doc_b: sim=0.90, age=20天, freshness=0.14        │
    │  │   final = 0.7×0.90 + 0.3×0.14 = 0.672  ← 排名第3│
    │  │                                                  │
    │  │ doc_c: sim=0.88, age=5天,  freshness=0.61        │
    │  │   final = 0.7×0.88 + 0.3×0.61 = 0.799  ← 排名第2│
    │  └──────────────────────────────────────────────────┘
    │
    ▼ 按 final_score 降序 → 取 top-k → 按类型分组返回
```
注意：doc_b 虽然相似度最高(0.90)，但因太旧(20天)被新鲜的 doc_a 和 doc_c 超越。

**流程三：清理阶段 — 过期自动清除**
```
启动时自动执行 cleanup_expired()
    │
    ▼ 遍历 memory_registry 全部条目
    │
    │  freshness = e^(-λ × age_days)
    │  if freshness < threshold → 标记过期
    │
    ▼ 用存活记忆重建 FAISS 索引（物理删除）
    ▼ 持久化到磁盘
```

清理效果（conversation, λ=0.1）：

| 创建时间 | age_days | freshness | 阈值=0.05 | 状态 |
|----------|----------|-----------|-----------|------|
| 1天前 | 1 | 0.905 | 0.05 | ✅ 保留 |
| 7天前 | 7 | 0.497 | 0.05 | ✅ 保留 |
| 14天前 | 14 | 0.247 | 0.05 | ✅ 保留 |
| 30天前 | 30 | 0.050 | 0.05 | ❌ 过期 |
| 45天前 | 45 | 0.011 | 0.05 | ❌ 过期 |

#### 4.4.4 存储架构与注册表设计

```
memory_store/
├── index.faiss              # FAISS 向量索引
├── index.pkl                # FAISS 元数据
└── memory_registry.json     # 元数据注册表（sidecar 模式）
```

**为什么需要注册表？** FAISS 本身只支持向量检索，不支持遍历所有文档或按条件删除。清理过期记忆时需要遍历全部条目逐一检查 freshness，因此维护一个 JSON 注册表作为"全量索引"：

```json
[
  {
    "id": "conv_a1b2c3d4",
    "text": "用户问: 宫保鸡丁怎么做\n系统答: ...",
    "metadata": {
      "memory_type": "conversation",
      "timestamp": 1748500000.0,
      "session_id": "f8a3b2c1",
      "query": "宫保鸡丁怎么做",
      "dish_names": "[\"宫保鸡丁\"]"
    }
  }
]
```

清理流程：遍历注册表 → 过滤掉过期条目 → 用存活条目的 text 重建 FAISS → 写回磁盘。这种 sidecar 注册表模式也适用于其他不支持原生删除的向量库（如早期版本的 Pinecone、ChromaDB）。

#### 4.4.5 参数调优指南

**衰退率 λ 调优：**

| 场景 | λ (conversation) | λ (reference) | 理由 |
|------|------------------|---------------|------|
| 食谱问答（当前） | 0.1 | 0.02 | 对话时效短，偏好相对稳定 |
| 客服系统 | 0.05 | 0.01 | 客户问题周期更长 |
| 新闻问答 | 0.3 | 0.05 | 新闻时效性强，衰退要快 |
| 个人助手 | 0.02 | 0.005 | 偏好极为稳定，对话也需长期保留 |

**Alpha 权重调优：**
- α=1.0 → 纯语义相似度，完全忽略时间（适合知识库类场景）
- α=0.0 → 纯新鲜度，完全忽略内容（适合新闻流场景）
- α=0.7 → 当前默认值，内容主导+时间辅助（适合问答类场景）

**过期阈值调优：**
- 阈值越低 → 记忆保留越久 → 存储越大 → 检索噪声越多
- 阈值越高 → 记忆清除越快 → 可能丢失有用信息

#### 4.4.6 与短期记忆的对比

| 维度 | 短期记忆 (ConversationManager) | 长期记忆 (LongTermMemory) |
|------|-------------------------------|--------------------------|
| 生命周期 | 当前会话 | 跨会话持久化 |
| 存储方式 | 内存 list | FAISS 向量索引 + JSON 注册表 |
| 容量 | 最近 5 轮 | 无硬限制（由衰退清理控制） |
| 检索方式 | 遍历历史 | 向量相似度 + 时间衰退加权 |
| 过期机制 | 会话结束即丢失 | 指数衰退，低于阈值自动清除 |
| 核心用途 | 指代消解、过滤继承 | 用户偏好记忆、历史对话召回 |

#### 4.4.7 面试追问预判（衰退专题）

| 问题 | 参考回答 |
|------|---------|
| 为什么选指数衰退而不是线性衰退？ | 指数衰退更符合记忆遗忘规律——艾宾浩斯遗忘曲线也是指数型的。线性衰退会导致"一刀切"，无法体现近期记忆的高价值和远期记忆的快速贬值。另外指数函数的半衰期概念直觉好理解，方便跟面试官沟通参数含义 |
| 半衰期 7 天和 35 天怎么定的？ | 基于场景推断：食谱对话通常围绕当次做饭需求，一周后参考价值大幅下降；而饮食偏好（不吃辣、对花生过敏）是长期稳定的，一个月内都应保留。如果做客服系统，对话半衰期会设更长（14-30天） |
| 检索加权公式里 α=0.7 会不会让太旧但高度相关的记忆排不到前面？ | 会的，这正是设计意图。如果一条记忆已经过了半衰期（freshness<0.5），即使相似度满分(1.0)，final_score 也只有 0.7×1.0+0.3×0.5=0.85；而一条刚创建(freshness=1.0)且相似度中等(0.6)的记忆得分 0.7×0.6+0.3×1.0=0.72。所以高度相关的旧记忆仍然能排在中等相关的新记忆前面，只是不会排在高度相关的新记忆前面 |
| 清理过期记忆时怎么处理 FAISS 不支持删除的问题？ | 维护一个 sidecar JSON 注册表记录所有记忆的元数据。清理时遍历注册表，过滤掉过期条目，用存活条目的 text 重新构建一个全新的 FAISS 索引替换旧的。相当于"逻辑删除→物理重建"。缺点是重建有 IO 开销，但只在启动时执行一次，可接受 |
| 衰退策略有什么局限性？ | 三个：①衰退率是全局固定的，无法区分"重要对话"和"闲聊"——解决方案可以引入访问频率反馈，被检索到的记忆刷新时间戳 ②只考虑了时间维度，没有考虑记忆之间的关联——解决方案可以引入记忆图谱 ③重建索引的 O(n) 开销——如果记忆量级到百万，需要换支持原生删除的向量库（如 Milvus、Qdrant） |

### 4.5 工程实践类

| 问题 | 参考回答 |
|------|---------|
| 评测指标怎么设计的？ | 三层：检索层（Hit Rate/MRR/NDCG/Recall，与 expected_docs 对比）、生成层（LLM 评估忠实度/相关性/完整性/准确性）、端到端层（答案中是否提到正确菜品名）。6 类场景分类 breakdown，定位薄弱环节 |
| 延迟怎么优化的？ | 当前每条查询含 5-10 次 LLM 调用。优化方向：①反思阶段批量验证声明替代逐条调用 ②用小模型做评分/路由，大模型只做生成 ③并行调用无依赖的 Agent 步骤 |
| 做这个项目最大的技术挑战？ | 两个：①模糊查询检索差（"想吃点清淡的"）→ 通过 Self-RAG 查询重写缓解，但根本解决需要更好的 Embedding 或查询扩展 ②答案幻觉 → 通过 Claim-level 忠实度验证（提取声明→逐条与文档比对），将幻觉率显著降低 |
| 为什么选 bge-small-zh？ | 中文场景下效果好、模型小（~90MB）推理快、支持本地部署无外部依赖。生产环境可升级 bge-large 或用 OpenAI text-embedding-3 |
| 遇到检索不到的情况怎么办？ | 三道防线：①Self-RAG 质量审查触发重试（重写查询）②混合检索兜底（向量不行靠 BM25）③最终仍无结果时诚实回复"未找到相关信息"，不让 LLM 编造 |

### 4.6 LangSmith 评测指标计算详解

> 本节逐个拆解系统中 9 个 LangSmith 评估器的计算公式、数据来源和评分逻辑，供面试深入追问。

#### 整体架构

评测分为三层，共 9 个指标：

```
┌─────────────────────────────────────────────────────────┐
│  检索层 (Retrieval)    │  生成层 (Generation)  │  端到端 (E2E)  │
│  ─────────────────     │  ──────────────────   │  ────────────  │
│  eval_hit_rate         │  eval_faithfulness    │  eval_dish_    │
│  eval_mrr              │  eval_answer_         │    accuracy    │
│  eval_ndcg             │    relevance          │  eval_component│
│  eval_recall           │  eval_completeness    │    _coverage   │
└─────────────────────────────────────────────────────────┘

数据流:
  target_fn(inputs) → RAGSystem.ask_question(query)
       ↓
  返回 {answer, retrieved_doc_names, context_docs_summary}
       ↓
  各 evaluator 独立评分 → LangSmith Dashboard 可视化
```

#### 一、检索层指标（4 个）

所有检索指标共享同一组输入数据：
- `retrieved_doc_names`：系统检索到的去重菜品名列表（按 FAISS 返回顺序排列）
- `expected_docs`：测试集中标注的正确菜品名列表
- `k = 5`（top_k 取值）

**① Hit Rate@K — 检索命中率**

```python
def hit_rate_at_k(retrieved, expected, k=5):
    top_k = retrieved[:k]
    for name in top_k:
        if name in set(expected):
            return 1.0   # 只要命中一个就算 1
    return 0.0            # 一个都没命中算 0
```

- **含义：** top-K 结果中是否至少包含一个正确文档
- **取值：** 0 或 1（二值），全部用例取平均得到整体 Hit Rate
- **特点：** 最宽松的指标——只要"找到了"就得满分，不关心排第几、找到几个

```
示例:
  expected = ["宫保鸡丁"]
  retrieved = ["鸡蛋羹", "宫保鸡丁", "地三鲜"]
  → top-3 中有 "宫保鸡丁" → hit_rate = 1.0

  expected = ["宫保鸡丁"]
  retrieved = ["鸡蛋羹", "地三鲜", "西红柿炒鸡蛋"]
  → top-3 中没有 "宫保鸡丁" → hit_rate = 0.0
```

**② MRR — 平均倒数排名**

```python
def mrr(retrieved, expected):
    for i, name in enumerate(retrieved):
        if name in set(expected):
            return 1.0 / (i + 1)   # 第一个命中文档的倒数排名
    return 0.0
```

- **含义：** 第一个正确结果排在第几位
- **取值：** 1/1=1.0, 1/2=0.5, 1/3=0.33, 1/4=0.25, 1/5=0.2, 未命中=0
- **特点：** 只关心"第一个正确结果"的排名，后续正确结果不加分

```
示例:
  expected = ["宫保鸡丁"]
  retrieved = ["宫保鸡丁", "鸡蛋羹", "地三鲜"]
  → 第 1 个就是 → MRR = 1/1 = 1.0

  expected = ["宫保鸡丁"]
  retrieved = ["鸡蛋羹", "宫保鸡丁", "地三鲜"]
  → 第 2 个才是 → MRR = 1/2 = 0.5
```

**③ NDCG@K — 归一化折损累积增益**

```python
def ndcg_at_k(retrieved, expected, k=5):
    top_k = retrieved[:k]
    expected_set = set(expected)

    # DCG: 命中的文档按位置折损累加
    dcg = 0.0
    for i, name in enumerate(top_k):
        rel = 1.0 if name in expected_set else 0.0
        dcg += rel / log2(i + 2)          # 位置越靠后，贡献越小

    # IDCG: 理想排序下的 DCG（所有正确文档排在最前面）
    n_ideal = min(k, len(expected_set))
    idcg = sum(1.0 / log2(i + 2) for i in range(n_ideal))

    return dcg / idcg  # 归一化到 0~1
```

- **含义：** 衡量排序质量——正确文档是否排在靠前的位置
- **折损因子：** `1/log₂(i+2)`，第 1 位权重=1.0，第 2 位=0.631，第 3 位=0.5，第 4 位=0.431，第 5 位=0.387
- **特点：** 比 MRR 更全面——考虑所有正确文档的位置，而不只是第一个

```
示例:
  expected = ["宫保鸡丁", "鸡蛋羹"]
  retrieved = ["宫保鸡丁", "地三鲜", "鸡蛋羹"]

  DCG  = 1/log₂(2) + 0/log₂(3) + 1/log₂(4) = 1.0 + 0 + 0.5 = 1.5
  IDCG = 1/log₂(2) + 1/log₂(3)                = 1.0 + 0.631  = 1.631
  NDCG = 1.5 / 1.631 = 0.920

  如果 retrieved = ["地三鲜", "宫保鸡丁", "鸡蛋羹"]:
  DCG  = 0/log₂(2) + 1/log₂(3) + 1/log₂(4) = 0 + 0.631 + 0.5 = 1.131
  NDCG = 1.131 / 1.631 = 0.693  ← 排序差了，NDCG 明显下降
```

**④ Recall@K — 召回率**

```python
def recall_at_k(retrieved, expected, k=5):
    top_k = retrieved[:k]
    hits = sum(1 for name in top_k if name in set(expected))
    return hits / len(set(expected))
```

- **含义：** top-K 结果中覆盖了多少比例的正确文档
- **取值：** 0~1，分母是 expected 的总数
- **特点：** 关心"覆盖率"——expected 有 3 个文档，召回 2 个就是 0.67

```
示例:
  expected = ["宫保鸡丁", "鸡蛋羹", "地三鲜"]
  retrieved = ["宫保鸡丁", "鸡蛋羹", "红烧肉"]
  → 命中 2 个 / expected 3 个 = Recall = 0.667
```

#### 二、生成层指标（3 个）

**⑤ Faithfulness — 忠实度（LLM-as-Judge）**

核心思路：**Claim-level 验证**——把答案拆成一条条声明，逐条与文档比对。

```
生成的答案: "宫保鸡丁需要鸡肉200g、花生50g、辣椒30g，难度简单"
                    │
                    ▼ Step 1: LLM 提取声明 (CRAGGrader.claim_extraction_prompt)
  声明1: "宫保鸡丁需要鸡肉200g"
  声明2: "需要花生50g"
  声明3: "需要辣椒30g"
  声明4: "难度简单"
                    │
                    ▼ Step 2: 逐条验证 (CRAGGrader.fact_check_prompt)
  声明1 → 文档中有 → supported=true  ✓
  声明2 → 文档中有 → supported=true  ✓
  声明3 → 文档中是15g → supported=false ✗
  声明4 → 文档中是★★★(中等) → supported=false ✗
                    │
                    ▼ Step 3: 计算分数
  faithfulness = supported_count / total_claims = 2/4 = 0.50
```

- **评估器实现：** `eval_faithfulness` → 调用 `CRAGGrader.check_faithfulness(answer, context_docs)`
- **LLM 调用次数：** 1 次（提取声明）+ N 次（逐条验证），N=声明条数
- **阈值：** 低于 0.7 触发答案重新生成（运行时逻辑，评测时只记分）

**⑥ Answer Relevance — 答案相关性（LLM-as-Judge）**

```python
ANSWER_RELEVANCE_PROMPT = """
请评估以下回答是否准确回应了用户的问题。

用户问题: {question}
生成的回答: {answer}

评估标准:
- 1.0: 回答完全针对问题，提供了准确、有用的信息
- 0.7-0.9: 回答基本针对问题，但有小的遗漏或不够精确
- 0.4-0.6: 回答部分相关，但没有完全解决问题
- 0.0-0.3: 回答与问题不相关或完全错误

只返回 JSON: {{"score": 0.85, "reason": "简要说明"}}
"""
```

- **评估器实现：** `eval_answer_relevance` → LLM 直接打分 → `parse_answer_relevance_response()` 解析 JSON
- **LLM 调用次数：** 1 次
- **特点：** 纯 LLM 主观评分，无硬性规则，依赖 prompt 中的评分标准

**⑦ Completeness — 完整性（LLM-as-Judge）**

```python
# AnswerQualityChecker.check_quality()
quality_prompt = """
请评估以下回答的质量，从三个维度打分（0-10分）:

评估维度:
1. completeness: 回答是否完整地解答了用户问题
2. accuracy: 回答内容是否与参考文档一致
3. usefulness: 回答是否实用、可操作

只返回 JSON:
{{"completeness": 8, "accuracy": 9, "usefulness": 7, "overall": 8, "issues": [...]}}
"""
```

- **评估器实现：** `eval_completeness` → `AnswerQualityChecker.check_quality(query, answer, docs)` → `quality["completeness"] / 10`（归一化到 0~1）
- **LLM 调用次数：** 1 次（三个维度一起评）
- **注意：** 一次 LLM 调用同时产出 completeness/accuracy/usefulness 三个分数，LangSmith 评估器只取 completeness 作为独立指标上报

#### 三、端到端指标（2 个）

**⑧ Dish Accuracy — 菜品名准确率（纯字符串匹配）**

```python
def dish_name_accuracy(answer, expected_dish_names):
    if not expected_dish_names:
        return 1.0
    hits = sum(1 for name in expected_dish_names if name in answer)
    return hits / len(expected_dish_names)
```

- **含义：** 答案中是否提到了正确的菜品名
- **计算：** 逐个检查 expected_dish_names 是否出现在 answer 文本中，命中比例
- **特点：** 纯字符串 `in` 匹配，无 LLM 调用，零成本

```
示例:
  expected = ["宫保鸡丁", "地三鲜"]
  answer = "宫保鸡丁需要鸡肉和花生，地三鲜用茄子土豆青椒"
  → 两个都在 → dish_accuracy = 2/2 = 1.0

  answer = "宫保鸡丁的做法如下..."
  → 只有 1 个 → dish_accuracy = 1/2 = 0.5
```

**⑨ Component Coverage — 组件覆盖率（纯关键词匹配）**

```python
def component_coverage(answer, expected_components):
    result = {}

    # 检查食材关键词
    ingredients = expected_components.get("ingredients", [])
    if ingredients:
        result["ingredients"] = any(ing in answer for ing in ingredients)

    # 检查步骤关键词
    has_steps = expected_components.get("has_steps", False)
    if has_steps:
        step_keywords = ["步骤", "做法", "第", "1.", "2.", "1、", "2、", "首先", "然后", "接着"]
        result["has_steps"] = any(kw in answer for kw in step_keywords)

    # 检查难度关键词
    mentions_difficulty = expected_components.get("mentions_difficulty", False)
    if mentions_difficulty:
        diff_keywords = ["简单", "困难", "难度", "容易", "非常", "中等"]
        result["mentions_difficulty"] = any(kw in answer for kw in diff_keywords)

    # 检查分类关键词
    category = expected_components.get("category")
    if category:
        result["category"] = category in answer

    return result  # {"ingredients": True, "has_steps": True, ...}
```

- **评估器实现：** `eval_component_coverage` → `component_coverage()` → `hit / len(coverage)`（命中维度数 / 总维度数）
- **含义：** 答案是否包含预期的结构化组件（食材、步骤、难度、分类）
- **特点：** 无 LLM 调用，纯关键词匹配

```
示例:
  expected_components = {
      "ingredients": ["鸡肉", "花生", "干辣椒"],
      "has_steps": true,
      "mentions_difficulty": true,
      "category": "荤菜"
  }
  answer = "宫保鸡丁需要鸡肉、花生。步骤：1.切鸡肉 2.炒花生。难度中等，属于荤菜。"

  → ingredients: "鸡肉" in answer → True
  → has_steps: "步骤" in answer → True
  → mentions_difficulty: "难度" in answer → True
  → category: "荤菜" in answer → True
  → coverage = 4/4 = 1.0
```

#### 四、指标总览对照表

| 指标 | 层级 | 计算方式 | LLM 调用 | 取值 | 衡量什么 |
|------|------|----------|----------|------|----------|
| Hit Rate | 检索 | top-K 中是否命中 | 无 | 0/1 | 是否"找到了" |
| MRR | 检索 | 第一个命中文档的 1/rank | 无 | 0~1 | 正确结果排第几 |
| NDCG | 检索 | DCG/IDCG（位置折损） | 无 | 0~1 | 排序质量 |
| Recall | 检索 | 命中数/expected 总数 | 无 | 0~1 | 覆盖率 |
| Faithfulness | 生成 | 声明级验证（提取→逐条比对） | 1+N 次 | 0~1 | 答案是否有文档依据 |
| Answer Relevance | 生成 | LLM 直接打分 | 1 次 | 0~1 | 答案是否针对问题 |
| Completeness | 生成 | LLM 三维度评分 | 1 次 | 0~1 | 答案是否完整 |
| Dish Accuracy | E2E | 菜品名字符串匹配 | 无 | 0~1 | 是否提到正确菜品 |
| Component Coverage | E2E | 关键词匹配 | 无 | 0~1 | 是否有食材/步骤等 |

#### 五、面试追问预判（评测指标专题）

| 问题 | 参考回答 |
|------|---------|
| 为什么用 Hit Rate 而不是 Precision？ | Hit Rate 更适合推荐/检索场景——用户关心的是"有没有找到"，而不是"top-5 里有几个对的"。当 expected_docs 通常只有 1-3 个时，Precision 区分度不大，Hit Rate 的 0/1 直观清晰 |
| MRR 和 NDCG 有什么区别？什么时候用哪个？ | MRR 只看第一个正确结果的排名，适合"只要一个就够"的场景（如问答）；NDCG 看所有正确结果的排名分布，适合"需要多个结果"的场景（如推荐列表）。本系统中简单查询 expected 只有 1 个菜，MRR 和 NDCG 等价；推荐查询 expected 有 3 个菜，NDCG 更能区分排序质量 |
| Faithfulness 为什么用 Claim-level 验证而不是整体判断？ | 整体判断（"这个答案忠实吗"）会让 LLM 倾向于说"是"，因为答案中大部分内容通常是对的。Claim-level 拆解后逐条验证，能精确定位哪句话是幻觉——"宫保鸡丁需要辣椒30g"这种局部错误在整体判断中很容易被忽略。这也是论文 Self-RAG 和 CRAG 的核心思路 |
| Answer Relevance 和 Faithfulness 有什么区别？ | Faithfulness 检查"答案是否忠于文档"（有没有编造），Answer Relevance 检查"答案是否针对问题"（有没有跑题）。一个高忠实度的答案可能答非所问——比如用户问"宫保鸡丁怎么做"，系统回答"鸡蛋羹的做法"，忠实度满分（确实有鸡蛋羹的文档），但相关性为零 |
| Component Coverage 的预期组件从哪来？ | 测试集中每条用例都有 `expected_answer_components` 字段，人工标注了该查询期望答案包含哪些组件。比如"宫保鸡丁怎么做"期望包含食材（鸡肉/花生/干辣椒）、有步骤、提难度、分类是荤菜。不是所有字段都必须——推荐类查询不期望有步骤 |
| 为什么 Completeness 只取一个维度上报 LangSmith？ | AnswerQualityChecker 一次 LLM 调用会返回 completeness/accuracy/usefulness 三个分数。为了 LangSmith Dashboard 的简洁性，每个评估器只上报一个 key。实际上本地 eval_rag.py 会同时记录三个维度，可以在 eval_report.json 中看到完整数据 |

---

## 五、量化数据速查

用于简历和面试中随时引用：

| 维度 | 指标 | 数值 | 说明 |
|------|------|------|------|
| 知识库规模 | 食谱文档 | 323 篇 | HowToCook 开源数据 |
| | 分块数量 | 1764 chunks | Markdown 结构感知分块 |
| | 菜品分类 | 9 类 | 荤菜/素菜/汤品/甜品/早餐/主食/水产/调料/饮品 |
| 检索指标 | Hit Rate | 74.3% | 整体，简单查询 100% |
| | MRR | 54.3% | 正确答案平均排名 |
| | Recall | 61.0% | 整体，简单查询 100% |
| 生成指标 | 忠实度 | 85.1% | 答案基于文档的比例 |
| | 答案相关性 | 84.6% | 答案针对问题的程度 |
| | 准确性 | 83.1% | 答案内容正确性 |
| 评测集 | 测试用例 | 40 条 | 覆盖 6 类场景 |
| 工具数量 | 外部工具 | 4 个 | 营养/换算/替换/计算 |
| Agent 角色 | 协作角色 | 5 个 | Planner/Retriever/Tool/Generator/Critic |
| 记忆系统 | 短期记忆 | 5 轮 | 滑动窗口，内存存储 |
| | 长期记忆 | 无限 | FAISS 持久化，跨会话 |
| | 记忆类型 | 2 种 | 对话记忆(半衰期7天) + 用户偏好(半衰期35天) |
| | 衰退策略 | 指数衰减 | freshness=e^(-λ×days), 检索加权排序 |
| | 自动清理 | 启动时 | 过期记忆从索引物理删除 |

---

## 六、技能关键词

### 简历技能栏

```
RAG, Agent, Multi-Agent, ReAct, Self-RAG, LangChain, 
FAISS, BM25, 向量检索, 混合检索, RRF, 
Prompt Engineering, Query Decomposition, Answer Reflection,
长期记忆, 短期记忆, 对话管理, 用户偏好提取, 时间衰退, 记忆生命周期,
HuggingFace, Embedding, Streamlit, Python, 
LLM应用, 大模型, 智谱GLM, 评测体系
```

### ATS 检索关键词（投简历系统用）

```
RAG / 检索增强生成 / Agent / Multi-Agent / ReAct / 
LangChain / FAISS / 向量数据库 / Embedding / 
大模型应用 / LLM / Prompt Engineering / 
知识库 / 问答系统 / NLP / Python /
长期记忆 / 对话管理 / 记忆系统
```

---

## 七、英文版（供外企或英文简历使用）

### Multi-Agent RAG System for Intelligent Recipe Q&A

**Tech Stack:** Python, LangChain, FAISS, HuggingFace, GLM-4, Streamlit

- Designed a 5-role Multi-Agent architecture (Planner/Retriever/Tool/Generator/Critic) with automated task planning, conditional retrieval, tool invocation, and quality review
- Implemented hybrid retrieval (FAISS vector + BM25 keyword + RRF reranking), Self-RAG retrieval quality self-review, ReAct tool-augmented reasoning loop, Query Decomposition, and Answer Reflection with claim-level faithfulness verification
- Designed a dual-layer memory system: short-term (sliding window for current session context) + long-term (FAISS vector persistence for cross-session conversation recall and automatic user preference extraction), with exponential time decay strategy (conversation half-life 7d, preference half-life 35d) for lifecycle management and weighted retrieval
- Built a multi-dimensional evaluation framework (40 test cases × 6 scenario categories) covering retrieval (Hit Rate 74.3%), generation (faithfulness 85.1%, relevance 84.6%), and end-to-end metrics

---

## 八、项目亮点话术（面试自我介绍用）

> 我做了一个基于 Multi-Agent 架构的 RAG 问答系统。核心亮点是设计了五个 Agent 角色的协作流程——Planner 先分析问题类型，决定要不要检索、用不用工具；Retriever 做混合检索；Tool Agent 调用营养查询、单位换算等工具；Generator 生成答案；Critic 做质量审查，不合格就让 Generator 修订。
>
> 同时我实现了 Self-RAG 的检索质量自审查，以及 Answer Reflection 的忠实度验证——把答案拆成一条条声明，逐条跟文档比对，有幻觉就自动修正。
>
> 记忆方面我设计了双层架构：短期记忆用滑动窗口管理当前会话上下文，长期记忆用 FAISS 向量库持久化对话历史和用户偏好，支持跨会话的记忆召回。为了防止记忆无限膨胀，我实现了指数衰退策略——对话记忆半衰期 7 天、偏好半衰期 35 天，检索时按相似度和新鲜度加权排序，过期记忆自动清除。
>
> 评测方面我搭了 40 条测试集覆盖 6 类场景，简单查询 Hit Rate 100%，整体忠实度 85%，答案相关性 84.6%。
