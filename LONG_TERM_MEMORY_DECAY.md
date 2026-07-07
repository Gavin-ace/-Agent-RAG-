# 长期记忆 — 时间衰退策略设计文档

## 一、概述

本系统的长期记忆模块 (`rag_modules/long_term_memory.py`) 实现了**基于指数衰退的时间感知记忆管理**。核心思想：记忆不是永恒的——越久远的记忆权重越低，超过阈值后自动清除。

### 设计动机

| 问题 | 传统方案 | 时间衰退方案 |
|------|----------|--------------|
| 旧对话干扰当前回答 | 手动设 max_history 截断 | 新鲜度自动降权，过期自动清除 |
| 用户偏好随时间变化 | 全量保留，无法区分新旧 | 偏好衰退慢（半衰期35天），对话衰退快（半衰期7天） |
| 检索结果偏向旧记忆 | 按时间排序 or 无处理 | `final_score = α·similarity + (1-α)·freshness` |

---

## 二、数学模型

### 2.1 指数衰退公式

```
freshness(t) = e^(-λ · age_days)
```

| 符号 | 含义 | 取值 |
|------|------|------|
| `λ` (lambda) | 衰退率，越大衰减越快 | 按记忆类型不同 |
| `age_days` | 记忆存在天数 = (当前时间 - 创建时间) / 86400 | ≥ 0 |
| `freshness` | 新鲜度分数 | 范围 [0, 1]，1=刚创建，趋近0=很久以前 |

### 2.2 半衰期

半衰期 = 新鲜度降到 0.5 所需天数：

```
half_life = ln(2) / λ ≈ 0.693 / λ
```

### 2.3 衰退曲线

```
freshness
  1.0 ┤●
      │ ╲
  0.8 ┤  ╲  conversation (λ=0.1, 半衰期~7天)
      │   ╲
  0.6 ┤    ╲
      │     ╲
  0.5 ┤------╲-----------  ← 半衰期线
      │       ╲
  0.4 ┤        ╲
      │         ╲____
  0.2 ┤              ╲____
      │                   ╲________
  0.0 ┤──────────────────────────────→ age (days)
      0    7    14   21   28   35

freshness
  1.0 ┤●
      │ ╲
  0.8 ┤  ╲
      │   ╲  preference (λ=0.02, 半衰期~35天)
  0.6 ┤    ╲
      │     ╲
  0.5 ┤------╲-----------  ← 半衰期线
      │       ╲
  0.4 ┤        ╲
      │         ╲
  0.2 ┤          ╲____
      │               ╲________
  0.0 ┤──────────────────────────────────→ age (days)
      0    35   70   105  140  175
```

---

## 三、配置参数

### 3.1 衰退率 (DECAY_RATES)

```python
DECAY_RATES = {
    "conversation": 0.1,    # 对话记忆: 半衰期 ~7 天
    "preference":   0.02,   # 偏好记忆: 半衰期 ~35 天
    "system":       0.0,    # 系统占位: 不衰退
}
```

| 记忆类型 | λ | 半衰期 | 设计意图 |
|----------|---|--------|----------|
| `conversation` | 0.1 | ~7 天 | 对话上下文时效性强，一周后基本无参考价值 |
| `preference` | 0.02 | ~35 天 | 用户偏好相对稳定，保留更久 |
| `system` | 0.0 | ∞ | 系统初始化占位，永不衰退 |

### 3.2 过期阈值 (FRESHNESS_THRESHOLDS)

```python
FRESHNESS_THRESHOLDS = {
    "conversation": 0.05,   # ~30天后过期  (e^(-0.1*30) ≈ 0.05)
    "preference":   0.10,   # ~115天后过期 (e^(-0.02*115) ≈ 0.10)
    "system":       0.0,    # 永不过期
}
```

**推导过程：**
```
conversation: freshness < 0.05 时过期
  → e^(-0.1 * age) < 0.05
  → -0.1 * age < ln(0.05)
  → age > -ln(0.05) / 0.1
  → age > 29.96 ≈ 30 天

preference: freshness < 0.10 时过期
  → e^(-0.02 * age) < 0.10
  → age > -ln(0.10) / 0.02
  → age > 115.13 ≈ 115 天
```

### 3.3 检索权重 (RETRIEVE_ALPHA)

```python
RETRIEVE_ALPHA = 0.7  # similarity_weight, (1-alpha) = freshness_weight
```

| 参数 | 值 | 含义 |
|------|----|------|
| α (alpha) | 0.7 | 语义相似度权重 |
| 1-α | 0.3 | 新鲜度权重 |

> **调参建议：** α 越大越"按内容匹配"，越小越"偏好新鲜记忆"。对于食谱问答场景，内容相关性更重要，因此 α=0.7 偏向相似度。

---

## 四、核心流程

### 4.1 存储阶段

```
用户对话 (query, answer)
    │
    ├─→ save_conversation()
    │     metadata: {
    │       memory_type: "conversation",
    │       timestamp: time.time(),    ← 记录创建时间
    │       session_id, query, dish_names, route_type
    │     }
    │     → FAISS.add_documents()
    │
    └─→ extract_and_save_preferences()
          │
          ▼ LLM 提取偏好
          ["用户不喜欢辣的食物", "用户偏好素菜"]
          │
          ▼ 去重检查 (similarity_search)
          │
          └─→ save_preference()
                metadata: {
                  memory_type: "preference",
                  timestamp: time.time(),    ← 记录创建时间
                  ...
                }
```

**关键点：** 每条记忆在写入时记录 `timestamp`，作为后续衰退计算的起点。

### 4.2 检索阶段（时间衰退加权）

```
用户查询: "推荐几个清淡的菜"
    │
    ▼
FAISS.similarity_search_with_relevance_scores(query, k*3)
    │
    ▼ 返回 [(doc1, sim1), (doc2, sim2), ...]
    │
    ▼ 对每条记忆计算衰退加权分数
    │
    │   freshness = e^(-λ * age_days)
    │   final_score = α * similarity + (1-α) * freshness
    │
    │   示例:
    │   ┌─────────────────────────────────────────────────────┐
    │   │ doc_a: sim=0.85, age=2天,  freshness=0.82           │
    │   │   final = 0.7*0.85 + 0.3*0.82 = 0.595 + 0.246 = 0.841 │
    │   │                                                     │
    │   │ doc_b: sim=0.90, age=20天, freshness=0.14           │
    │   │   final = 0.7*0.90 + 0.3*0.14 = 0.630 + 0.042 = 0.672 │
    │   │                                                     │
    │   │ doc_c: sim=0.88, age=5天,  freshness=0.61           │
    │   │   final = 0.7*0.88 + 0.3*0.61 = 0.616 + 0.183 = 0.799 │
    │   └─────────────────────────────────────────────────────┘
    │
    ▼ 按 final_score 降序排列
    │
    ▼ 取 top-k，按类型分组
    │
    ├─→ conversations: [...]
    └─→ preferences: [...]
```

**核心代码逻辑（`retrieve` 方法）：**

```python
for doc, sim_score in docs_with_scores:
    mem_type = doc.metadata.get("memory_type", "conversation")
    timestamp = doc.metadata.get("timestamp", time.time())

    freshness = compute_freshness(timestamp, mem_type)

    # 衰退加权最终分数
    final_score = self.alpha * sim_score + (1 - self.alpha) * freshness
```

### 4.3 清理阶段（自动过期）

```
启动时 / 手动调用 cleanup_expired()
    │
    ▼ 遍历 memory_registry 中所有条目
    │
    │  对每条记忆:
    │    freshness = e^(-λ * age_days)
    │    threshold = FRESHNESS_THRESHOLDS[type]
    │
    │    if freshness < threshold:
    │        → 标记为过期，删除
    │    else:
    │        → 保留
    │
    ▼ 用存活记忆重建 FAISS 索引
    │
    ▼ 持久化到磁盘
```

**清理时机：**
- **自动清理：** `LongTermMemory.__init__()` → `_load_or_create()` → `cleanup_expired()`
- **手动清理：** 调用 `cleanup_expired()` 方法

**清理效果示例（conversation 类型，λ=0.1）：**

| 创建时间 | age_days | freshness | threshold=0.05 | 状态 |
|----------|----------|-----------|----------------|------|
| 1天前 | 1 | 0.905 | 0.05 | ✅ 保留 |
| 7天前 | 7 | 0.497 | 0.05 | ✅ 保留 |
| 14天前 | 14 | 0.247 | 0.05 | ✅ 保留 |
| 21天前 | 21 | 0.122 | 0.05 | ✅ 保留 |
| 30天前 | 30 | 0.050 | 0.05 | ❌ 过期 (边界) |
| 45天前 | 45 | 0.011 | 0.05 | ❌ 过期 |

---

## 五、存储架构

```
memory_store/
├── index.faiss              # FAISS 向量索引
├── index.pkl                # FAISS 元数据
└── memory_registry.json     # 元数据注册表（弥补 FAISS 不能遍历的缺陷）
```

### 元数据注册表结构

```json
[
  {
    "id": "conv_a1b2c3d4",
    "text": "用户问: 宫保鸡丁怎么做\n系统答: 宫保鸡丁是一道...",
    "metadata": {
      "memory_type": "conversation",
      "timestamp": 1748500000.0,
      "session_id": "f8a3b2c1",
      "query": "宫保鸡丁怎么做",
      "dish_names": "[\"宫保鸡丁\"]",
      "route_type": "detail"
    }
  },
  {
    "id": "pref_e5f6g7h8",
    "text": "用户偏好: 用户不喜欢辣的食物",
    "metadata": {
      "memory_type": "preference",
      "timestamp": 1748400000.0,
      "session_id": "f8a3b2c1",
      "preference": "用户不喜欢辣的食物"
    }
  }
]
```

> **为什么需要 registry？** FAISS 本身只支持向量检索，不支持遍历所有文档。清理过期记忆时需要遍历全部条目逐一检查 freshness，因此维护了一个 JSON 注册表作为"全量索引"。

---

## 六、上下文注入

检索到的记忆以文本形式注入到 LLM prompt 中：

```
【用户偏好】
- 用户不喜欢辣的食物
- 用户偏好清淡口味

【相关历史对话】
- 用户问: 宫保鸡丁怎么做
  系统答: 宫保鸡丁需要鸡肉200g、花生50g...
- 用户问: 推荐几个素菜
  系统答: 推荐：清炒西兰花、蒜蓉菠菜...
```

---

## 七、统计与监控

`get_stats()` 返回记忆系统的健康状态：

```python
{
    "total": 15,
    "by_type": {
        "conversation": 10,
        "preference": 4,
        "system": 1
    },
    "by_freshness": {
        "fresh": 6,      # freshness >= 0.5（半衰期内）
        "aging": 5,      # 0.05 <= freshness < 0.5（老化但未过期）
        "expired": 4     # freshness < 0.05（已过期，等待清理）
    },
    "decay_config": {
        "conversation_half_life_days": 6.9,
        "preference_half_life_days": 34.7,
        "alpha": 0.7
    }
}
```

---

## 八、参数调优指南

### 8.1 衰退率 λ 调优

| 场景 | 建议 λ (conversation) | 建议 λ (preference) | 理由 |
|------|----------------------|---------------------|------|
| 食谱问答（当前） | 0.1 | 0.02 | 对话时效短，偏好相对稳定 |
| 客服系统 | 0.05 | 0.01 | 客户问题周期更长 |
| 新闻问答 | 0.3 | 0.05 | 新闻时效性强，衰退要快 |
| 个人助手 | 0.02 | 0.005 | 偏好极为稳定，对话也需长期保留 |

### 8.2 过期阈值调优

阈值越低 → 记忆保留越久 → 存储越大 → 检索噪声越多
阈值越高 → 记忆清除越快 → 可能丢失有用信息

### 8.3 Alpha 权重调优

```
α = 1.0  → 纯语义相似度，完全忽略时间
α = 0.0  → 纯新鲜度，完全忽略内容相关性
α = 0.7  → 当前默认值，偏向内容相关性
```

---

## 九、与短期记忆的对比

| 维度 | 短期记忆 (ConversationManager) | 长期记忆 (LongTermMemory) |
|------|-------------------------------|--------------------------|
| 生命周期 | 当前会话 | 跨会话持久化 |
| 存储方式 | 内存 list | FAISS 向量索引 + JSON 注册表 |
| 容量 | 最近 5 轮 | 无硬限制（由衰退清理控制） |
| 检索方式 | 遍历历史 | 向量相似度 + 时间衰退加权 |
| 过期机制 | 会话结束即丢失 | 指数衰退，低于阈值自动清除 |
| 核心用途 | 指代消解、过滤继承 | 用户偏好记忆、历史对话召回 |

---

## 十、核心代码清单

| 函数/方法 | 位置 | 职责 |
|-----------|------|------|
| `compute_freshness()` | L49-68 | 计算新鲜度 `e^(-λ·age)` |
| `is_expired()` | L71-83 | 判断是否过期 |
| `save_conversation()` | L221-252 | 保存对话记忆（含 timestamp） |
| `save_preference()` | L254-284 | 保存偏好记忆（自动去重） |
| `retrieve()` | L302-369 | 衰退加权检索 `α·sim + (1-α)·fresh` |
| `cleanup_expired()` | L375-416 | 清理过期记忆并重建索引 |
| `_rebuild_index()` | L418-448 | 用存活记忆重建 FAISS |
| `get_stats()` | L506-542 | 返回衰退状态统计 |
| `get_memory_context()` | L481-500 | 格式化记忆为 prompt 上下文 |
