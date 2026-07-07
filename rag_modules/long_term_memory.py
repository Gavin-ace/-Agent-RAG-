"""
长期记忆模块（带时间衰退策略）
支持跨会话对话记忆和用户偏好记忆
基于 FAISS 向量存储实现持久化
时间衰退: 旧记忆的权重随时间指数衰减，过期记忆自动清除
"""

import os
import json
import time
import math
import uuid
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS

logger = logging.getLogger(__name__)


# ============================================================================
# 时间衰退配置
# ============================================================================

# 衰退率 λ: 越大衰减越快
# freshness = exp(-λ * age_days)
# 半衰期 = ln(2) / λ
DECAY_RATES = {
    "conversation": 0.1,    # 对话记忆: 半衰期 ~7 天
    "preference":   0.02,   # 偏好记忆: 半衰期 ~35 天
    "system":       0.0,    # 系统占位: 不衰退
}

# 新鲜度阈值: 低于此值的记忆被认为"过期"
FRESHNESS_THRESHOLDS = {
    "conversation": 0.05,   # 对话记忆: ~30天后过期 (e^(-0.1*30) ≈ 0.05)
    "preference":   0.10,   # 偏好记忆: ~115天后过期 (e^(-0.02*115) ≈ 0.10)
    "system":       0.0,    # 系统占位: 永不过期
}

# 检索时: 相似度权重 vs 新鲜度权重
RETRIEVE_ALPHA = 0.7  # similarity_weight, (1-alpha) = freshness_weight


def compute_freshness(timestamp: float, memory_type: str = "conversation") -> float:
    """
    计算记忆的新鲜度 (0~1)

    使用指数衰退公式: freshness = exp(-λ * age_days)

    Args:
        timestamp: 记忆创建时间戳
        memory_type: 记忆类型 (conversation/preference/system)

    Returns:
        新鲜度分数 0~1, 1=刚创建, 趋近0=很久以前
    """
    age_seconds = time.time() - timestamp
    age_days = age_seconds / 86400.0

    decay_rate = DECAY_RATES.get(memory_type, 0.1)
    freshness = math.exp(-decay_rate * age_days)

    return max(0.0, min(1.0, freshness))


def is_expired(timestamp: float, memory_type: str = "conversation") -> bool:
    """
    判断记忆是否已过期

    Args:
        timestamp: 记忆创建时间戳
        memory_type: 记忆类型

    Returns:
        True = 已过期, 应该清除
    """
    threshold = FRESHNESS_THRESHOLDS.get(memory_type, 0.05)
    return compute_freshness(timestamp, memory_type) < threshold


class LongTermMemory:
    """
    长期记忆管理器（带时间衰退）

    支持两种记忆类型:
    - conversation: 跨会话的对话 Q&A 记录（衰退快，半衰期7天）
    - preference: 用户偏好（衰退慢，半衰期35天）

    时间衰退策略:
    - 存储时: 记录 timestamp
    - 检索时: final_score = α * similarity + (1-α) * freshness
    - 清理时: freshness < threshold 的记忆自动删除
    """

    def __init__(self, llm, embeddings, save_path: str = "./memory_store",
                 retrieval_k: int = 3, alpha: float = RETRIEVE_ALPHA):
        """
        Args:
            llm: LLM 实例（用于偏好提取）
            embeddings: Embedding 模型
            save_path: 记忆存储路径
            retrieval_k: 每次检索返回的记忆条数
            alpha: 检索时相似度权重 (0~1), (1-alpha)为新鲜度权重
        """
        self.llm = llm
        self.embeddings = embeddings
        self.save_path = save_path
        self.retrieval_k = retrieval_k
        self.alpha = alpha

        self.vectorstore: Optional[FAISS] = None
        self.session_id: str = str(uuid.uuid4())[:8]

        # 元数据注册表 (弥补 FAISS 不能遍历所有文档的缺陷)
        self._registry_path = os.path.join(save_path, "memory_registry.json")
        self._registry: List[Dict[str, Any]] = []  # [{id, text, metadata}, ...]

        # 偏好提取 prompt
        self.preference_extract_prompt = ChatPromptTemplate.from_template("""
请分析以下对话，提取用户的饮食偏好或习惯。只提取用户明确表达或强烈暗示的偏好。

用户问题: {query}
系统回答: {answer}

请返回 JSON 数组，每个元素是一条偏好（不要包含其他内容）:
["偏好1", "偏好2"]

如果没有明确的偏好，返回空数组:
[]

示例:
- 用户问"有没有不辣的菜" → ["用户不喜欢辣的食物"]
- 用户说"我对花生过敏" → ["用户对花生过敏"]
- 用户问"宫保鸡丁怎么做" → []（只是问做法，没有表达偏好）
- 用户问"推荐几个清淡的素菜" → ["用户偏好清淡口味", "用户偏好素菜"]
""")

        self._load_or_create()

    # ========================================================================
    # 初始化 / 持久化
    # ========================================================================

    def _load_or_create(self):
        """加载已有记忆或创建新存储"""
        index_path = Path(self.save_path)

        # 加载元数据注册表
        self._load_registry()

        if (index_path / "index.faiss").exists():
            try:
                self.vectorstore = FAISS.load_local(
                    self.save_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                count = self.vectorstore.index.ntotal if self.vectorstore.index else 0
                logger.info(f"已加载长期记忆: {count} 条记忆")

                # 启动时自动清理过期记忆
                cleaned = self.cleanup_expired()
                if cleaned > 0:
                    logger.info(f"启动时清理了 {cleaned} 条过期记忆")

                return
            except Exception as e:
                logger.warning(f"加载长期记忆失败: {e}，将创建新存储")

        # 创建空的向量存储
        self.vectorstore = FAISS.from_texts(
            texts=["系统初始化占位"],
            embedding=self.embeddings,
            metadatas=[{"memory_type": "system", "timestamp": time.time()}]
        )
        self._registry = [{
            "id": "system_placeholder",
            "text": "系统初始化占位",
            "metadata": {"memory_type": "system", "timestamp": time.time()}
        }]
        self._save()
        logger.info(f"创建新的长期记忆存储: {self.save_path}")

    def _save(self):
        """持久化到磁盘（索引 + 注册表）"""
        Path(self.save_path).mkdir(parents=True, exist_ok=True)
        self.vectorstore.save_local(self.save_path)
        self._save_registry()

    def _load_registry(self):
        """加载元数据注册表"""
        if os.path.exists(self._registry_path):
            try:
                with open(self._registry_path, "r", encoding="utf-8") as f:
                    self._registry = json.load(f)
                logger.info(f"加载记忆注册表: {len(self._registry)} 条记录")
            except Exception as e:
                logger.warning(f"加载注册表失败: {e}")
                self._registry = []
        else:
            self._registry = []

    def _save_registry(self):
        """保存元数据注册表"""
        Path(self.save_path).mkdir(parents=True, exist_ok=True)
        try:
            with open(self._registry_path, "w", encoding="utf-8") as f:
                json.dump(self._registry, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"保存注册表失败: {e}")

    # ========================================================================
    # 保存记忆
    # ========================================================================

    def save_conversation(self, query: str, answer: str,
                          dish_names: List[str] = None,
                          route_type: str = ""):
        """保存一轮对话到长期记忆"""
        answer_summary = answer[:500] + "..." if len(answer) > 500 else answer
        content = f"用户问: {query}\n系统答: {answer_summary}"
        now = time.time()

        doc = Document(
            page_content=content,
            metadata={
                "memory_type": "conversation",
                "timestamp": now,
                "session_id": self.session_id,
                "query": query,
                "dish_names": json.dumps(dish_names or [], ensure_ascii=False),
                "route_type": route_type,
            }
        )

        try:
            self.vectorstore.add_documents([doc])
            # 注册到元数据表
            self._registry.append({
                "id": f"conv_{uuid.uuid4().hex[:8]}",
                "text": content,
                "metadata": doc.metadata,
            })
            self._save()
            logger.info(f"长期记忆: 保存对话 '{query[:30]}...'")
        except Exception as e:
            logger.warning(f"保存对话记忆失败: {e}")

    def save_preference(self, preference: str):
        """保存一条用户偏好（自动去重）"""
        now = time.time()

        # 检查是否已有相同偏好
        existing = self._search_preferences(preference)
        if existing:
            logger.info(f"长期记忆: 偏好已存在，跳过 '{preference}'")
            return

        doc = Document(
            page_content=f"用户偏好: {preference}",
            metadata={
                "memory_type": "preference",
                "timestamp": now,
                "session_id": self.session_id,
                "preference": preference,
            }
        )

        try:
            self.vectorstore.add_documents([doc])
            self._registry.append({
                "id": f"pref_{uuid.uuid4().hex[:8]}",
                "text": f"用户偏好: {preference}",
                "metadata": doc.metadata,
            })
            self._save()
            logger.info(f"长期记忆: 保存偏好 '{preference}'")
        except Exception as e:
            logger.warning(f"保存偏好记忆失败: {e}")

    def _search_preferences(self, query: str, k: int = 3) -> List[Document]:
        """搜索偏好记忆"""
        try:
            docs = self.vectorstore.similarity_search(
                query, k=k,
                filter=lambda meta: meta.get("memory_type") == "preference"
            )
            return [d for d in docs if d.metadata.get("memory_type") == "preference"
                    and "系统初始化" not in d.page_content]
        except Exception:
            return []

    # ========================================================================
    # 检索（带时间衰退加权）
    # ========================================================================

    def retrieve(self, query: str, k: int = None) -> Dict[str, List[str]]:
        """
        检索与当前问题相关的长期记忆（时间衰退加权）

        评分公式: final_score = α * similarity + (1-α) * freshness
        - similarity: FAISS 向量相似度 (归一化到 0~1)
        - freshness: exp(-λ * age_days)

        Args:
            query: 当前用户问题
            k: 返回条数

        Returns:
            {"conversations": [...], "preferences": [...]}
        """
        k = k or self.retrieval_k
        result = {"conversations": [], "preferences": []}

        if not self.vectorstore:
            return result

        try:
            # 用 similarity_search_with_relevance_scores 获取相似度分数
            docs_with_scores = self.vectorstore.similarity_search_with_relevance_scores(
                query, k=k * 3  # 多取一些，衰退后可能不够
            )

            # 计算衰退加权分数并排序
            scored_docs: List[Tuple[Document, float, float]] = []
            for doc, sim_score in docs_with_scores:
                mem_type = doc.metadata.get("memory_type", "conversation")
                timestamp = doc.metadata.get("timestamp", time.time())

                # 过滤系统占位
                if "系统初始化" in doc.page_content:
                    continue

                # 计算新鲜度
                freshness = compute_freshness(timestamp, mem_type)

                # 衰退加权最终分数
                final_score = self.alpha * sim_score + (1 - self.alpha) * freshness

                scored_docs.append((doc, final_score, freshness))

            # 按最终分数降序排列
            scored_docs.sort(key=lambda x: x[1], reverse=True)

            # 取 top-k，按类型分组
            for doc, final_score, freshness in scored_docs:
                mem_type = doc.metadata.get("memory_type", "")

                if len(result["conversations"]) >= k and len(result["preferences"]) >= k:
                    break

                if mem_type == "conversation" and len(result["conversations"]) < k:
                    result["conversations"].append(doc.page_content)
                elif mem_type == "preference" and len(result["preferences"]) < k:
                    result["preferences"].append(doc.page_content)

            if result["conversations"] or result["preferences"]:
                logger.info(f"长期记忆检索: 找到 {len(result['conversations'])} 条对话, "
                           f"{len(result['preferences'])} 条偏好")

        except Exception as e:
            logger.warning(f"长期记忆检索失败: {e}")

        return result

    # ========================================================================
    # 时间衰退清理
    # ========================================================================

    def cleanup_expired(self) -> int:
        """
        清理过期记忆（时间衰退策略）

        对话记忆: freshness < 0.05 → 过期 (~30天)
        偏好记忆: freshness < 0.10 → 过期 (~115天)

        Returns:
            清理掉的记忆条数
        """
        if not self._registry:
            return 0

        now = time.time()
        alive = []
        removed_count = 0

        for entry in self._registry:
            meta = entry.get("metadata", {})
            mem_type = meta.get("memory_type", "conversation")
            timestamp = meta.get("timestamp", now)

            if mem_type == "system":
                alive.append(entry)
                continue

            if is_expired(timestamp, mem_type):
                removed_count += 1
                age_days = (now - timestamp) / 86400
                freshness = compute_freshness(timestamp, mem_type)
                logger.debug(f"清理过期记忆: type={mem_type}, age={age_days:.1f}天, "
                           f"freshness={freshness:.3f}")
            else:
                alive.append(entry)

        if removed_count > 0:
            # 重建索引（只保留未过期的记忆）
            self._rebuild_index(alive)
            logger.info(f"时间衰退清理: 删除 {removed_count} 条过期记忆, "
                       f"剩余 {len(alive)} 条")

        return removed_count

    def _rebuild_index(self, alive_entries: List[Dict[str, Any]]):
        """
        用存活的记忆重建 FAISS 索引

        Args:
            alive_entries: 未过期的记忆条目列表
        """
        if not alive_entries:
            # 全部过期，创建空索引
            self.vectorstore = FAISS.from_texts(
                texts=["系统初始化占位"],
                embedding=self.embeddings,
                metadatas=[{"memory_type": "system", "timestamp": time.time()}]
            )
            self._registry = [{
                "id": "system_placeholder",
                "text": "系统初始化占位",
                "metadata": {"memory_type": "system", "timestamp": time.time()}
            }]
        else:
            texts = [e["text"] for e in alive_entries]
            metadatas = [e["metadata"] for e in alive_entries]

            self.vectorstore = FAISS.from_texts(
                texts=texts,
                embedding=self.embeddings,
                metadatas=metadatas
            )
            self._registry = alive_entries

        self._save()

    # ========================================================================
    # 偏好提取
    # ========================================================================

    def extract_and_save_preferences(self, query: str, answer: str):
        """从对话中提取用户偏好并保存"""
        try:
            chain = self.preference_extract_prompt | self.llm | StrOutputParser()
            response = chain.invoke({
                "query": query,
                "answer": answer[:1000]
            }).strip()

            start = response.find('[')
            end = response.rfind(']') + 1
            if start >= 0 and end > start:
                preferences = json.loads(response[start:end])
            else:
                return

            for pref in preferences:
                if isinstance(pref, str) and pref.strip():
                    self.save_preference(pref.strip())

        except Exception as e:
            logger.warning(f"偏好提取失败: {e}")

    # ========================================================================
    # 上下文注入
    # ========================================================================

    def get_memory_context(self, query: str) -> str:
        """获取长期记忆上下文（用于注入 prompt）"""
        memories = self.retrieve(query)

        if not memories["conversations"] and not memories["preferences"]:
            return ""

        parts = []

        if memories["preferences"]:
            parts.append("【用户偏好】")
            for pref in memories["preferences"]:
                parts.append(f"- {pref}")

        if memories["conversations"]:
            parts.append("【相关历史对话】")
            for conv in memories["conversations"]:
                parts.append(f"- {conv}")

        return "\n".join(parts)

    # ========================================================================
    # 统计与管理
    # ========================================================================

    def get_stats(self) -> Dict[str, Any]:
        """获取记忆统计信息（含衰退状态）"""
        if not self.vectorstore:
            return {"total": 0}

        now = time.time()
        total = len(self._registry)
        by_type = {"conversation": 0, "preference": 0, "system": 0}
        by_freshness = {"fresh": 0, "aging": 0, "expired": 0}

        for entry in self._registry:
            meta = entry.get("metadata", {})
            mem_type = meta.get("memory_type", "system")
            timestamp = meta.get("timestamp", now)

            by_type[mem_type] = by_type.get(mem_type, 0) + 1

            freshness = compute_freshness(timestamp, mem_type)
            threshold = FRESHNESS_THRESHOLDS.get(mem_type, 0.05)

            if freshness >= 0.5:
                by_freshness["fresh"] += 1
            elif freshness >= threshold:
                by_freshness["aging"] += 1
            else:
                by_freshness["expired"] += 1

        return {
            "total": total,
            "by_type": by_type,
            "by_freshness": by_freshness,
            "decay_config": {
                "conversation_half_life_days": round(math.log(2) / DECAY_RATES["conversation"], 1),
                "preference_half_life_days": round(math.log(2) / DECAY_RATES["preference"], 1),
                "alpha": self.alpha,
            }
        }

    def clear(self):
        """清空所有长期记忆"""
        self.vectorstore = FAISS.from_texts(
            texts=["系统初始化占位"],
            embedding=self.embeddings,
            metadatas=[{"memory_type": "system", "timestamp": time.time()}]
        )
        self._registry = [{
            "id": "system_placeholder",
            "text": "系统初始化占位",
            "metadata": {"memory_type": "system", "timestamp": time.time()}
        }]
        self._save()
        logger.info("长期记忆已清空")
