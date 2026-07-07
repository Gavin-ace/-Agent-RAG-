"""
RAG系统主程序 - Agent增强版
集成 Self-RAG、Query Decomposition、ReAct Agent、Multi-Agent、Answer Reflection、多轮对话
"""

import os
import sys
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

sys.path.append(str(Path(__file__).parent))

from dotenv import load_dotenv
from config import DEFAULT_CONFIG, RAGConfig
from rag_modules import (
    DataPreparationModule,
    IndexConstructionModule,
    RetrievalOptimizationModule,
    GenerationIntegrationModule,
    SelfGrader,
    CRAGGrader,
    QueryDecomposer,
    AnswerSynthesizer,
    ConversationManager,
    ConversationTurn,
    AnswerReflector,
    AnswerQualityChecker,
    ReActAgent,
    LongTermMemory,
)
from rag_agents import AgentOrchestrator
from tools import (
    ToolRegistry,
    NutritionLookupTool,
    UnitConverterTool,
    IngredientSubstituteTool,
    CalculatorTool,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RecipeRAGSystem:
    """
    Agent增强版食谱RAG系统

    集成6大优化:
    1. Self-RAG: 检索质量自审查
    2. Query Decomposition: 复杂问题拆解
    3. ReAct Agent: 工具增强多步推理
    4. Multi-Agent: Planner/Retriever/Tool/Generator/Critic 协作
    5. Answer Reflection: 答案忠实度反思
    6. Conversation Manager: 多轮对话上下文管理
    """

    def __init__(self, config: RAGConfig = None, enable_agents: bool = True):
        self.config = config or DEFAULT_CONFIG
        self.enable_agents = enable_agents

        # 原有模块
        self.data_module = None
        self.index_module = None
        self.retrieval_module = None
        self.generation_module = None

        # 新增 Agent 模块
        self.self_grader = None
        self.crag_grader = None
        self.query_decomposer = None
        self.answer_synthesizer = None
        self.conversation_manager = None
        self.answer_reflector = None
        self.quality_checker = None
        self.react_agent = None
        self.agent_orchestrator = None
        self.tool_registry = None
        self.long_term_memory = None

        if not Path(self.config.data_path).exists():
            raise FileNotFoundError(f"数据路径不存在: {self.config.data_path}")
        # API key 检查延迟到 LLM 初始化时（由 llm_factory 自动检测）

    def initialize_system(self):
        """初始化所有模块"""
        print("正在初始化 Agent 增强版 RAG 系统...")

        # 1. 数据准备模块
        print("  初始化数据准备模块...")
        self.data_module = DataPreparationModule(self.config.data_path)

        # 2. 索引构建模块
        print("  初始化索引构建模块...")
        self.index_module = IndexConstructionModule(
            model_name=self.config.embedding_model,
            index_save_path=self.config.index_save_path
        )

        # 3. 生成集成模块
        print("  初始化生成集成模块...")
        self.generation_module = GenerationIntegrationModule(
            model_name=self.config.llm_model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens
        )

        # 4. 初始化 Agent 模块
        print("  初始化 Agent 模块...")
        self._init_agent_modules()

        print("系统初始化完成！")

    def _init_agent_modules(self):
        """初始化所有 Agent 模块"""
        llm = self.generation_module.llm

        # Self-RAG 检索质量评分
        self.self_grader = SelfGrader(llm, max_retries=2)
        self.crag_grader = CRAGGrader(llm, faithfulness_threshold=0.7)

        # Query Decomposition 问题拆解
        self.query_decomposer = QueryDecomposer(llm)
        self.answer_synthesizer = AnswerSynthesizer(llm)

        # 多轮对话管理
        self.conversation_manager = ConversationManager(llm=llm, max_history=5)

        # 长期记忆
        self.long_term_memory = LongTermMemory(
            llm=llm,
            embeddings=self.index_module.embeddings,
            save_path=self.config.memory_save_path,
            retrieval_k=self.config.memory_retrieval_k
        )

        # 答案反思
        self.answer_reflector = AnswerReflector(llm, faithfulness_threshold=0.7, max_retries=2)
        self.quality_checker = AnswerQualityChecker(llm)

        # 工具注册
        self.tool_registry = ToolRegistry()
        self.tool_registry.register(NutritionLookupTool.create())
        self.tool_registry.register(UnitConverterTool.create())
        self.tool_registry.register(IngredientSubstituteTool.create())
        self.tool_registry.register(CalculatorTool.create())

        # ReAct Agent
        self.react_agent = ReActAgent(llm, self.tool_registry, max_steps=6)

        # Multi-Agent Orchestrator
        if self.enable_agents:
            self.agent_orchestrator = AgentOrchestrator(
                llm=llm,
                retrieval_module=None,  # 延迟初始化
                tool_registry=self.tool_registry,
                grader=self.self_grader,
                approval_threshold=0.7
            )

    def build_knowledge_base(self):
        """构建知识库"""
        print("\n正在构建知识库...")

        # 加载或构建向量索引
        vectorstore = self.index_module.load_index()
        self.data_module.load_documents()
        chunks = self.data_module.chunk_documents()
        if vectorstore is not None:
            print("  成功加载已保存的向量索引！")

        else:
            print("  未找到已保存的索引，开始构建新索引...")

            vectorstore = self.index_module.build_vector_index(chunks)
            self.index_module.save_index()

        # 初始化检索优化模块
        self.retrieval_module = RetrievalOptimizationModule(vectorstore, chunks)

        # 更新 Orchestrator 的 retrieval_module
        if self.agent_orchestrator:
            self.agent_orchestrator.retriever.retrieval_module = self.retrieval_module

        # 统计信息
        stats = self.data_module.get_statistics()
        print(f"\n知识库统计:")
        print(f"  文档总数: {stats['total_documents']}")
        print(f"  文本块数: {stats['total_chunks']}")
        print(f"  菜品分类: {list(stats['categories'].keys())}")
        print(f"  工具数量: {len(self.tool_registry.list_tools())}")

        print("知识库构建完成！")

    # ==================================================================
    # 核心问答接口
    # ==================================================================

    def ask_question(self, question: str, stream: bool = False,
                      use_agent: bool = False) -> str:
        """
        回答用户问题（集成所有优化）

        Args:
            question: 用户问题
            stream: 是否流式输出
            use_agent: 是否使用 Multi-Agent 模式

        Returns:
            生成的回答
        """
        if not all([self.retrieval_module, self.generation_module]):
            raise ValueError("请先构建知识库")

        print(f"\n问题: {question}")

        # ========== 优化6: 多轮对话 - 指代消解 ==========
        resolved_query = self.conversation_manager.resolve_reference(question)
        if resolved_query != question:
            print(f"  指代消解: '{question}' → '{resolved_query}'")

        # ========== 长期记忆检索 ==========
        memory_context = ""
        if self.long_term_memory:
            memory_context = self.long_term_memory.get_memory_context(resolved_query)
            if memory_context:
                print(f"  长期记忆: 检索到相关记忆")

        # ========== 优化2: Query Decomposition ==========
        decomposition = self.query_decomposer.analyze(resolved_query)
        if decomposition.needs_decomposition:
            print(f"  复合问题拆解: {len(decomposition.sub_queries)} 个子问题")
            return self._handle_decomposed_query(resolved_query, decomposition, stream)

        # ========== 单一问题处理 ==========
        return self._handle_single_query(resolved_query, question, stream, use_agent,
                                          memory_context=memory_context)

    def _handle_single_query(self, resolved_query: str, original_query: str,
                              stream: bool, use_agent: bool,
                              memory_context: str = "") -> str:
        """处理单一问题"""

        # ========== 路由判断 ==========
        route_type = self.generation_module.query_router(resolved_query)
        print(f"  路由类型: {route_type}")

        # ========== 查询重写 ==========
        if route_type == 'list':
            rewritten_query = resolved_query
        else:
            rewritten_query = self.generation_module.query_rewrite(resolved_query)

        # ========== 优化6: 过滤条件继承 ==========
        current_filters = self._extract_filters_from_query(resolved_query)
        inherited_filters = self.conversation_manager.inherit_filters(
            resolved_query, current_filters
        )
        if inherited_filters:
            print(f"  过滤条件: {inherited_filters}")

        # ========== 优化3: ReAct Agent 模式 ==========
        if use_agent or route_type == 'react':
            return self._run_react_agent(resolved_query, stream,
                                          memory_context=memory_context)

        # ========== Multi-Agent 模式 ==========
        if self.enable_agents and use_agent:
            return self._run_multi_agent(resolved_query, inherited_filters, stream,
                                          memory_context=memory_context)

        # ========== 标准流程（集成 Self-RAG + Reflection）==========
        return self._run_enhanced_pipeline(
            resolved_query, original_query, rewritten_query,
            route_type, inherited_filters, stream,
            memory_context=memory_context
        )

    def _run_enhanced_pipeline(self, resolved_query: str, original_query: str,
                                rewritten_query: str, route_type: str,
                                filters: Dict[str, Any], stream: bool,
                                memory_context: str = "") -> str:
        """
        增强版标准流程:
        检索 → Self-RAG 质量检查 → 生成 → 答案反思
        """

        # ========== Step 1: 检索 + Self-RAG 质量审查 ==========
        print("  检索相关文档...")
        if filters:
            relevant_chunks = self.retrieval_module.metadata_filtered_search(
                rewritten_query, filters, top_k=self.config.top_k
            )
        else:
            relevant_chunks = self.retrieval_module.hybrid_search(
                rewritten_query, top_k=self.config.top_k
            )

        # Self-RAG: 检索质量检查
        print("  Self-RAG 质量审查...")
        grading = self.self_grader.evaluate_and_decide(rewritten_query, relevant_chunks)
        print(f"  检索质量: {grading.overall_score:.2f} "
              f"({'通过' if not grading.needs_retrieval else '需重试'})")

        if grading.needs_retrieval:
            print(f"  用更精确查询重试: {grading.rewrite_suggestion}")
            relevant_chunks = self.retrieval_module.hybrid_search(
                grading.rewrite_suggestion, top_k=self.config.top_k
            )
            # 二次检查
            grading2 = self.self_grader.evaluate_and_decide(
                grading.rewrite_suggestion, relevant_chunks
            )
            print(f"  二次检索质量: {grading2.overall_score:.2f}")

        if not relevant_chunks:
            return "抱歉，没有找到相关的食谱信息。请尝试其他菜品名称或关键词。"

        # 显示检索结果
        chunk_names = [c.metadata.get('dish_name', '?') for c in relevant_chunks[:3]]
        print(f"  检索到: {', '.join(chunk_names)}")

        # ========== Step 2: 获取完整文档 ==========
        relevant_docs = self.data_module.get_parent_documents(relevant_chunks)

        # ========== Step 3: 生成答案 ==========
        print("  生成答案...")
        # 如果有长期记忆上下文，注入到查询中
        query_for_gen = resolved_query
        if memory_context:
            query_for_gen = f"{memory_context}\n\n当前问题: {resolved_query}"

        if route_type == 'list':
            answer = self.generation_module.generate_list_answer(query_for_gen, relevant_docs)
        elif route_type == 'detail':
            if stream:
                return self._stream_with_reflection(
                    query_for_gen, relevant_docs,
                    self.generation_module.generate_step_by_step_answer_stream
                )
            answer = self.generation_module.generate_step_by_step_answer(query_for_gen, relevant_docs)
        else:
            if stream:
                return self._stream_with_reflection(
                    query_for_gen, relevant_docs,
                    self.generation_module.generate_basic_answer_stream
                )
            answer = self.generation_module.generate_basic_answer(query_for_gen, relevant_docs)

        # ========== Step 4: 答案反思 ==========
        print("  答案质量反思...")
        refined_answer, reflection = self.answer_reflector.reflect_and_refine(
            resolved_query, answer, relevant_docs
        )
        print(f"  忠实度: {reflection.faithfulness_score:.2f}")

        # ========== Step 5: 记录对话 ==========
        self._record_turn(original_query, route_type, filters,
                         [d.metadata.get('dish_name', '') for d in relevant_docs],
                         refined_answer)

        return refined_answer

    def _run_react_agent(self, question: str, stream: bool,
                          memory_context: str = "") -> str:
        """使用 ReAct Agent 处理需要工具调用的问题"""
        print("  ReAct Agent 模式...")

        # 构建完整上下文（短期 + 长期记忆）
        chat_history = self.conversation_manager.get_context_string()
        if memory_context:
            chat_history = f"{memory_context}\n\n{chat_history}" if chat_history else memory_context

        # 先用 Planner 分析问题，判断是否需要检索
        plan = self.agent_orchestrator.planner.plan(question, chat_history)
        print(f"  计划: type={plan.query_type}, needs_tools={plan.needs_tools}, needs_retrieval={plan.needs_retrieval}")

        if plan.needs_retrieval:
            # 菜品相关问题：先检索再注入 ReAct
            print("  检索食谱上下文...")
            relevant_chunks = self.retrieval_module.hybrid_search(question, top_k=3)
            context_docs = self.data_module.get_parent_documents(relevant_chunks)
            result = self.react_agent.run_with_context(question, context_docs, chat_history)
        else:
            # 纯工具问题：跳过检索，直接 ReAct
            print("  跳过检索（问题不需要食谱文档）")
            result = self.react_agent.run(question, chat_history)

        # 显示执行步骤
        for step in result.steps:
            if step.step_type == 'action':
                print(f"  工具调用: {step.tool_name}({step.tool_input})")
            elif step.step_type == 'observation':
                preview = step.tool_output[:80]
                print(f"  工具结果: {preview}...")

        print(f"  ReAct 完成: {result.total_steps} 步, 工具: {result.tools_used}")

        # 记录对话
        self._record_turn(question, 'react', {}, [], result.answer)

        return result.answer

    def _run_multi_agent(self, question: str, filters: Dict[str, Any],
                          stream: bool, memory_context: str = "") -> str:
        """使用 Multi-Agent 协作处理"""
        print("  Multi-Agent 协作模式...")

        chat_history = self.conversation_manager.get_context_string()
        if memory_context:
            chat_history = f"{memory_context}\n\n{chat_history}" if chat_history else memory_context

        state = self.agent_orchestrator.run(
            question, chat_history, filters, self.config.top_k
        )

        # 显示执行日志
        for log_entry in state.execution_log:
            print(f"  {log_entry}")

        # 记录对话
        self._record_turn(
            question,
            state.plan.query_type if state.plan else 'general',
            filters,
            [d.metadata.get('dish_name', '') for d in (state.retrieval_result.docs if state.retrieval_result else [])],
            state.final_answer
        )

        return state.final_answer

    def _handle_decomposed_query(self, query: str, decomposition, stream: bool) -> str:
        """处理拆解后的复合问题"""
        sub_answers = []

        for i, sub_q in enumerate(decomposition.sub_queries, 1):
            print(f"\n  子问题 {i}: {sub_q.query} (类型: {sub_q.intent})")

            # 对每个子问题执行检索+生成
            relevant_chunks = self.retrieval_module.hybrid_search(
                sub_q.query, top_k=self.config.top_k
            )

            if not relevant_chunks:
                sub_answers.append(None)
                continue

            relevant_docs = self.data_module.get_parent_documents(relevant_chunks)

            if sub_q.intent == 'list':
                answer = self.generation_module.generate_list_answer(sub_q.query, relevant_docs)
            elif sub_q.intent == 'detail':
                answer = self.generation_module.generate_step_by_step_answer(sub_q.query, relevant_docs)
            else:
                answer = self.generation_module.generate_basic_answer(sub_q.query, relevant_docs)

            sub_answers.append(type('SubAnswer', (), {
                'sub_query': sub_q.query,
                'intent': sub_q.intent,
                'docs': relevant_docs,
                'answer': answer
            })())

        # 合成最终答案
        valid_answers = [a for a in sub_answers if a is not None]
        if not valid_answers:
            return "抱歉，没有找到相关信息来回答您的复合问题。"

        final_answer = self.answer_synthesizer.synthesize(query, valid_answers)

        # 记录对话
        self._record_turn(query, 'multi_step', {}, [], final_answer)

        return final_answer

    def _stream_with_reflection(self, question: str, docs: List,
                                 generate_stream_func):
        """流式输出 + 反思（收集完整答案后反思）"""
        full_answer = ""
        for chunk in generate_stream_func(question, docs):
            print(chunk, end="", flush=True)
            full_answer += chunk
        print("\n")

        # 对完整答案做反思
        print("  答案质量反思...")
        refined, reflection = self.answer_reflector.reflect_and_refine(
            question, full_answer, docs
        )

        if reflection.needs_regeneration and refined != full_answer:
            print(f"  忠实度 {reflection.faithfulness_score:.2f}，已精炼答案:")
            return refined

        return full_answer

    # ==================================================================
    # 辅助方法
    # ==================================================================

    def _extract_filters_from_query(self, query: str) -> dict:
        """从用户问题中提取元数据过滤条件"""
        filters = {}
        for cat in DataPreparationModule.get_supported_categories():
            if cat in query:
                filters['category'] = cat
                break
        for diff in sorted(DataPreparationModule.get_supported_difficulties(), key=len, reverse=True):
            if diff in query:
                filters['difficulty'] = diff
                break
        return filters

    def _record_turn(self, query: str, route_type: str, filters: dict,
                      doc_names: list, answer: str):
        """记录对话轮次（短期 + 长期记忆）"""
        # 短期记忆
        self.conversation_manager.add_turn(ConversationTurn(
            user_query=query,
            route_type=route_type,
            filters=filters,
            retrieved_docs=doc_names,
            answer=answer
        ))
        # 长期记忆
        if self.long_term_memory:
            self.long_term_memory.save_conversation(
                query=query,
                answer=answer,
                dish_names=doc_names,
                route_type=route_type
            )
            self.long_term_memory.extract_and_save_preferences(query, answer)

    def search_by_category(self, category: str, query: str = "") -> List[str]:
        """按分类搜索菜品"""
        if not self.retrieval_module:
            raise ValueError("请先构建知识库")
        docs = self.retrieval_module.metadata_filtered_search(
            query or category, {"category": category}, top_k=10
        )
        return list(dict.fromkeys(d.metadata.get('dish_name', '未知菜品') for d in docs))

    def get_ingredients_list(self, dish_name: str) -> str:
        """获取菜品食材信息"""
        if not all([self.retrieval_module, self.generation_module]):
            raise ValueError("请先构建知识库")
        docs = self.retrieval_module.hybrid_search(dish_name, top_k=3)
        return self.generation_module.generate_basic_answer(f"{dish_name}需要什么食材？", docs)

    def ask_with_tools(self, question: str) -> str:
        """直接使用 ReAct Agent（工具增强模式）"""
        return self.ask_question(question, use_agent=True)

    def get_tool_registry(self) -> ToolRegistry:
        """获取工具注册中心"""
        return self.tool_registry

    # ==================================================================
    # 交互式运行
    # ==================================================================

    def run_interactive(self):
        """运行交互式问答"""
        print("=" * 60)
        print("  尝尝咸淡 RAG 系统 - Agent 增强版")
        print("=" * 60)
        print("  6大优化: Self-RAG | Query分解 | ReAct Agent |")
        print("          Multi-Agent | 答案反思 | 多轮对话")
        print("=" * 60)

        self.initialize_system()
        self.build_knowledge_base()

        print("\n交互式问答 (输入'退出'结束, 'agent'切换Agent模式):")
        use_agent_mode = False

        while True:
            try:
                user_input = input("\n您的问题: ").strip()
                if user_input.lower() in ['退出', 'quit', 'exit', '']:
                    break

                # 切换 Agent 模式
                if user_input.lower() == 'agent':
                    use_agent_mode = not use_agent_mode
                    print(f"Agent 模式: {'开启' if use_agent_mode else '关闭'}")
                    continue

                # 询问输出模式
                stream_choice = input("流式输出? (y/n, 默认y): ").strip().lower()
                use_stream = stream_choice != 'n'

                print("\n回答:")
                if use_stream:
                    for chunk in self.ask_question(user_input, stream=True, use_agent=use_agent_mode):
                        if isinstance(chunk, str):
                            print(chunk, end="", flush=True)
                    print("\n")
                else:
                    answer = self.ask_question(user_input, stream=False, use_agent=use_agent_mode)
                    print(f"{answer}\n")

            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"处理问题时出错: {e}", exc_info=True)
                print(f"处理出错: {e}")

        print("\n感谢使用尝尝咸淡 RAG 系统！")


def main():
    """主函数"""
    try:
        rag_system = RecipeRAGSystem(enable_agents=True)
        rag_system.run_interactive()
    except Exception as e:
        logger.error(f"系统运行出错: {e}", exc_info=True)
        print(f"系统错误: {e}")


if __name__ == "__main__":
    main()
