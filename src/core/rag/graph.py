"""LangGraph 编排:初次检索 → 相关性评估 → 查询扩展 → 二次检索。

节点是对注入组件(retriever/expander/评分与路由模型)的薄封装;
trace 经 src.core.rag.trace 结构化累积;步骤事件经请求级 ctx 推送。
"""
from typing import Any, List, Literal, Optional, TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from src.core.rag import trace as trace_builder

GRADE_PROMPT = (
    "You are a grader assessing relevance of a retrieved document to a user question. \n "
    "Here is the retrieved document: \n\n {context} \n\n"
    "Here is the user question: {question} \n"
    "If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n"
    "Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."
)


class GradeDocuments(BaseModel):
    """Grade documents using a binary score for relevance check."""

    binary_score: str = Field(
        description="Relevance score: 'yes' if relevant, or 'no' if not relevant"
    )


class RewriteStrategy(BaseModel):
    """Choose a query expansion strategy."""

    strategy: Literal["step_back", "hyde", "complex"]


class RAGState(TypedDict):
    question: str
    query: str
    context: str
    docs: List[dict]
    route: Optional[str]
    expansion_type: Optional[str]
    expanded_query: Optional[str]
    step_back_question: Optional[str]
    step_back_answer: Optional[str]
    hypothetical_doc: Optional[str]
    rag_trace: Optional[dict]
    ctx: Any  # 请求级执行上下文(ChatExecution),用于事件推送


def _emit(state: RAGState, icon: str, label: str, detail: str = "") -> None:
    ctx = state.get("ctx")
    if ctx is not None:
        ctx.emit_step(icon, label, detail)


def _format_docs(docs: List[dict]) -> str:
    if not docs:
        return ""
    chunks = []
    for i, doc in enumerate(docs, 1):
        source = doc.get("filename", "Unknown")
        page = doc.get("page_number", "N/A")
        text = doc.get("text", "")
        chunks.append(f"[{i}] {source} (Page {page}):\n{text}")
    return "\n\n---\n\n".join(chunks)


def build_rag_graph(retriever, expander, grader_provider, router_provider):
    def retrieve_initial(state: RAGState) -> dict:
        query = state["question"]
        _emit(state, "🔍", "正在检索知识库...", f"查询: {query[:50]}")
        retrieved = retriever.retrieve(query, top_k=5)
        results = retrieved.get("docs", [])
        meta = retrieved.get("meta", {})
        _emit(
            state,
            "🧱",
            "三级分块检索",
            (
                f"叶子层 L{meta.get('leaf_retrieve_level', 3)} 召回，"
                f"候选 {meta.get('candidate_k', 0)}"
            ),
        )
        _emit(
            state,
            "🧩",
            "Auto-merging 合并",
            (
                f"启用: {bool(meta.get('auto_merge_enabled'))}，"
                f"应用: {bool(meta.get('auto_merge_applied'))}，"
                f"替换片段: {meta.get('auto_merge_replaced_chunks', 0)}"
            ),
        )
        _emit(state, "✅", f"检索完成，找到 {len(results)} 个片段", f"模式: {meta.get('retrieval_mode', 'hybrid')}")
        return {
            "query": query,
            "docs": results,
            "context": _format_docs(results),
            "rag_trace": trace_builder.build_initial_trace(query, results, meta),
        }

    def grade_documents_node(state: RAGState) -> dict:
        grader = grader_provider()
        _emit(state, "📊", "正在评估文档相关性...")
        if not grader:
            return {
                "route": "rewrite_question",
                "rag_trace": trace_builder.apply_grade(state.get("rag_trace"), "unknown", "rewrite_question"),
            }
        prompt = GRADE_PROMPT.format(question=state["question"], context=state.get("context", ""))
        response = grader.with_structured_output(GradeDocuments).invoke(
            [{"role": "user", "content": prompt}]
        )
        score = (response.binary_score or "").strip().lower()
        route = "generate_answer" if score == "yes" else "rewrite_question"
        if route == "generate_answer":
            _emit(state, "✅", "文档相关性评估通过", f"评分: {score}")
        else:
            _emit(state, "⚠️", "文档相关性不足，将重写查询", f"评分: {score}")
        return {"route": route, "rag_trace": trace_builder.apply_grade(state.get("rag_trace"), score, route)}

    def rewrite_question_node(state: RAGState) -> dict:
        question = state["question"]
        _emit(state, "✏️", "正在重写查询...")
        router = router_provider()
        strategy = "step_back"
        if router:
            prompt = (
                "请根据用户问题选择最合适的查询扩展策略，仅输出策略名。\n"
                "- step_back：包含具体名称、日期、代码等细节，需要先理解通用概念的问题。\n"
                "- hyde：模糊、概念性、需要解释或定义的问题。\n"
                "- complex：多步骤、需要分解或综合多种信息的复杂问题。\n"
                f"用户问题：{question}"
            )
            try:
                decision = router.with_structured_output(RewriteStrategy).invoke(
                    [{"role": "user", "content": prompt}]
                )
                strategy = decision.strategy
            except Exception:
                strategy = "step_back"

        expanded_query = question
        step_back_question = ""
        step_back_answer = ""
        hypothetical_doc = ""

        if strategy in ("step_back", "complex"):
            _emit(state, "🧠", f"使用策略: {strategy}", "生成退步问题")
            step_back = expander.step_back_expand(question)
            step_back_question = step_back.get("step_back_question", "")
            step_back_answer = step_back.get("step_back_answer", "")
            expanded_query = step_back.get("expanded_query", question)

        if strategy in ("hyde", "complex"):
            _emit(state, "📝", "HyDE 假设性文档生成中...")
            hypothetical_doc = expander.generate_hypothetical_document(question)

        return {
            "expansion_type": strategy,
            "expanded_query": expanded_query,
            "step_back_question": step_back_question,
            "step_back_answer": step_back_answer,
            "hypothetical_doc": hypothetical_doc,
            "rag_trace": trace_builder.apply_rewrite(state.get("rag_trace"), strategy, expanded_query),
        }

    def retrieve_expanded(state: RAGState) -> dict:
        strategy = state.get("expansion_type") or "step_back"
        top_k = 5  # 与下方两条检索调用一致;合并去重后按此截断
        _emit(state, "🔄", "使用扩展查询重新检索...", f"策略: {strategy}")
        results: List[dict] = []
        labeled_metas = []

        if strategy in ("hyde", "complex"):
            hypothetical_doc = state.get("hypothetical_doc") or expander.generate_hypothetical_document(state["question"])
            retrieved_hyde = retriever.retrieve(hypothetical_doc, top_k=5)
            results.extend(retrieved_hyde.get("docs", []))
            hyde_meta = retrieved_hyde.get("meta", {})
            labeled_metas.append(("hyde", hyde_meta))
            _emit(
                state,
                "🧱",
                "HyDE 三级检索",
                (
                    f"L{hyde_meta.get('leaf_retrieve_level', 3)} 召回，"
                    f"候选 {hyde_meta.get('candidate_k', 0)}，"
                    f"合并替换 {hyde_meta.get('auto_merge_replaced_chunks', 0)}"
                ),
            )

        if strategy in ("step_back", "complex"):
            expanded_query = state.get("expanded_query") or state["question"]
            retrieved_stepback = retriever.retrieve(expanded_query, top_k=5)
            results.extend(retrieved_stepback.get("docs", []))
            step_meta = retrieved_stepback.get("meta", {})
            labeled_metas.append(("step_back", step_meta))
            _emit(
                state,
                "🧱",
                "Step-back 三级检索",
                (
                    f"L{step_meta.get('leaf_retrieve_level', 3)} 召回，"
                    f"候选 {step_meta.get('candidate_k', 0)}，"
                    f"合并替换 {step_meta.get('auto_merge_replaced_chunks', 0)}"
                ),
            )

        deduped = []
        seen = set()
        for item in results:
            key = (item.get("filename"), item.get("page_number"), item.get("text"))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)

        # complex 策略下 hyde + step_back 各召回 top_k,合并后需截断回 top_k,
        # 避免超出上下文预算(此前最多会带 2*top_k 条进 context)。
        deduped = deduped[:top_k]

        # 扩展阶段可能合并了多路召回（如 hyde + step_back），
        # 这里统一重排展示名次，避免出现 1,2,3,4,5,4,5 这类重复名次。
        for idx, item in enumerate(deduped, 1):
            item["rrf_rank"] = idx

        _emit(state, "✅", f"扩展检索完成，共 {len(deduped)} 个片段")
        rag_trace = trace_builder.apply_expanded_stage(
            state.get("rag_trace"),
            expanded_query=state.get("expanded_query") or state["question"],
            step_back_question=state.get("step_back_question", ""),
            step_back_answer=state.get("step_back_answer", ""),
            hypothetical_doc=state.get("hypothetical_doc", ""),
            expansion_type=strategy,
            deduped=deduped,
            merged_meta=trace_builder.merge_expansion_metas(labeled_metas),
        )
        return {"docs": deduped, "context": _format_docs(deduped), "rag_trace": rag_trace}

    graph = StateGraph(RAGState)
    graph.add_node("retrieve_initial", retrieve_initial)
    graph.add_node("grade_documents", grade_documents_node)
    graph.add_node("rewrite_question", rewrite_question_node)
    graph.add_node("retrieve_expanded", retrieve_expanded)

    graph.set_entry_point("retrieve_initial")
    graph.add_edge("retrieve_initial", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        lambda state: state.get("route"),
        {
            "generate_answer": END,
            "rewrite_question": "rewrite_question",
        },
    )
    graph.add_edge("rewrite_question", "retrieve_expanded")
    graph.add_edge("retrieve_expanded", END)
    return graph.compile()