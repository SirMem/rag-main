"""RagEngine:RAG 深模块的唯一对外接口。

调用方(聊天工具、离线评估)只依赖 run();检索实现、图编排与 trace
构建全部隐藏在模块内部。
"""
from typing import Any, Dict, Optional


class _Memo:
    """缓存模型工厂结果(含 None),避免每次调用重复构建客户端。"""

    def __init__(self, factory):
        self._factory = factory
        self._value = None
        self._resolved = False

    def __call__(self):
        if not self._resolved:
            self._value = self._factory()
            self._resolved = True
        return self._value


class RagEngine:
    def __init__(self, retriever, expander, grader_factory, router_factory):
        from src.core.rag.graph import build_rag_graph

        self._graph = build_rag_graph(
            retriever=retriever,
            expander=expander,
            grader_provider=_Memo(grader_factory),
            router_provider=_Memo(router_factory),
        )

    def run(self, question: str, ctx: Optional[Any] = None) -> Dict[str, Any]:
        """执行完整 RAG 流程,返回 {"docs", "context", "rag_trace"}。"""
        state = self._graph.invoke({
            "question": question,
            "query": question,
            "context": "",
            "docs": [],
            "route": None,
            "expansion_type": None,
            "expanded_query": None,
            "step_back_question": None,
            "step_back_answer": None,
            "hypothetical_doc": None,
            "rag_trace": None,
            "ctx": ctx,
        })
        return {
            "docs": state.get("docs", []),
            "context": state.get("context", ""),
            "rag_trace": state.get("rag_trace"),
        }
