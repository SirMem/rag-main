"""知识库工具调用预算:随执行上下文隔离,不再是进程级计数。"""
import src.core.agent_tools as tools_module
from src.core.execution_context import ChatExecution


class StubRagEngine:
    """RagEngine 小接口的测试替身。"""

    def __init__(self, docs=None):
        self.docs = docs if docs is not None else [
            {"filename": "doc.docx", "page_number": 1, "text": "内容片段"}
        ]
        self.calls = []

    def run(self, query, ctx=None):
        self.calls.append(query)
        return {
            "docs": list(self.docs),
            "context": "",
            "rag_trace": {"tool_used": True, "tool_name": "search_knowledge_base", "query": query},
        }


def _search_tool(ctx, engine):
    tools = tools_module.make_tools(ctx, engine)
    return next(t for t in tools if getattr(t, "name", "") == "search_knowledge_base")


def test_budget_limits_second_call_in_same_context():
    ctx = ChatExecution(user_id="u1", session_id="s1")
    engine = StubRagEngine()
    search = _search_tool(ctx, engine)

    first = search.invoke({"query": "什么是测试"})
    assert "Retrieved Chunks" in first
    assert ctx.rag_context["rag_trace"]["query"] == "什么是测试"

    second = search.invoke({"query": "再问一次"})
    assert "TOOL_CALL_LIMIT_REACHED" in second
    assert engine.calls == ["什么是测试"]  # 第二次被预算拦截,未触达引擎


def test_budget_is_isolated_between_contexts():
    ctx1 = ChatExecution(user_id="u1", session_id="s1")
    _search_tool(ctx1, StubRagEngine()).invoke({"query": "第一问"})
    assert ctx1.knowledge_tool_calls == 1

    # 另一个请求的上下文额度全新,互不影响
    ctx2 = ChatExecution(user_id="u2", session_id="s2")
    result = _search_tool(ctx2, StubRagEngine()).invoke({"query": "另一个用户的问题"})
    assert "Retrieved Chunks" in result
    assert ctx2.knowledge_tool_calls == 1
    assert ctx1.knowledge_tool_calls == 1


def test_empty_docs_returns_not_found():
    ctx = ChatExecution(user_id="u", session_id="s")
    result = _search_tool(ctx, StubRagEngine(docs=[])).invoke({"query": "空结果"})
    assert "No relevant documents found" in result
