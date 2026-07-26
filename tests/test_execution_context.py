"""知识库工具调用预算:随执行上下文隔离,不再是进程级计数。"""
import pytest

import tools as tools_module
from execution_context import ChatExecution


@pytest.fixture
def rag_stub(monkeypatch):
    def _fake_run_rag_graph(query, ctx=None):
        return {
            "docs": [{"filename": "doc.docx", "page_number": 1, "text": "内容片段"}],
            "rag_trace": {"tool_used": True, "tool_name": "search_knowledge_base", "query": query},
        }

    monkeypatch.setattr(tools_module, "run_rag_graph", _fake_run_rag_graph)


def _search_tool(ctx):
    tools = tools_module.make_tools(ctx)
    return next(t for t in tools if getattr(t, "name", "") == "search_knowledge_base")


def test_budget_limits_second_call_in_same_context(rag_stub):
    ctx = ChatExecution(user_id="u1", session_id="s1")
    search = _search_tool(ctx)

    first = search.invoke({"query": "什么是测试"})
    assert "Retrieved Chunks" in first
    assert ctx.rag_context["rag_trace"]["query"] == "什么是测试"

    second = search.invoke({"query": "再问一次"})
    assert "TOOL_CALL_LIMIT_REACHED" in second


def test_budget_is_isolated_between_contexts(rag_stub):
    ctx1 = ChatExecution(user_id="u1", session_id="s1")
    _search_tool(ctx1).invoke({"query": "第一问"})
    assert ctx1.knowledge_tool_calls == 1

    # 另一个请求的上下文额度全新,互不影响
    ctx2 = ChatExecution(user_id="u2", session_id="s2")
    result = _search_tool(ctx2).invoke({"query": "另一个用户的问题"})
    assert "Retrieved Chunks" in result
    assert ctx2.knowledge_tool_calls == 1
    assert ctx1.knowledge_tool_calls == 1


def test_empty_docs_returns_not_found(rag_stub, monkeypatch):
    monkeypatch.setattr(
        tools_module, "run_rag_graph", lambda query, ctx=None: {"docs": [], "rag_trace": {}}
    )
    ctx = ChatExecution(user_id="u", session_id="s")
    result = _search_tool(ctx).invoke({"query": "空结果"})
    assert "No relevant documents found" in result
