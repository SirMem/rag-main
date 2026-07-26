"""非流式问答行为基线。"""


def test_chat_requires_auth(client):
    assert client.post("/chat", json={"message": "hi"}).status_code == 401


def test_plain_chat_response_shape(client, auth_headers):
    headers = auth_headers("judy")
    response = client.post("/chat", json={"message": "今天天气如何"}, headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert body["response"] == "回答: 今天天气如何"
    assert body["rag_trace"] is None


def test_kb_chat_carries_rag_trace(client, auth_headers):
    headers = auth_headers("kevin")
    response = client.post("/chat", json={"message": "kb:什么是测试"}, headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert body["response"] == "基于知识库的回答"
    trace = body["rag_trace"]
    assert trace["tool_used"] is True
    assert trace["tool_name"] == "search_knowledge_base"
    assert trace["retrieval_mode"] == "hybrid"
    assert len(trace["retrieved_chunks"]) == 1
    assert trace["retrieved_chunks"][0]["filename"] == "测试文档.docx"


def test_kb_trace_persisted_on_ai_message(client, auth_headers):
    headers = auth_headers("laura")
    client.post("/chat", json={"message": "kb:什么是测试", "session_id": "kb-s"}, headers=headers)

    messages = client.get("/sessions/kb-s", headers=headers).json()["messages"]
    assert messages[0]["rag_trace"] is None
    assert messages[1]["rag_trace"]["tool_used"] is True


def test_upstream_rate_limit_maps_to_429(client, auth_headers):
    headers = auth_headers("mallet")
    response = client.post("/chat", json={"message": "err429:hi"}, headers=headers)
    assert response.status_code == 429
    assert "429" in response.json()["detail"]
