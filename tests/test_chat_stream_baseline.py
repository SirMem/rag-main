"""SSE 流式问答协议基线:五类事件的格式与顺序。"""
from conftest import STREAM_PIECES, collect_sse_events


def _stream_events(client, headers, message, session_id="stream-s"):
    with client.stream(
        "POST",
        "/chat/stream",
        json={"message": message, "session_id": session_id},
        headers=headers,
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        return collect_sse_events(response)


def test_stream_requires_auth(client):
    response = client.post("/chat/stream", json={"message": "hi"})
    assert response.status_code == 401


def test_plain_stream_content_and_done(client, auth_headers):
    headers = auth_headers("nancy")
    events = _stream_events(client, headers, "随便聊聊")

    contents = [e for e in events if isinstance(e, dict) and e.get("type") == "content"]
    assert "".join(e["content"] for e in contents) == "".join(STREAM_PIECES)
    assert events[-1] == "[DONE]"
    assert not any(isinstance(e, dict) and e.get("type") == "error" for e in events)


def test_kb_stream_full_event_protocol(client, auth_headers):
    headers = auth_headers("oscar")
    events = _stream_events(client, headers, "kb:什么是测试")

    steps = [e for e in events if isinstance(e, dict) and e.get("type") == "rag_step"]
    contents = [e for e in events if isinstance(e, dict) and e.get("type") == "content"]
    traces = [e for e in events if isinstance(e, dict) and e.get("type") == "trace"]

    # rag_step: 数量与结构
    assert len(steps) == 2
    for step in steps:
        assert set(step["step"].keys()) == {"icon", "label", "detail"}

    # rag_step 在首个 content 之前实时推送
    first_content_idx = events.index(contents[0])
    assert all(events.index(s) < first_content_idx for s in steps)

    # content 逐块可拼接
    assert "".join(e["content"] for e in contents) == "".join(STREAM_PIECES)

    # trace 在全部 content 之后、[DONE] 之前
    assert len(traces) == 1
    assert traces[0]["rag_trace"]["tool_used"] is True
    assert events.index(traces[0]) > events.index(contents[-1])
    assert events[-1] == "[DONE]"


def test_stream_error_event_then_done(client, auth_headers):
    headers = auth_headers("peggy")
    events = _stream_events(client, headers, "boom:请触发异常")

    errors = [e for e in events if isinstance(e, dict) and e.get("type") == "error"]
    assert len(errors) == 1
    assert "stream exploded" in errors[0]["content"]
    assert events[-1] == "[DONE]"


def test_stream_persists_full_response(client, auth_headers):
    headers = auth_headers("quinn")
    _stream_events(client, headers, "随便聊聊", session_id="persist-s")

    messages = client.get("/sessions/persist-s", headers=headers).json()["messages"]
    assert [m["type"] for m in messages] == ["human", "ai"]
    assert messages[1]["content"] == "".join(STREAM_PIECES)
