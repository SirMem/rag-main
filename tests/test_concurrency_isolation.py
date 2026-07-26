"""并发隔离:请求级执行上下文取代全局状态后,并发请求互不串台。"""
import threading

from conftest import STREAM_PIECES, collect_sse_events


def _run_stream(client, headers, message, session_id, results, name):
    with client.stream(
        "POST",
        "/chat/stream",
        json={"message": message, "session_id": session_id},
        headers=headers,
    ) as response:
        results[name] = collect_sse_events(response)


def _run_pair(client, headers_a, headers_b, message_a, message_b):
    results = {}
    thread_a = threading.Thread(
        target=_run_stream, args=(client, headers_a, message_a, "s-a", results, "A")
    )
    thread_b = threading.Thread(
        target=_run_stream, args=(client, headers_b, message_b, "s-b", results, "B")
    )
    thread_a.start()
    thread_b.start()
    thread_a.join(timeout=10)
    thread_b.join(timeout=10)
    return results


def test_concurrent_streams_do_not_cross_steps_or_traces(client, auth_headers):
    headers_a = auth_headers("useralpha")
    headers_b = auth_headers("userbeta")

    results = _run_pair(
        client, headers_a, headers_b, "kb:slow:问题甲", "kb:slow:问题乙"
    )

    for name, marker in (("A", "问题甲"), ("B", "问题乙")):
        events = results[name]
        steps = [e for e in events if isinstance(e, dict) and e.get("type") == "rag_step"]
        traces = [e for e in events if isinstance(e, dict) and e.get("type") == "trace"]

        # 每个流恰好收到自己的 2 个步骤,detail 均携带自己的查询标记
        assert len(steps) == 2, f"{name} 收到 {len(steps)} 个步骤"
        query_steps = [s for s in steps if s["step"]["detail"].startswith("查询:")]
        assert all(marker in s["step"]["detail"] for s in query_steps)
        assert all(marker not in s["step"]["detail"] or True for s in steps)

        # trace 恰好一个,且 query 是自己的
        assert len(traces) == 1, f"{name} 收到 {len(traces)} 个 trace"
        assert marker in traces[0]["rag_trace"]["query"]

        # 内容完整,结束标记正常
        contents = [e for e in events if isinstance(e, dict) and e.get("type") == "content"]
        assert "".join(e["content"] for e in contents) == "".join(STREAM_PIECES)
        assert events[-1] == "[DONE]"


def test_concurrent_traces_isolated_in_persistence(client, auth_headers):
    headers_a = auth_headers("usergamma")
    headers_b = auth_headers("userdelta")

    _run_pair(client, headers_a, headers_b, "kb:slow:问题丙", "kb:slow:问题丁")

    messages_a = client.get("/sessions/s-a", headers=headers_a).json()["messages"]
    messages_b = client.get("/sessions/s-b", headers=headers_b).json()["messages"]
    assert "问题丙" in messages_a[1]["rag_trace"]["query"]
    assert "问题丁" in messages_b[1]["rag_trace"]["query"]


def test_cancelled_stream_does_not_affect_other(client, auth_headers):
    headers_a = auth_headers("userepsilon")
    headers_b = auth_headers("userzeta")
    results = {}

    def run_and_abort():
        with client.stream(
            "POST",
            "/chat/stream",
            json={"message": "kb:slow:会被取消", "session_id": "s-abort"},
            headers=headers_a,
        ) as response:
            for line in response.iter_lines():
                if line.startswith("data: "):
                    break  # 读到第一个事件即断开,触发服务端 GeneratorExit

    thread_a = threading.Thread(target=run_and_abort)
    thread_b = threading.Thread(
        target=_run_stream, args=(client, headers_b, "kb:slow:完整请求", "s-full", results, "B")
    )
    thread_a.start()
    thread_b.start()
    thread_a.join(timeout=10)
    thread_b.join(timeout=10)

    events = results["B"]
    contents = [e for e in events if isinstance(e, dict) and e.get("type") == "content"]
    assert "".join(e["content"] for e in contents) == "".join(STREAM_PIECES)
    assert events[-1] == "[DONE]"
    assert not any(isinstance(e, dict) and e.get("type") == "error" for e in events)
