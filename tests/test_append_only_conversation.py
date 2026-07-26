"""会话追加写入:写入量恒定、序号连续、并发不丢消息、摘要不改写历史。"""
import threading

from sqlalchemy import text

from src.infrastructure.database import get_engine


def _message_row_count() -> int:
    with get_engine().connect() as conn:
        return conn.execute(text("SELECT COUNT(*) FROM chat_messages")).scalar()


def _seqs(client, headers, session_id):
    with get_engine().connect() as conn:
        rows = conn.execute(
            text(
                "SELECT m.seq FROM chat_messages m "
                "JOIN chat_sessions s ON m.session_ref_id = s.id "
                "WHERE s.session_id = :sid ORDER BY m.seq"
            ),
            {"sid": session_id},
        ).fetchall()
    return [r[0] for r in rows]


def test_each_turn_writes_constant_rows(client, auth_headers):
    headers = auth_headers("append-user")
    for turn in range(5):
        before = _message_row_count()
        client.post("/chat", json={"message": f"第{turn}轮", "session_id": "growth"}, headers=headers)
        # 每轮写入恒为 2 行(human+ai),与会话总长度无关
        assert _message_row_count() - before == 2


def test_seq_is_continuous_and_ordered(client, auth_headers):
    headers = auth_headers("seq-user")
    for turn in range(3):
        client.post("/chat", json={"message": f"消息{turn}", "session_id": "seq-s"}, headers=headers)

    assert _seqs(client, headers, "seq-s") == [1, 2, 3, 4, 5, 6]

    messages = client.get("/sessions/seq-s", headers=headers).json()["messages"]
    assert [m["type"] for m in messages] == ["human", "ai"] * 3
    assert [m["content"] for m in messages][::2] == ["消息0", "消息1", "消息2"]


def test_concurrent_turns_lose_nothing(client, auth_headers):
    headers = auth_headers("race-user")
    client.post("/chat", json={"message": "预热", "session_id": "race-s"}, headers=headers)

    def _send(text_):
        client.post("/chat", json={"message": text_, "session_id": "race-s"}, headers=headers)

    threads = [threading.Thread(target=_send, args=(f"并发{i}",)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    messages = client.get("/sessions/race-s", headers=headers).json()["messages"]
    assert len(messages) == 8  # 1 预热轮 + 3 并发轮,每轮 2 条
    assert _seqs(client, headers, "race-s") == list(range(1, 9))
    contents = {m["content"] for m in messages if m["type"] == "human"}
    assert contents == {"预热", "并发0", "并发1", "并发2"}


def test_summary_checkpoint_does_not_rewrite_history(client, auth_headers, monkeypatch):
    import src.core.chat as chat_module

    monkeypatch.setattr(chat_module, "SUMMARY_TRIGGER", 6)
    monkeypatch.setattr(chat_module, "SUMMARY_KEEP_FROM", 4)
    monkeypatch.setattr(
        chat_module.ChatService, "_summarize_records", lambda self, records: "这是压缩摘要"
    )

    headers = auth_headers("compact-user")
    # 第一轮带溯源,验证压缩后溯源不丢
    client.post("/chat", json={"message": "kb:第一问", "session_id": "c-s"}, headers=headers)
    for turn in range(4):
        client.post("/chat", json={"message": f"闲聊{turn}", "session_id": "c-s"}, headers=headers)

    # 历史消息全量保留(10 条),溯源仍绑定在第一轮 ai 消息上
    messages = client.get("/sessions/c-s", headers=headers).json()["messages"]
    assert len(messages) == 10
    assert messages[1]["rag_trace"]["tool_used"] is True

    # 会话上已记录摘要检查点
    store = client.app.state.container.conversation_store
    summary, records = store.get_context_records("compact-user", "c-s")
    assert summary.startswith("这是压缩摘要") or "这是压缩摘要" in summary
    assert len(records) < 10  # 上下文只含检查点之后的消息

    # 压缩后继续对话不受影响
    response = client.post("/chat", json={"message": "压缩后再问", "session_id": "c-s"}, headers=headers)
    assert response.status_code == 200
    assert len(client.get("/sessions/c-s", headers=headers).json()["messages"]) == 12
