"""会话接口行为基线。"""


def test_sessions_require_auth(client):
    assert client.get("/sessions").status_code == 401
    assert client.get("/sessions/some-id").status_code == 401
    assert client.delete("/sessions/some-id").status_code == 401


def test_session_list_initially_empty(client, auth_headers):
    headers = auth_headers("eve")
    response = client.get("/sessions", headers=headers)
    assert response.status_code == 200
    assert response.json() == {"sessions": []}


def test_chat_creates_session_with_messages(client, auth_headers):
    headers = auth_headers("frank")
    chat = client.post("/chat", json={"message": "你好", "session_id": "s1"}, headers=headers)
    assert chat.status_code == 200

    sessions = client.get("/sessions", headers=headers).json()["sessions"]
    assert len(sessions) == 1
    assert sessions[0]["session_id"] == "s1"
    assert sessions[0]["message_count"] == 2
    assert sessions[0]["updated_at"]

    messages = client.get("/sessions/s1", headers=headers).json()["messages"]
    assert [m["type"] for m in messages] == ["human", "ai"]
    assert messages[0]["content"] == "你好"
    assert messages[1]["content"] == "回答: 你好"
    assert all(m["timestamp"] for m in messages)


def test_sessions_are_isolated_per_user(client, auth_headers):
    headers_a = auth_headers("grace")
    headers_b = auth_headers("heidi")

    client.post("/chat", json={"message": "hi", "session_id": "shared-name"}, headers=headers_a)

    assert client.get("/sessions", headers=headers_b).json()["sessions"] == []
    assert client.get("/sessions/shared-name", headers=headers_b).json()["messages"] == []


def test_delete_session(client, auth_headers):
    headers = auth_headers("ivan")
    client.post("/chat", json={"message": "hi", "session_id": "doomed"}, headers=headers)

    deleted = client.delete("/sessions/doomed", headers=headers)
    assert deleted.status_code == 200
    assert deleted.json()["session_id"] == "doomed"

    assert client.get("/sessions", headers=headers).json()["sessions"] == []
    assert client.delete("/sessions/doomed", headers=headers).status_code == 404
