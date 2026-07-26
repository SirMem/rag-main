"""认证接口行为基线。"""


def test_register_returns_token_and_role(client):
    response = client.post("/auth/register", json={"username": "alice", "password": "pw123456"})
    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["username"] == "alice"
    assert body["role"] == "user"
    assert body["access_token"]


def test_register_duplicate_username_conflicts(client):
    client.post("/auth/register", json={"username": "bob", "password": "pw123456"})
    response = client.post("/auth/register", json={"username": "bob", "password": "pw123456"})
    assert response.status_code == 409


def test_register_empty_fields_rejected(client):
    response = client.post("/auth/register", json={"username": "  ", "password": ""})
    assert response.status_code == 400


def test_register_admin_with_correct_invite_code(client):
    response = client.post(
        "/auth/register",
        json={"username": "root", "password": "pw123456", "role": "admin", "admin_code": "admin-code-123"},
    )
    assert response.status_code == 200
    assert response.json()["role"] == "admin"


def test_register_admin_with_wrong_invite_code_forbidden(client):
    response = client.post(
        "/auth/register",
        json={"username": "mallory", "password": "pw123456", "role": "admin", "admin_code": "wrong"},
    )
    assert response.status_code == 403


def test_login_success_and_wrong_password(client):
    client.post("/auth/register", json={"username": "carol", "password": "pw123456"})

    ok = client.post("/auth/login", json={"username": "carol", "password": "pw123456"})
    assert ok.status_code == 200
    assert ok.json()["username"] == "carol"

    bad = client.post("/auth/login", json={"username": "carol", "password": "nope"})
    assert bad.status_code == 401


def test_me_requires_and_reflects_token(client, auth_headers):
    headers = auth_headers("dave")
    me = client.get("/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json() == {"username": "dave", "role": "user"}

    anonymous = client.get("/auth/me")
    assert anonymous.status_code == 401
