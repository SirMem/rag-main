"""文档管理接口行为基线(管理员权限、上传/列表/删除契约)。"""
import io

import pytest

import src.etl.loader as document_loader
from conftest import make_fake_chunks


@pytest.fixture
def parse_stub(monkeypatch):
    """在解析边界替身:返回与真实三级分块同构的确定性分块。"""

    def _fake_load_document(self, file_path, filename):
        return make_fake_chunks(filename)

    monkeypatch.setattr(document_loader.DocumentLoader, "load_document", _fake_load_document)


def _upload(client, headers, filename="测试文档.docx"):
    return client.post(
        "/documents/upload",
        files={"file": (filename, io.BytesIO(b"fake-binary"), "application/octet-stream")},
        headers=headers,
    )


def test_document_endpoints_require_admin(client, auth_headers):
    user_headers = auth_headers("ruth")
    assert client.get("/documents", headers=user_headers).status_code == 403
    assert _upload(client, user_headers).status_code == 403
    assert client.delete("/documents/x.docx", headers=user_headers).status_code == 403

    assert client.get("/documents").status_code == 401


def test_document_list_initially_empty(client, auth_headers):
    admin = auth_headers("admin1", role="admin", admin_code="admin-code-123")
    response = client.get("/documents", headers=admin)
    assert response.status_code == 200
    assert response.json() == {"documents": []}


def test_upload_accepted_and_processed(client, auth_headers, parse_stub):
    admin = auth_headers("admin2", role="admin", admin_code="admin-code-123")
    response = _upload(client, admin)
    assert response.status_code == 202  # 异步语义:立即受理,后台摄取
    body = response.json()
    assert body["filename"] == "测试文档.docx"
    assert body["document_id"] > 0
    assert body["version"] == 1
    assert body["status"] == "uploaded"

    documents = client.get("/documents", headers=admin).json()["documents"]
    assert len(documents) == 1
    assert documents[0]["filename"] == "测试文档.docx"
    assert documents[0]["file_type"] == "Word"
    assert documents[0]["chunk_count"] == 2


def test_upload_unsupported_extension_rejected(client, auth_headers):
    admin = auth_headers("admin3", role="admin", admin_code="admin-code-123")
    response = _upload(client, admin, filename="notes.txt")
    assert response.status_code == 400


def test_reupload_replaces_instead_of_duplicating(client, auth_headers, parse_stub):
    admin = auth_headers("admin4", role="admin", admin_code="admin-code-123")
    _upload(client, admin)
    _upload(client, admin)

    documents = client.get("/documents", headers=admin).json()["documents"]
    assert len(documents) == 1
    assert documents[0]["chunk_count"] == 2


def test_delete_document_removes_vectors(client, auth_headers, parse_stub):
    admin = auth_headers("admin5", role="admin", admin_code="admin-code-123")
    _upload(client, admin)

    deleted = client.delete("/documents/测试文档.docx", headers=admin)
    assert deleted.status_code == 200
    body = deleted.json()
    assert body["filename"] == "测试文档.docx"
    assert body["chunks_deleted"] == 2

    assert client.get("/documents", headers=admin).json()["documents"] == []
