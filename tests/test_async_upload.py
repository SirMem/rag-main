"""异步上传:202 语义、状态查询、失败重试(幂等)、启动自愈。"""
import io

import pytest

from conftest import MILVUS_ROWS, make_fake_chunks
from fakes import FakeDocumentRegistry, FakeMilvusManager, FakeParentChunkStore
from src.core.knowledge_base import KnowledgeBaseService
from src.infrastructure.embedding import EmbeddingService
from src.models.document_status import DocumentStatus


@pytest.fixture
def admin(auth_headers):
    return auth_headers("async-admin", role="admin", admin_code="admin-code-123")


@pytest.fixture
def parse_stub(monkeypatch):
    import src.etl.loader as loader_module

    def _fake_load_document(self, file_path, filename):
        return make_fake_chunks(filename)

    monkeypatch.setattr(loader_module.DocumentLoader, "load_document", _fake_load_document)


def _upload(client, headers, filename="异步.docx"):
    return client.post(
        "/documents/upload",
        files={"file": (filename, io.BytesIO(b"fake"), "application/octet-stream")},
        headers=headers,
    )


class TestStatusEndpoint:
    def test_status_tracks_to_active(self, client, admin, parse_stub):
        _upload(client, admin)
        status = client.get("/documents/异步.docx/status", headers=admin)
        assert status.status_code == 200
        body = status.json()
        assert body["status"] == "active"
        assert body["leaf_count"] == 2
        assert body["parent_count"] == 2
        assert body["created_at"] and body["updated_at"]

    def test_unknown_document_404(self, client, admin):
        response = client.get("/documents/不存在.docx/status", headers=admin)
        assert response.status_code == 404

    def test_status_requires_admin(self, client, auth_headers):
        user = auth_headers("async-user")
        assert client.get("/documents/x.docx/status", headers=user).status_code == 403


class TestRetryEndpoint:
    def test_retry_after_fix_reaches_active_without_duplicates(self, client, admin, monkeypatch):
        import src.etl.loader as loader_module

        # 首次上传:解析失败
        def _broken(self, file_path, filename):
            raise RuntimeError("第一次解析失败")

        monkeypatch.setattr(loader_module.DocumentLoader, "load_document", _broken)
        _upload(client, admin, filename="重试.docx")
        assert client.get("/documents/重试.docx/status", headers=admin).json()["status"] == "failed"

        # 修复后重试
        def _fixed(self, file_path, filename):
            return make_fake_chunks(filename)

        monkeypatch.setattr(loader_module.DocumentLoader, "load_document", _fixed)
        retry = client.post("/documents/重试.docx/retry", headers=admin)
        assert retry.status_code == 202

        status = client.get("/documents/重试.docx/status", headers=admin).json()
        assert status["status"] == "active"
        assert status["leaf_count"] == 2
        # 幂等:重试后向量库无重复数据
        rows = [r for r in MILVUS_ROWS if r.get("filename") == "重试.docx"]
        assert len(rows) == 2

    def test_retry_without_fix_fails_again_with_reason(self, client, admin, monkeypatch):
        import src.etl.loader as loader_module

        def _broken(self, file_path, filename):
            raise RuntimeError("仍然损坏")

        monkeypatch.setattr(loader_module.DocumentLoader, "load_document", _broken)
        _upload(client, admin, filename="仍坏.docx")
        retry = client.post("/documents/仍坏.docx/retry", headers=admin)
        assert retry.status_code == 202

        status = client.get("/documents/仍坏.docx/status", headers=admin).json()
        assert status["status"] == "failed"
        assert "仍然损坏" in status["error_message"]

    def test_retry_active_document_conflicts(self, client, admin, parse_stub):
        _upload(client, admin, filename="健康.docx")
        response = client.post("/documents/健康.docx/retry", headers=admin)
        assert response.status_code == 409

    def test_retry_unknown_document_404(self, client, admin):
        assert client.post("/documents/未知.docx/retry", headers=admin).status_code == 404


class TestStartupRecovery:
    def _service(self, tmp_path, registry):
        return KnowledgeBaseService(
            vector_store=FakeMilvusManager(),
            parent_store=FakeParentChunkStore(),
            embedder=EmbeddingService(state_path=tmp_path / "bm25.json"),
            pipeline=None,
            registry=registry,
            upload_dir=tmp_path / "docs",
        )

    def test_in_flight_documents_marked_failed(self, tmp_path):
        registry = FakeDocumentRegistry()
        stuck = registry.create_or_replace("卡住.docx", "Word")
        registry.transition(stuck["id"], DocumentStatus.PARSING)
        healthy = registry.create_or_replace("完好.docx", "Word")
        for status in (DocumentStatus.PARSING, DocumentStatus.CHUNKING, DocumentStatus.INDEXING, DocumentStatus.ACTIVE):
            registry.transition(healthy["id"], status)

        recovered = self._service(tmp_path, registry).recover_stale_documents()

        assert recovered == 1
        assert registry.get_by_filename("卡住.docx")["status"] == "failed"
        assert "进程中断" in registry.get_by_filename("卡住.docx")["error_message"]
        assert registry.get_by_filename("完好.docx")["status"] == "active"

    def test_recovered_document_can_retry(self, tmp_path):
        registry = FakeDocumentRegistry()
        record = registry.create_or_replace("恢复.docx", "Word")
        registry.transition(record["id"], DocumentStatus.PARSING)

        service = self._service(tmp_path, registry)
        service.recover_stale_documents()
        # 原始文件仍在 → 可重试回 uploaded
        service.upload_dir.mkdir(parents=True, exist_ok=True)
        (service.upload_dir / "恢复.docx").write_bytes(b"x")
        retried = service.retry("恢复.docx")
        assert retried["status"] == "uploaded"
