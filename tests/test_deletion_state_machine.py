"""删除路径纳入状态机:三处存储最终一致、失败可见可重试、无静默吞错。"""
import io

import pytest

from conftest import make_fake_chunks
from fakes import FakeDocumentRegistry, FakeMilvusManager, FakeParentChunkStore
from src.core.knowledge_base import KnowledgeBaseService
from src.infrastructure.embedding import EmbeddingService
from src.models.document_status import DocumentStatus
from src.models.errors import ConflictError


class _ChunkPipeline:
    def parse_chunks(self, file_path, filename):
        return [dict(c) for c in make_fake_chunks(filename)]

    def partition(self, chunks):
        return (
            [c for c in chunks if c["chunk_level"] in (1, 2)],
            [c for c in chunks if c["chunk_level"] == 3],
        )

    def index(self, parents, leaves):
        self.embedder.increment_add_documents([leaf["text"] for leaf in leaves])
        self.vector_store.insert([dict(leaf, dense_embedding=[0.1], sparse_embedding={}) for leaf in leaves])
        self.parent_store.upsert_documents(parents)


@pytest.fixture
def env(tmp_path):
    vector_store = FakeMilvusManager()
    parent_store = FakeParentChunkStore()
    registry = FakeDocumentRegistry()
    embedder = EmbeddingService(state_path=tmp_path / "bm25.json")
    pipeline = _ChunkPipeline()
    pipeline.vector_store = vector_store
    pipeline.parent_store = parent_store
    pipeline.embedder = embedder
    service = KnowledgeBaseService(
        vector_store=vector_store,
        parent_store=parent_store,
        embedder=embedder,
        pipeline=pipeline,
        registry=registry,
        upload_dir=tmp_path / "docs",
    )
    return service, vector_store, parent_store, registry, embedder


class TestDeletionConvergence:
    def test_successful_delete_leaves_no_orphans(self, env):
        service, vector_store, parent_store, registry, embedder = env
        service.upload("目标.docx", b"x")

        deleted = service.delete("目标.docx")

        assert deleted == 2
        assert vector_store.rows == []
        assert parent_store.chunks == {}
        assert embedder._total_docs == 0  # BM25 对称扣减
        assert registry.get_by_filename("目标.docx") is None

    def test_cleanup_failure_recorded_and_retry_converges(self, env, monkeypatch):
        service, vector_store, parent_store, registry, embedder = env
        service.upload("顽固.docx", b"x")

        # 注入向量库删除故障
        real_delete = vector_store.delete

        def _broken_delete(filter_expr):
            raise RuntimeError("milvus 连接中断")

        monkeypatch.setattr(vector_store, "delete", _broken_delete)
        with pytest.raises(RuntimeError):
            service.delete("顽固.docx")

        record = registry.get_by_filename("顽固.docx")
        assert record["status"] == "failed"
        assert record["failed_stage"] == "cleanup"
        assert "milvus 连接中断" in record["error_message"]

        # 修复后经 retry 收敛:三处存储全部清理,记录移除
        monkeypatch.setattr(vector_store, "delete", real_delete)
        result = service.retry("顽固.docx")
        assert result["status"] == "deleted"
        assert vector_store.rows == []
        assert parent_store.chunks == {}
        assert registry.get_by_filename("顽固.docx") is None

    def test_delete_during_processing_conflicts(self, env):
        service, _, _, registry, _ = env
        record = registry.create_version("处理中.docx", "Word")
        registry.transition(record["id"], DocumentStatus.PARSING)

        with pytest.raises(ConflictError):
            service.delete("处理中.docx")

    def test_delete_failed_document_allowed(self, env):
        service, _, _, registry, _ = env
        record = registry.create_version("失败文档.docx", "Word")
        registry.fail(record["id"], "parsing", "解析失败")

        service.delete("失败文档.docx")
        assert registry.get_by_filename("失败文档.docx") is None

    def test_stuck_deleting_recovered_at_startup(self, env):
        service, _, _, registry, _ = env
        record = registry.create_version("卡删.docx", "Word")
        for status in (DocumentStatus.PARSING, DocumentStatus.CHUNKING, DocumentStatus.INDEXING):
            registry.transition(record["id"], status)
        registry.activate(record["id"])
        registry.transition(record["id"], DocumentStatus.DELETING)

        assert service.recover_stale_documents() == 1
        recovered = registry.get_by_filename("卡删.docx")
        assert recovered["status"] == "failed"
        assert recovered["failed_stage"] == "cleanup"
        assert "删除未完成" in recovered["error_message"]


class TestDeletionOverApi:
    @pytest.fixture
    def admin(self, auth_headers):
        return auth_headers("del-admin", role="admin", admin_code="admin-code-123")

    @pytest.fixture
    def parse_stub(self, monkeypatch):
        import src.etl.loader as loader_module

        def _fake_load_document(self, file_path, filename):
            return make_fake_chunks(filename)

        monkeypatch.setattr(loader_module.DocumentLoader, "load_document", _fake_load_document)

    def test_cleanup_failure_visible_then_retry_completes(self, client, admin, parse_stub, monkeypatch):
        client.post(
            "/documents/upload",
            files={"file": ("删除重试.docx", io.BytesIO(b"x"), "application/octet-stream")},
            headers=admin,
        )

        milvus = client.app.state.container.milvus_manager
        real_delete = milvus.delete
        monkeypatch.setattr(milvus, "delete", lambda expr: (_ for _ in ()).throw(RuntimeError("存储故障")))

        assert client.delete("/documents/删除重试.docx", headers=admin).status_code == 500

        status = client.get("/documents/删除重试.docx/status", headers=admin).json()
        assert status["status"] == "failed"
        assert status["failed_stage"] == "cleanup"
        assert "存储故障" in status["error_message"]

        monkeypatch.setattr(milvus, "delete", real_delete)
        retry = client.post("/documents/删除重试.docx/retry", headers=admin)
        assert retry.status_code == 202
        assert retry.json()["status"] == "deleted"

        assert client.get("/documents/删除重试.docx/status", headers=admin).status_code == 404
        assert client.get("/documents", headers=admin).json()["documents"] == []
