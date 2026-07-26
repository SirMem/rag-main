"""core 业务模块单测:全部注入 fake 依赖,无 Docker/HTTP。"""
import pytest

from fakes import FakeDocumentRegistry, FakeMilvusManager, FakeParentChunkStore
from src.core.chat import ChatService
from src.core.identity import IdentityService, get_password_hash
from src.core.knowledge_base import KnowledgeBaseService
from src.infrastructure.embedding import EmbeddingService
from src.models.domain import UserRecord
from src.models.errors import (
    AuthError,
    ConflictError,
    PermissionDeniedError,
    UpstreamRateLimitError,
    UpstreamServiceError,
    ValidationError,
)


class FakeUserRepository:
    def __init__(self):
        self.users: dict[str, UserRecord] = {}
        self._next_id = 0

    def get_by_username(self, db, username):
        return self.users.get(username)

    def create(self, db, username, password_hash, role):
        self._next_id += 1
        record = UserRecord(id=self._next_id, username=username, password_hash=password_hash, role=role)
        self.users[username] = record
        return record


class TestIdentityService:
    @pytest.fixture
    def service(self):
        return IdentityService(FakeUserRepository())

    def test_register_and_login_roundtrip(self, service):
        result = service.register(None, "alice", "pw123", None, None)
        assert result.role == "user" and result.access_token

        login = service.login(None, "alice", "pw123")
        assert login.username == "alice"

    def test_register_validation_and_conflict(self, service):
        with pytest.raises(ValidationError):
            service.register(None, "  ", "", None, None)
        service.register(None, "bob", "pw123", None, None)
        with pytest.raises(ConflictError):
            service.register(None, "bob", "pw123", None, None)

    def test_admin_invite_code_rules(self, service):
        assert service.register(None, "root", "pw", "admin", "admin-code-123").role == "admin"
        with pytest.raises(PermissionDeniedError):
            service.register(None, "mallory", "pw", "admin", "wrong")

    def test_login_wrong_password(self, service):
        service.register(None, "carol", "pw123", None, None)
        with pytest.raises(AuthError):
            service.login(None, "carol", "nope")
        with pytest.raises(AuthError):
            service.login(None, "ghost", "pw")

    def test_token_resolves_user(self, service):
        service.register(None, "dave", "pw123", None, None)
        token = service.create_access_token("dave", "user")
        user = service.get_user_by_token(None, token)
        assert user.username == "dave"
        with pytest.raises(AuthError):
            service.get_user_by_token(None, "not-a-token")

    def test_require_admin(self):
        admin = UserRecord(id=1, username="a", password_hash=get_password_hash("x"), role="admin")
        plain = UserRecord(id=2, username="b", password_hash=get_password_hash("x"), role="user")
        assert IdentityService.require_admin(admin) is admin
        with pytest.raises(PermissionDeniedError):
            IdentityService.require_admin(plain)


class _RecordingPipeline:
    """按阶段记录调用的管线替身,分块结构与真实三级分块同构。"""

    def __init__(self):
        self.calls = []

    def parse_chunks(self, file_path, filename):
        from conftest import make_fake_chunks

        self.calls.append(filename)
        return make_fake_chunks(filename)

    def partition(self, chunks):
        parents = [c for c in chunks if c["chunk_level"] in (1, 2)]
        leaves = [c for c in chunks if c["chunk_level"] == 3]
        return parents, leaves

    def index(self, parents, leaves):
        self.embedder.increment_add_documents([leaf["text"] for leaf in leaves])
        self.vector_store.insert([dict(leaf, dense_embedding=[0.1], sparse_embedding={}) for leaf in leaves])
        self.parent_store.upsert_documents(parents)


class TestKnowledgeBaseService:
    @pytest.fixture
    def service(self, tmp_path):
        self.vector_store = FakeMilvusManager()
        self.parent_store = FakeParentChunkStore()
        self.embedder = EmbeddingService(state_path=tmp_path / "bm25.json")
        self.pipeline = _RecordingPipeline()
        self.pipeline.vector_store = self.vector_store
        self.pipeline.parent_store = self.parent_store
        self.pipeline.embedder = self.embedder
        self.registry = FakeDocumentRegistry()
        return KnowledgeBaseService(
            vector_store=self.vector_store,
            parent_store=self.parent_store,
            embedder=self.embedder,
            pipeline=self.pipeline,
            registry=self.registry,
            upload_dir=tmp_path / "docs",
        )

    def test_filename_validation(self, service):
        with pytest.raises(ValidationError):
            service.validate_filename("")
        with pytest.raises(ValidationError):
            service.validate_filename("notes.txt")
        service.validate_filename("报告.pdf")

    def test_upload_replaces_old_version_after_switch(self, service):
        # v1 完整上传后,重新上传产生 v2:旧版本数据在切换后被清理
        service.upload("报告.docx", b"v1")
        v1_rows = self.vector_store.query('filename == "报告.docx"')
        assert v1_rows and all(r["doc_version"] == 1 for r in v1_rows)

        service.upload("报告.docx", b"v2")

        assert self.pipeline.calls == ["报告.docx", "报告.docx"]
        rows = self.vector_store.query('filename == "报告.docx"')
        assert rows and all(r["doc_version"] == 2 for r in rows)  # v1 向量已清理
        assert all(key[1] == 2 for key in self.parent_store.chunks)  # v1 父块已清理
        # BM25 统计只保留一个版本的语料(2 个叶子块)
        assert self.embedder._total_docs == 2
        assert (service.upload_dir / "报告.docx").read_bytes() == b"v2"
        # documents 只剩 v2 一条 active 记录(superseded v1 已清理)
        records = self.registry.list_by_filename("报告.docx")
        assert len(records) == 1
        assert records[0]["version"] == 2
        assert records[0]["status"] == "active"
        assert [h["status"] for h in records[0]["status_history"]] == [
            "uploaded", "parsing", "chunking", "indexing", "active"
        ]

    def test_delete_returns_count_and_decrements_bm25(self, service):
        self.vector_store.insert([
            {"filename": "x.docx", "file_type": "Word", "chunk_level": 3, "text": "内容甲", "chunk_id": "a"},
            {"filename": "x.docx", "file_type": "Word", "chunk_level": 3, "text": "内容乙", "chunk_id": "b"},
        ])
        self.embedder.increment_add_documents(["内容甲", "内容乙"])

        assert service.delete("x.docx") == 2
        assert self.embedder._total_docs == 0

    def test_list_documents_reads_registry_not_vector_store(self, service):
        service.upload("a.docx", b"x")
        self.vector_store.rows.clear()  # 清空向量库,列表仍来自 documents 表
        docs = service.list_documents()
        assert len(docs) == 1
        assert docs[0]["filename"] == "a.docx"
        assert docs[0]["chunk_count"] == 2
        assert docs[0]["status"] == "active"
        assert docs[0]["version"] == 1

    def test_upload_failure_records_stage_and_reason(self, service, monkeypatch):
        def _broken_parse(file_path, filename):
            raise RuntimeError("corrupt document")

        monkeypatch.setattr(self.pipeline, "parse_chunks", _broken_parse)
        import pytest as _pytest

        with _pytest.raises(RuntimeError):
            service.upload("bad.docx", b"x")

        record = self.registry.get_by_filename("bad.docx")
        assert record["status"] == "failed"
        assert record["failed_stage"] == "parsing"
        assert "corrupt document" in record["error_message"]


class _StatusError(Exception):
    def __init__(self, message, status_code):
        super().__init__(message)
        self.status_code = status_code


class _StubConversations:
    def load_context(self, user_id, session_id):
        return []

    def get_context_records(self, user_id, session_id):
        return "", []

    def append_turn(self, *args, **kwargs):
        pass

    def set_summary(self, *args, **kwargs):
        pass


class TestChatServiceUpstreamMapping:
    def _service(self, exc):
        class _RaisingAgent:
            def invoke(self, payload, config=None):
                raise exc

        service = ChatService(chat_model=None, rag_engine=None, conversations=_StubConversations())
        service._build_agent = lambda ctx: _RaisingAgent()
        return service

    def test_429_maps_to_rate_limit_error(self):
        with pytest.raises(UpstreamRateLimitError):
            self._service(_StatusError("quota", 429)).chat("hi", "u", "s")

    def test_other_status_maps_to_upstream_error(self):
        with pytest.raises(UpstreamServiceError) as excinfo:
            self._service(_StatusError("forbidden", 403)).chat("hi", "u", "s")
        assert excinfo.value.status_code == 403

    def test_unknown_exception_passes_through(self):
        with pytest.raises(RuntimeError):
            self._service(RuntimeError("boom")).chat("hi", "u", "s")
