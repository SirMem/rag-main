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
        pass


class TestKnowledgeBaseService:
    @pytest.fixture
    def service(self, tmp_path):
        self.vector_store = FakeMilvusManager()
        self.parent_store = FakeParentChunkStore()
        self.embedder = EmbeddingService(state_path=tmp_path / "bm25.json")
        self.pipeline = _RecordingPipeline()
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

    def test_upload_cleans_old_data_then_ingests(self, service):
        # 预置同名文档旧数据
        self.vector_store.insert([
            {"filename": "报告.docx", "file_type": "Word", "chunk_level": 3, "text": "旧内容", "chunk_id": "old"}
        ])
        self.parent_store.upsert_documents([{"chunk_id": "old-p", "filename": "报告.docx", "text": "旧父块"}])
        self.embedder.increment_add_documents(["旧内容"])

        service.upload("报告.docx", b"binary")

        assert self.pipeline.calls == ["报告.docx"]
        assert self.vector_store.query('filename == "报告.docx"') == []  # 旧向量已清理
        assert self.parent_store.chunks == {}
        assert self.embedder._total_docs == 0  # BM25 统计对称扣减
        assert (service.upload_dir / "报告.docx").read_bytes() == b"binary"
        # documents 记录经状态机推进到 active
        record = self.registry.get_by_filename("报告.docx")
        assert record["status"] == "active"
        assert [h["status"] for h in record["status_history"]] == [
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
    def load(self, user_id, session_id):
        return []

    def save(self, *args, **kwargs):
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
