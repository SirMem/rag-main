"""documents 状态机:转移规则穷举 + API 级状态可见性(经真实 SQLite 仓储)。"""
import pytest

from conftest import make_fake_chunks
from src.models.document_status import ALLOWED_TRANSITIONS, DocumentStatus, validate_transition
from src.models.errors import InvalidStateTransition


class TestTransitionRules:
    def test_happy_path_is_legal(self):
        path = ["uploaded", "parsing", "chunking", "indexing", "active", "superseded"]
        for current, new in zip(path, path[1:]):
            validate_transition(current, new)

    def test_every_ingest_stage_may_fail_and_retry(self):
        for stage in ("uploaded", "parsing", "chunking", "indexing"):
            validate_transition(stage, "failed")
        validate_transition("failed", "uploaded")  # 重试回到起点

    def test_illegal_transitions_rejected_exhaustively(self):
        all_statuses = [s.value for s in DocumentStatus]
        for current in DocumentStatus:
            allowed = {s.value for s in ALLOWED_TRANSITIONS[current]}
            for new in all_statuses:
                if new in allowed:
                    validate_transition(current.value, new)
                else:
                    with pytest.raises(InvalidStateTransition):
                        validate_transition(current.value, new)

    def test_unknown_status_rejected(self):
        with pytest.raises(InvalidStateTransition):
            validate_transition("uploaded", "vaporized")
        with pytest.raises(InvalidStateTransition):
            validate_transition("nonsense", "parsing")


class TestRegistryTransitionEnforcement:
    """真实 DocumentRegistry(SQLite)拒绝非法转移。"""

    @pytest.fixture
    def registry(self, client):
        return client.app.state.container.document_registry

    def test_registry_rejects_illegal_transition(self, registry):
        record = registry.create_or_replace("guard.docx", "Word")
        with pytest.raises(InvalidStateTransition):
            registry.transition(record["id"], DocumentStatus.ACTIVE)  # uploaded → active 非法

    def test_registry_records_history_with_timestamps(self, registry):
        record = registry.create_or_replace("hist.docx", "Word")
        registry.transition(record["id"], DocumentStatus.PARSING)
        updated = registry.transition(record["id"], DocumentStatus.CHUNKING)
        statuses = [h["status"] for h in updated["status_history"]]
        assert statuses == ["uploaded", "parsing", "chunking"]
        assert all(h["at"] for h in updated["status_history"])


@pytest.fixture
def parse_stub(monkeypatch):
    import src.etl.loader as loader_module

    def _fake_load_document(self, file_path, filename):
        return make_fake_chunks(filename)

    monkeypatch.setattr(loader_module.DocumentLoader, "load_document", _fake_load_document)


def _upload(client, headers, filename="状态.docx", payload=b"fake"):
    import io

    return client.post(
        "/documents/upload",
        files={"file": (filename, io.BytesIO(payload), "application/octet-stream")},
        headers=headers,
    )


class TestDocumentStatusOverApi:
    @pytest.fixture
    def admin(self, auth_headers):
        return auth_headers("sm-admin", role="admin", admin_code="admin-code-123")

    def test_successful_upload_visible_as_active(self, client, admin, parse_stub):
        assert _upload(client, admin).status_code == 202

        documents = client.get("/documents", headers=admin).json()["documents"]
        assert len(documents) == 1
        doc = documents[0]
        assert doc["status"] == "active"
        assert doc["version"] == 1
        assert doc["chunk_count"] == 2
        assert doc["failed_stage"] is None

    def test_parse_failure_visible_as_failed_with_stage(self, client, admin, monkeypatch):
        import src.etl.loader as loader_module

        def _broken(self, file_path, filename):
            raise RuntimeError("模拟解析崩溃")

        monkeypatch.setattr(loader_module.DocumentLoader, "load_document", _broken)

        response = _upload(client, admin, filename="坏文档.docx")
        assert response.status_code == 202  # 受理成功,失败信息经状态接口暴露

        documents = client.get("/documents", headers=admin).json()["documents"]
        assert len(documents) == 1
        doc = documents[0]
        assert doc["status"] == "failed"
        assert doc["failed_stage"] == "parsing"
        assert "模拟解析崩溃" in doc["error_message"]

    def test_reupload_increments_version(self, client, admin, parse_stub):
        _upload(client, admin, filename="迭代.docx")
        _upload(client, admin, filename="迭代.docx")

        documents = client.get("/documents", headers=admin).json()["documents"]
        assert len(documents) == 1
        assert documents[0]["version"] == 2
        assert documents[0]["status"] == "active"

    def test_list_source_of_truth_is_postgres_not_milvus(self, client, admin, parse_stub):
        from conftest import MILVUS_ROWS

        _upload(client, admin, filename="事实源.docx")
        MILVUS_ROWS.clear()  # 清空向量库,列表仍应完整

        documents = client.get("/documents", headers=admin).json()["documents"]
        assert len(documents) == 1
        assert documents[0]["filename"] == "事实源.docx"
        assert documents[0]["chunk_count"] == 2
