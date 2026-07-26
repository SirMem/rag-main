"""版本化写入与原子切换:零空窗更新、active 过滤、失败不影响旧版本。"""
import pytest

from conftest import _fake_dense_vector, make_fake_chunks
from fakes import FakeDocumentRegistry, FakeMilvusManager, FakeParentChunkStore
from src.core.knowledge_base import KnowledgeBaseService
from src.core.rag.merge import AutoMerger
from src.core.rag.retriever import HybridRetriever
from src.infrastructure.embedding import EmbeddingService
from src.models.document_status import DocumentStatus


class _ChunkPipeline:
    """真实阶段语义的管线替身:parse 可注入故障。"""

    def __init__(self):
        self.broken = False

    def parse_chunks(self, file_path, filename):
        if self.broken:
            raise RuntimeError("解析失败")
        chunks = [dict(c) for c in make_fake_chunks(filename)]
        return chunks

    def partition(self, chunks):
        parents = [c for c in chunks if c["chunk_level"] in (1, 2)]
        leaves = [c for c in chunks if c["chunk_level"] == 3]
        return parents, leaves

    def index(self, parents, leaves):
        self.vector_store.insert([
            {**leaf, "dense_embedding": _fake_dense_vector(leaf["text"]), "sparse_embedding": {}}
            for leaf in leaves
        ])
        self.parent_store.upsert_documents(parents)


@pytest.fixture
def env(tmp_path):
    vector_store = FakeMilvusManager()
    parent_store = FakeParentChunkStore()
    registry = FakeDocumentRegistry()
    pipeline = _ChunkPipeline()
    pipeline.vector_store = vector_store
    pipeline.parent_store = parent_store
    service = KnowledgeBaseService(
        vector_store=vector_store,
        parent_store=parent_store,
        embedder=EmbeddingService(state_path=tmp_path / "bm25.json"),
        pipeline=pipeline,
        registry=registry,
        upload_dir=tmp_path / "docs",
    )
    return service, vector_store, parent_store, registry, pipeline


class TestAtomicSwitch:
    def test_at_most_one_active_version(self, env):
        service, _, _, registry, _ = env
        service.upload("文档.docx", b"v1")
        assert registry.get_active_record("文档.docx")["version"] == 1

        # v2 走到 indexing 后 activate:v1 同事务被置 superseded
        record_v2 = registry.create_version("文档.docx", "Word")
        for status in (DocumentStatus.PARSING, DocumentStatus.CHUNKING, DocumentStatus.INDEXING):
            registry.transition(record_v2["id"], status)
        registry.activate(record_v2["id"])

        actives = [
            r for r in registry.list_by_filename("文档.docx") if r["status"] == "active"
        ]
        assert len(actives) == 1 and actives[0]["version"] == 2
        superseded = [
            r for r in registry.list_by_filename("文档.docx") if r["status"] == "superseded"
        ]
        assert len(superseded) == 1 and superseded[0]["version"] == 1


class TestZeroDowntimeReupload:
    def test_old_version_serves_during_processing_window(self, env):
        service, vector_store, _, registry, _ = env
        service.upload("窗口.docx", b"v1")

        # 开始 v2:旧版本记录保持 active,数据仍在
        record_v2 = service.begin_upload("窗口.docx", b"v2")
        assert record_v2["version"] == 2
        assert registry.get_active_record("窗口.docx")["version"] == 1
        v1_rows = [r for r in vector_store.rows if r.get("doc_version") == 1]
        assert len(v1_rows) == 2

        # 完成 v2:切换 + 清理
        service.process_document(record_v2["id"], "窗口.docx", raise_errors=True)
        assert registry.get_active_record("窗口.docx")["version"] == 2
        assert all(r.get("doc_version") == 2 for r in vector_store.rows)
        assert len(registry.list_by_filename("窗口.docx")) == 1  # superseded 记录已清理

    def test_failed_new_version_leaves_old_active_untouched(self, env):
        service, vector_store, _, registry, pipeline = env
        service.upload("稳定.docx", b"v1")

        pipeline.broken = True
        record_v2 = service.begin_upload("稳定.docx", b"v2")
        service.process_document(record_v2["id"], "稳定.docx")  # 后台模式,不抛

        # 旧版本不受影响
        assert registry.get_active_record("稳定.docx")["version"] == 1
        v1_rows = [r for r in vector_store.rows if r.get("doc_version") == 1]
        assert len(v1_rows) == 2
        # 新版本记录 failed
        latest = registry.get_by_filename("稳定.docx")
        assert latest["version"] == 2 and latest["status"] == "failed"


class TestActiveVersionGate:
    def _retriever(self, tmp_path, vector_store, registry):
        return HybridRetriever(
            embedder=EmbeddingService(state_path=tmp_path / "bm25-r.json"),
            vector_store=vector_store,
            reranker=_PassthroughReranker(),
            merger=AutoMerger(parent_store=FakeParentChunkStore()),
            active_versions_provider=registry.active_version_map,
        )

    def _seed(self, vector_store, filename, version, count=2):
        vector_store.insert([
            {
                "text": f"{filename} v{version} 片段 {i}",
                "filename": filename,
                "file_type": "Word",
                "page_number": 0,
                "chunk_id": f"{filename}::p0::l3::{i}",
                "parent_chunk_id": "",
                "root_chunk_id": "",
                "chunk_level": 3,
                "chunk_idx": i,
                "doc_version": version,
                "dense_embedding": _fake_dense_vector(f"{filename} v{version} 片段 {i}"),
                "sparse_embedding": {},
            }
            for i in range(count)
        ])

    def test_search_never_mixes_versions(self, tmp_path):
        vector_store = FakeMilvusManager()
        registry = FakeDocumentRegistry()
        # 新旧两版数据共存(切换窗口)
        self._seed(vector_store, "混合.docx", 1)
        self._seed(vector_store, "混合.docx", 2)
        record = registry.create_version("混合.docx", "Word")  # v1
        for status in (DocumentStatus.PARSING, DocumentStatus.CHUNKING, DocumentStatus.INDEXING):
            registry.transition(record["id"], status)
        registry.activate(record["id"])  # active = v1

        result = self._retriever(tmp_path, vector_store, registry).retrieve("片段", top_k=10)
        versions = {d["doc_version"] for d in result["docs"]}
        assert versions == {1}

    def test_rows_without_active_record_are_filtered(self, tmp_path):
        vector_store = FakeMilvusManager()
        registry = FakeDocumentRegistry()
        self._seed(vector_store, "无主.docx", 3)  # 有版本号但无 active 记录(已删除/被取代)

        result = self._retriever(tmp_path, vector_store, registry).retrieve("片段", top_k=10)
        assert result["docs"] == []

    def test_legacy_rows_without_version_pass_through(self, tmp_path):
        vector_store = FakeMilvusManager()
        registry = FakeDocumentRegistry()
        vector_store.insert([{
            "text": "旧数据片段",
            "filename": "遗留.docx",
            "file_type": "Word",
            "page_number": 0,
            "chunk_id": "遗留.docx::p0::l3::0",
            "parent_chunk_id": "",
            "root_chunk_id": "",
            "chunk_level": 3,
            "chunk_idx": 0,
            "dense_embedding": _fake_dense_vector("旧数据片段"),
            "sparse_embedding": {},
        }])

        result = self._retriever(tmp_path, vector_store, registry).retrieve("片段", top_k=10)
        assert len(result["docs"]) == 1


class _PassthroughReranker:
    enabled = False
    endpoint = ""

    def rerank(self, query, docs, top_k):
        ranked = [{**doc, "rrf_rank": i} for i, doc in enumerate(docs, 1)]
        return ranked[:top_k], {
            "rerank_enabled": False,
            "rerank_applied": False,
            "rerank_model": None,
            "rerank_endpoint": "",
            "rerank_error": None,
            "candidate_count": len(docs),
        }
