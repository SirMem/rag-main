"""稀疏检索策略接口与 BM25 单进程守卫。"""
import pytest

from conftest import make_fake_chunks
from fakes import FakeDocumentRegistry, FakeMilvusManager, FakeParentChunkStore
from src.composition import SPARSE_STRATEGIES, enforce_runtime_constraints
from src.core.config import Settings
from src.core.knowledge_base import KnowledgeBaseService
from src.core.ports import SparseVectorStrategyPort
from src.core.rag.sparse import EmbedderBackedSparseStrategy
from src.etl.pipeline import IngestionPipeline
from src.infrastructure.embedding import EmbeddingService


class RecordingSparseStrategy:
    """替代策略:证明调用方无需改动即可切换实现。"""

    name = "recording"
    requires_single_process = False

    def __init__(self):
        self.calls = []

    def sparse_for_query(self, text):
        self.calls.append(("query", text))
        return {0: 1.0}

    def sparse_for_documents(self, texts):
        self.calls.append(("docs", tuple(texts)))
        return [{0: 1.0} for _ in texts]

    def on_documents_added(self, texts):
        self.calls.append(("added", tuple(texts)))

    def on_documents_removed(self, texts):
        self.calls.append(("removed", tuple(texts)))


class TestSingleProcessGuard:
    def test_multi_worker_with_self_built_bm25_fails_fast(self, tmp_path):
        strategy = EmbedderBackedSparseStrategy(EmbeddingService(state_path=tmp_path / "b.json"))
        with pytest.raises(RuntimeError) as excinfo:
            enforce_runtime_constraints(Settings(web_concurrency=4), strategy)
        message = str(excinfo.value)
        assert "单 worker" in message  # 说明约束
        assert "WEB_CONCURRENCY=4" in message  # 说明原因

    def test_single_worker_passes(self, tmp_path):
        strategy = EmbedderBackedSparseStrategy(EmbeddingService(state_path=tmp_path / "b.json"))
        enforce_runtime_constraints(Settings(web_concurrency=1), strategy)

    def test_engine_native_strategy_not_constrained(self):
        enforce_runtime_constraints(Settings(web_concurrency=8), RecordingSparseStrategy())

    def test_registry_contains_default(self):
        assert "self_built_bm25" in SPARSE_STRATEGIES


class TestStrategyInterface:
    def test_implementations_satisfy_port(self, tmp_path):
        embedder = EmbeddingService(state_path=tmp_path / "b.json")
        assert isinstance(EmbedderBackedSparseStrategy(embedder), SparseVectorStrategyPort)
        assert isinstance(RecordingSparseStrategy(), SparseVectorStrategyPort)

    def test_pipeline_uses_swapped_strategy_without_caller_changes(self, tmp_path):
        strategy = RecordingSparseStrategy()
        vector_store = FakeMilvusManager()

        class _Loader:
            def load_document(self, file_path, filename):
                return make_fake_chunks(filename)

        pipeline = IngestionPipeline(
            loader=_Loader(),
            embedder=EmbeddingService(state_path=tmp_path / "b.json"),
            vector_store=vector_store,
            parent_store=FakeParentChunkStore(),
            sparse_strategy=strategy,
        )
        pipeline.ingest_file("/tmp/x.docx", "x.docx")

        assert any(call[0] == "added" for call in strategy.calls)
        assert any(call[0] == "docs" for call in strategy.calls)
        assert all(row["sparse_embedding"] == {0: 1.0} for row in vector_store.rows)

    def test_cleanup_uses_swapped_strategy(self, tmp_path):
        strategy = RecordingSparseStrategy()
        vector_store = FakeMilvusManager()
        vector_store.insert([
            {"filename": "y.docx", "file_type": "Word", "chunk_level": 3,
             "text": "内容", "chunk_id": "c1", "doc_version": 1}
        ])
        service = KnowledgeBaseService(
            vector_store=vector_store,
            parent_store=FakeParentChunkStore(),
            embedder=EmbeddingService(state_path=tmp_path / "b.json"),
            pipeline=None,
            registry=FakeDocumentRegistry(),
            upload_dir=tmp_path / "docs",
            sparse_strategy=strategy,
        )
        service.delete("y.docx")
        assert ("removed", ("内容",)) in strategy.calls


class TestBm25StatsAsStage:
    def test_stats_failure_recorded_then_retry_converges(self, tmp_path):
        embedder = EmbeddingService(state_path=tmp_path / "b.json")
        strategy = EmbedderBackedSparseStrategy(embedder)
        vector_store = FakeMilvusManager()
        parent_store = FakeParentChunkStore()
        registry = FakeDocumentRegistry()

        class _Loader:
            def load_document(self, file_path, filename):
                return make_fake_chunks(filename)

        pipeline = IngestionPipeline(
            loader=_Loader(),
            embedder=embedder,
            vector_store=vector_store,
            parent_store=parent_store,
            sparse_strategy=strategy,
        )
        service = KnowledgeBaseService(
            vector_store=vector_store,
            parent_store=parent_store,
            embedder=embedder,
            pipeline=pipeline,
            registry=registry,
            upload_dir=tmp_path / "docs",
            sparse_strategy=strategy,
        )

        # 注入 BM25 统计故障(一次性)
        real_add = strategy.on_documents_added
        state = {"broken": True}

        def _flaky_add(texts):
            if state["broken"]:
                raise RuntimeError("BM25 状态文件写入失败")
            real_add(texts)

        strategy.on_documents_added = _flaky_add

        record = service.begin_upload("统计.docx", b"x")
        service.process_document(record["id"], "统计.docx")

        failed = registry.get_by_filename("统计.docx")
        assert failed["status"] == "failed"
        assert failed["failed_stage"] == "indexing"  # 统计增减归属入库阶段
        assert "BM25 状态文件写入失败" in failed["error_message"]
        assert embedder._total_docs == 0  # 失败未污染统计

        # 修复后重试:收敛且统计与语料对称
        state["broken"] = False
        retried = service.retry("统计.docx")
        service.process_document(retried["id"], "统计.docx")

        final = registry.get_by_filename("统计.docx")
        assert final["status"] == "active"
        assert embedder._total_docs == 2  # 与向量库中的叶子块一致
        assert len(vector_store.rows) == 2
