"""infrastructure 适配层契约测试。

- fake 实现必须满足 ports 协议(与真实 adapter 可互换);
- BM25/分词是纯逻辑,直接测真实实现;
- HttpReranker 的失败降级不依赖真实服务即可验证。
"""
import pytest

from fakes import FakeCache, FakeMilvusManager
from src.core.config import Settings
from src.core.ports import CachePort, ParentChunkStorePort, RerankerPort, VectorStorePort
from src.infrastructure.embedding import EmbeddingService
from src.infrastructure.rerank import HttpReranker


def test_fakes_satisfy_ports():
    assert isinstance(FakeMilvusManager(), VectorStorePort)
    assert isinstance(FakeCache(), CachePort)
    assert isinstance(HttpReranker(Settings()), RerankerPort)

    from src.infrastructure.parent_chunk_store import ParentChunkStore

    assert isinstance(ParentChunkStore(cache=FakeCache()), ParentChunkStorePort)


class TestFakeMilvusContract:
    def test_insert_query_filter_delete_roundtrip(self):
        store = FakeMilvusManager()
        store.insert([
            {"filename": "a.docx", "file_type": "Word", "chunk_level": 3, "text": "甲", "chunk_id": "a::1"},
            {"filename": "b.docx", "file_type": "Word", "chunk_level": 2, "text": "乙", "chunk_id": "b::1"},
        ])
        assert len(store.query()) == 2
        assert [r["text"] for r in store.query('filename == "a.docx"', ["text"])] == ["甲"]
        assert [r["chunk_id"] for r in store.query("chunk_level == 3", ["chunk_id"])] == ["a::1"]
        assert store.delete('filename == "a.docx"') == {"delete_count": 1}
        assert len(store.query()) == 1


class TestEmbeddingServiceBM25:
    @pytest.fixture
    def service(self, tmp_path):
        return EmbeddingService(state_path=tmp_path / "bm25.json")

    def test_tokenize_mixed_chinese_english(self, service):
        assert service.tokenize("检索RAG系统 test") == ["检", "索", "rag", "系", "统", "test"]

    def test_sparse_vector_deterministic(self, service):
        service.increment_add_documents(["混合检索系统", "关键词检索"])
        first = service.get_sparse_embedding("检索系统")
        second = service.get_sparse_embedding("检索系统")
        assert first == second
        assert first  # 命中语料词汇,得分非空

    def test_add_remove_symmetry(self, service):
        texts = ["三级分块策略", "父级上下文合并"]
        service.increment_add_documents(texts)
        assert service._total_docs == 2
        service.increment_remove_documents(texts)
        assert service._total_docs == 0
        assert service._sum_token_len == 0
        assert not service._doc_freq

    def test_state_persists_across_instances(self, service, tmp_path):
        service.increment_add_documents(["持久化状态验证"])
        reloaded = EmbeddingService(state_path=tmp_path / "bm25.json")
        assert reloaded._total_docs == 1
        assert reloaded._vocab == service._vocab


class TestHttpRerankerDegradation:
    def test_disabled_without_config_returns_original_order(self):
        reranker = HttpReranker(Settings(rerank_model="", rerank_api_key="", rerank_binding_host=""))
        docs = [{"text": "一"}, {"text": "二"}, {"text": "三"}]
        result, meta = reranker.rerank("q", docs, top_k=2)
        assert [d["text"] for d in result] == ["一", "二"]
        assert [d["rrf_rank"] for d in result] == [1, 2]
        assert meta["rerank_enabled"] is False
        assert meta["rerank_applied"] is False

    def test_unreachable_endpoint_degrades_with_error(self):
        reranker = HttpReranker(
            Settings(
                rerank_model="m", rerank_api_key="k", rerank_binding_host="http://127.0.0.1:9"
            )
        )
        docs = [{"text": "一"}, {"text": "二"}]
        result, meta = reranker.rerank("q", docs, top_k=2)
        assert [d["text"] for d in result] == ["一", "二"]  # 降级返回原始召回
        assert meta["rerank_enabled"] is True
        assert meta["rerank_error"]
        assert meta["rerank_endpoint"] == "http://127.0.0.1:9/v1/rerank"
