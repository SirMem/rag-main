"""RAG 深模块单测:全部经 fake ports,无 Docker/LLM 依赖。

覆盖:混合召回、Dense 降级、检索完全失败、Rerank 应用与降级、
Auto-merging、trace 各阶段字段完整性、步骤事件经 ctx 推送。
"""
import pytest

from conftest import _fake_dense_vector
from src.core.execution_context import ChatExecution
from fakes import FakeMilvusManager, FakeParentChunkStore
from src.core.rag.engine import RagEngine
from src.core.rag.expansion import QueryExpander
from src.core.rag.graph import GradeDocuments
from src.core.rag.merge import AutoMerger
from src.core.rag.retriever import HybridRetriever
from src.core.rag.trace import merge_expansion_metas
from src.infrastructure.embedding import EmbeddingService


class PassthroughReranker:
    """不启用精排:保持召回顺序,补 rrf_rank(与 HttpReranker 未配置时行为一致)。"""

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


class ReversingReranker(PassthroughReranker):
    """证明 rerank 结果被采纳:反转顺序并打标。"""

    enabled = True

    def rerank(self, query, docs, top_k):
        ranked = [{**doc, "rrf_rank": i} for i, doc in enumerate(docs, 1)]
        reranked = [dict(d, rerank_score=1.0) for d in reversed(ranked)]
        return reranked[:top_k], {
            "rerank_enabled": True,
            "rerank_applied": True,
            "rerank_model": "test-reranker",
            "rerank_endpoint": "http://rerank",
            "rerank_error": None,
            "candidate_count": len(docs),
        }


class YesGrader:
    def with_structured_output(self, schema):
        class _Invoker:
            def invoke(self, messages):
                return GradeDocuments(binary_score="yes")

        return _Invoker()


def _seed_leaves(store: FakeMilvusManager, filename="知识.docx", parent="p1", root="r1", count=4):
    rows = []
    for i in range(count):
        text = f"{filename} 三级分块内容 {i}"
        rows.append({
            "text": text,
            "filename": filename,
            "file_type": "Word",
            "page_number": 0,
            "chunk_id": f"{filename}::p0::l3::{i}",
            "parent_chunk_id": parent,
            "root_chunk_id": root,
            "chunk_level": 3,
            "chunk_idx": i,
            "dense_embedding": _fake_dense_vector(text),
            "sparse_embedding": {},
        })
    store.insert(rows)


@pytest.fixture
def embedder(tmp_path):
    return EmbeddingService(state_path=tmp_path / "bm25.json")


def _retriever(embedder, vector_store, reranker=None, parent_store=None):
    return HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        reranker=reranker or PassthroughReranker(),
        merger=AutoMerger(parent_store=parent_store or FakeParentChunkStore()),
    )


def _engine(retriever, grader=None):
    return RagEngine(
        retriever=retriever,
        expander=QueryExpander(lambda: None),
        grader_factory=lambda: grader,
        router_factory=lambda: None,
    )


class TestHybridRetriever:
    def test_hybrid_mode_and_leaf_filter(self, embedder):
        store = FakeMilvusManager()
        _seed_leaves(store)
        store.insert([{  # 非叶子块不应被召回
            "text": "父级块", "filename": "知识.docx", "chunk_level": 2,
            "chunk_id": "x", "parent_chunk_id": "", "root_chunk_id": "",
            "dense_embedding": _fake_dense_vector("父级块"), "page_number": 0, "chunk_idx": 0,
            "file_type": "Word",
        }])
        result = _retriever(embedder, store).retrieve("知识", top_k=5)
        assert result["meta"]["retrieval_mode"] == "hybrid"
        assert result["meta"]["candidate_k"] == 15
        assert all(d["chunk_level"] == 3 for d in result["docs"])

    def test_dense_fallback_when_hybrid_fails(self, embedder):
        store = FakeMilvusManager()
        _seed_leaves(store)

        def _broken_hybrid(*args, **kwargs):
            raise RuntimeError("sparse index unavailable")

        store.hybrid_retrieve = _broken_hybrid
        result = _retriever(embedder, store).retrieve("知识", top_k=3)
        assert result["meta"]["retrieval_mode"] == "dense_fallback"
        assert result["docs"]

    def test_total_failure_returns_empty_with_meta(self, embedder):
        class _DeadStore(FakeMilvusManager):
            def hybrid_retrieve(self, *a, **k):
                raise RuntimeError("down")

            def dense_retrieve(self, *a, **k):
                raise RuntimeError("down")

        result = _retriever(embedder, _DeadStore()).retrieve("知识", top_k=5)
        assert result["docs"] == []
        assert result["meta"]["retrieval_mode"] == "failed"
        assert result["meta"]["rerank_error"] == "retrieve_failed"

    def test_rerank_result_is_adopted(self, embedder):
        store = FakeMilvusManager()
        _seed_leaves(store)
        result = _retriever(embedder, store, reranker=ReversingReranker()).retrieve("知识", top_k=4)
        assert result["meta"]["rerank_applied"] is True
        assert all("rerank_score" in d for d in result["docs"])

    def test_auto_merge_to_parent(self, embedder):
        store = FakeMilvusManager()
        parent_store = FakeParentChunkStore()
        parent_store.upsert_documents([
            {"chunk_id": "p1", "text": "父级完整上下文", "filename": "知识.docx",
             "parent_chunk_id": "", "root_chunk_id": "r1", "chunk_level": 2, "page_number": 0}
        ])
        _seed_leaves(store, parent="p1", count=3)  # 3 个子块命中同一父级,超过阈值 2
        result = _retriever(embedder, store, parent_store=parent_store).retrieve("知识", top_k=5)
        assert result["meta"]["auto_merge_applied"] is True
        merged = [d for d in result["docs"] if d.get("merged_from_children")]
        assert merged and merged[0]["chunk_id"] == "p1"


INITIAL_TRACE_KEYS = {
    "tool_used", "tool_name", "query", "expanded_query", "retrieved_chunks",
    "initial_retrieved_chunks", "retrieval_stage", "rerank_enabled", "rerank_applied",
    "rerank_model", "rerank_endpoint", "rerank_error", "retrieval_mode", "candidate_k",
    "leaf_retrieve_level", "auto_merge_enabled", "auto_merge_applied", "auto_merge_threshold",
    "auto_merge_replaced_chunks", "auto_merge_steps", "grade_score", "grade_route", "rewrite_needed",
}
EXPANDED_EXTRA_KEYS = {
    "rewrite_strategy", "rewrite_query", "step_back_question", "step_back_answer",
    "hypothetical_doc", "expansion_type", "expanded_retrieved_chunks",
}


class TestRagEngineTrace:
    def test_initial_stage_trace_when_grader_passes(self, embedder):
        store = FakeMilvusManager()
        _seed_leaves(store)
        engine = _engine(_retriever(embedder, store), grader=YesGrader())
        result = engine.run("知识")

        trace = result["rag_trace"]
        assert set(trace.keys()) == INITIAL_TRACE_KEYS
        assert trace["retrieval_stage"] == "initial"
        assert trace["grade_score"] == "yes"
        assert trace["rewrite_needed"] is False
        assert result["docs"]

    def test_expanded_stage_trace_when_grader_missing(self, embedder):
        store = FakeMilvusManager()
        _seed_leaves(store)
        engine = _engine(_retriever(embedder, store), grader=None)  # 无评分模型 → 走重写路径
        result = engine.run("知识")

        trace = result["rag_trace"]
        assert set(trace.keys()) == INITIAL_TRACE_KEYS | EXPANDED_EXTRA_KEYS
        assert trace["retrieval_stage"] == "expanded"
        assert trace["grade_score"] == "unknown"
        assert trace["rewrite_strategy"] == "step_back"  # 无路由模型时的默认策略
        assert trace["expanded_query"] == "知识"  # 无扩展模型时退化为原问题
        # 扩展检索结果统一重排名次
        assert [d["rrf_rank"] for d in trace["expanded_retrieved_chunks"]] == list(
            range(1, len(trace["expanded_retrieved_chunks"]) + 1)
        )

    def test_steps_emitted_through_ctx(self, embedder):
        store = FakeMilvusManager()
        _seed_leaves(store)

        steps = []

        class _RecordingSink:
            def emit_step(self, icon, label, detail=""):
                steps.append(label)

        ctx = ChatExecution(user_id="u", session_id="s", event_sink=_RecordingSink())
        _engine(_retriever(embedder, store), grader=YesGrader()).run("知识", ctx)

        assert steps[0] == "正在检索知识库..."
        assert "三级分块检索" in steps
        assert "Auto-merging 合并" in steps
        assert "文档相关性评估通过" in steps


class TestMergeExpansionMetas:
    def test_multi_way_meta_merge(self):
        merged = merge_expansion_metas([
            ("hyde", {"rerank_enabled": True, "rerank_applied": False, "rerank_model": "m1",
                      "retrieval_mode": "hybrid", "candidate_k": 15, "leaf_retrieve_level": 3,
                      "auto_merge_enabled": True, "auto_merge_applied": True,
                      "auto_merge_threshold": 2, "auto_merge_replaced_chunks": 1,
                      "auto_merge_steps": 1, "rerank_error": "timeout"}),
            ("step_back", {"rerank_enabled": False, "rerank_applied": True, "rerank_model": None,
                           "retrieval_mode": "dense_fallback", "candidate_k": 15,
                           "leaf_retrieve_level": 3, "auto_merge_enabled": True,
                           "auto_merge_applied": False, "auto_merge_threshold": 2,
                           "auto_merge_replaced_chunks": 2, "auto_merge_steps": 1,
                           "rerank_error": None}),
        ])
        assert merged["rerank_enabled"] is True
        assert merged["rerank_applied"] is True
        assert merged["rerank_model"] == "m1"
        assert merged["retrieval_mode"] == "hybrid"  # 首个非空
        assert merged["rerank_error"] == "hyde:timeout"
        assert merged["auto_merge_replaced_chunks"] == 3
        assert merged["auto_merge_steps"] == 2
