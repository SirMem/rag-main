"""Composition root:应用启动时统一装配所有 adapter、服务与重资源。

build_container 的 overrides 参数允许测试按 port 注入 fake 实现。
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.core.chat import ChatService
from src.core.config import Settings, get_settings
from src.core.identity import IdentityService
from src.core.knowledge_base import KnowledgeBaseService
from src.core.rag.engine import RagEngine
from src.core.rag.expansion import QueryExpander
from src.core.rag.merge import AutoMerger
from src.core.rag.retriever import HybridRetriever
from src.core.rag.sparse import EmbedderBackedSparseStrategy
from src.etl.loader import DocumentLoader
from src.etl.pipeline import IngestionPipeline
from src.infrastructure.conversation_store import ConversationStore
from src.infrastructure.database import SessionLocal
from src.infrastructure.document_registry import DocumentRegistry
from src.infrastructure.embedding import EmbeddingService
from src.infrastructure.llm import (
    build_chat_model,
    build_expansion_model,
    build_grader_model,
    build_router_model,
)
from src.infrastructure.milvus import MilvusManager
from src.infrastructure.parent_chunk_store import ParentChunkStore
from src.infrastructure.redis_cache import RedisCache
from src.infrastructure.rerank import HttpReranker
from src.infrastructure.user_repository import UserRepository

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_UPLOAD_DIR = REPO_ROOT / "data" / "documents"


SPARSE_STRATEGIES = {
    "self_built_bm25": EmbedderBackedSparseStrategy,
}


def enforce_runtime_constraints(settings: Settings, sparse_strategy) -> None:
    """自建 BM25 依赖进程内共享统计文件:多 worker 部署会静默错乱,启动即失败。"""
    if getattr(sparse_strategy, "requires_single_process", False) and settings.web_concurrency > 1:
        raise RuntimeError(
            f"稀疏检索策略 {sparse_strategy.name} 使用进程内 BM25 统计文件,"
            f"仅支持单 worker 部署;当前 WEB_CONCURRENCY={settings.web_concurrency}。"
            "请改为单 worker,或切换 SPARSE_STRATEGY 到引擎原生实现。"
        )


@dataclass
class Container:
    settings: Settings
    session_factory: Any
    cache: Any
    embedding_service: Any
    milvus_manager: Any
    ingestion_pipeline: Any
    parent_chunk_store: Any
    reranker: Any
    sparse_strategy: Any
    loader: Any
    chat_model: Any
    rag_engine: Any
    document_registry: Any
    identity_service: Any
    conversation_store: Any
    chat_service: Any
    knowledge_service: Any


def build_container(settings: Settings | None = None, overrides: dict | None = None) -> Container:
    settings = settings or get_settings()
    o = overrides or {}

    cache = o.get("cache") or RedisCache(settings)
    embedding_service = o.get("embedding_service") or EmbeddingService(
        state_path=settings.bm25_state_path or None, settings=settings
    )
    milvus_manager = o.get("milvus_manager") or MilvusManager(settings)
    parent_chunk_store = o.get("parent_chunk_store") or ParentChunkStore(cache=cache)
    reranker = o.get("reranker") or HttpReranker(settings)

    sparse_strategy = o.get("sparse_strategy")
    if sparse_strategy is None:
        strategy_cls = SPARSE_STRATEGIES.get(settings.sparse_strategy)
        if strategy_cls is None:
            raise RuntimeError(
                f"未知的稀疏检索策略: {settings.sparse_strategy}(可选: {sorted(SPARSE_STRATEGIES)})"
            )
        sparse_strategy = strategy_cls(embedding_service)
    enforce_runtime_constraints(settings, sparse_strategy)

    loader = o.get("loader") or DocumentLoader()
    ingestion_pipeline = o.get("ingestion_pipeline") or IngestionPipeline(
        loader=loader,
        embedder=embedding_service,
        vector_store=milvus_manager,
        parent_store=parent_chunk_store,
        sparse_strategy=sparse_strategy,
    )
    chat_model = o.get("chat_model") or build_chat_model(settings)

    document_registry = o.get("document_registry") or DocumentRegistry(
        session_factory=o.get("session_factory") or SessionLocal
    )

    rag_engine = o.get("rag_engine") or RagEngine(
        retriever=HybridRetriever(
            embedder=embedding_service,
            vector_store=milvus_manager,
            reranker=reranker,
            merger=AutoMerger(parent_store=parent_chunk_store),
            active_versions_provider=document_registry.active_version_map,
            sparse_strategy=sparse_strategy,
        ),
        expander=QueryExpander(lambda: build_expansion_model(settings)),
        grader_factory=lambda: build_grader_model(settings),
        router_factory=lambda: build_router_model(settings),
    )

    identity_service = o.get("identity_service") or IdentityService(UserRepository())
    conversation_store = o.get("conversation_store") or ConversationStore(cache=cache)
    chat_service = o.get("chat_service") or ChatService(
        chat_model=chat_model, rag_engine=rag_engine, conversations=conversation_store
    )
    knowledge_service = o.get("knowledge_service") or KnowledgeBaseService(
        vector_store=milvus_manager,
        parent_store=parent_chunk_store,
        embedder=embedding_service,
        pipeline=ingestion_pipeline,
        registry=document_registry,
        upload_dir=DEFAULT_UPLOAD_DIR,
        sparse_strategy=sparse_strategy,
    )

    return Container(
        settings=settings,
        session_factory=o.get("session_factory") or SessionLocal,
        cache=cache,
        embedding_service=embedding_service,
        milvus_manager=milvus_manager,
        ingestion_pipeline=ingestion_pipeline,
        parent_chunk_store=parent_chunk_store,
        reranker=reranker,
        sparse_strategy=sparse_strategy,
        loader=loader,
        chat_model=chat_model,
        rag_engine=rag_engine,
        document_registry=document_registry,
        identity_service=identity_service,
        conversation_store=conversation_store,
        chat_service=chat_service,
        knowledge_service=knowledge_service,
    )
