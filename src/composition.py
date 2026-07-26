"""Composition root:应用启动时统一装配所有 adapter 与重资源。

业务模块不在 import 时创建全局 adapter;lifespan 调用 build_container
完成装配,并经 wire_legacy_modules 注入到迁移期的旧模块(兼容 facade 阶段,
随 04-07 号 ticket 逐批消失)。

build_container 的 overrides 参数允许测试按 port 注入 fake 实现。
"""
from dataclasses import dataclass
from typing import Any

from src.core.config import Settings, get_settings
from src.core.rag.engine import RagEngine
from src.core.rag.expansion import QueryExpander
from src.core.rag.merge import AutoMerger
from src.core.rag.retriever import HybridRetriever
from src.infrastructure.embedding import EmbeddingService
from src.infrastructure.llm import (
    build_chat_model,
    build_expansion_model,
    build_grader_model,
    build_router_model,
)
from src.infrastructure.milvus import MilvusManager
from src.infrastructure.redis_cache import RedisCache
from src.infrastructure.rerank import HttpReranker


@dataclass
class Container:
    settings: Settings
    cache: Any
    embedding_service: Any
    milvus_manager: Any
    ingestion_pipeline: Any
    parent_chunk_store: Any
    reranker: Any
    loader: Any
    chat_model: Any
    rag_engine: Any


def build_container(settings: Settings | None = None, overrides: dict | None = None) -> Container:
    settings = settings or get_settings()
    o = overrides or {}

    from parent_chunk_store import ParentChunkStore

    from src.etl.loader import DocumentLoader
    from src.etl.pipeline import IngestionPipeline

    cache = o.get("cache") or RedisCache(settings)
    embedding_service = o.get("embedding_service") or EmbeddingService(
        state_path=settings.bm25_state_path or None, settings=settings
    )
    milvus_manager = o.get("milvus_manager") or MilvusManager(settings)
    parent_chunk_store = o.get("parent_chunk_store") or ParentChunkStore(cache=cache)
    reranker = o.get("reranker") or HttpReranker(settings)
    loader = o.get("loader") or DocumentLoader()
    ingestion_pipeline = o.get("ingestion_pipeline") or IngestionPipeline(
        loader=loader,
        embedder=embedding_service,
        vector_store=milvus_manager,
        parent_store=parent_chunk_store,
    )
    chat_model = o.get("chat_model") or build_chat_model(settings)

    rag_engine = o.get("rag_engine") or RagEngine(
        retriever=HybridRetriever(
            embedder=embedding_service,
            vector_store=milvus_manager,
            reranker=reranker,
            merger=AutoMerger(parent_store=parent_chunk_store),
        ),
        expander=QueryExpander(lambda: build_expansion_model(settings)),
        grader_factory=lambda: build_grader_model(settings),
        router_factory=lambda: build_router_model(settings),
    )

    return Container(
        settings=settings,
        cache=cache,
        embedding_service=embedding_service,
        milvus_manager=milvus_manager,
        ingestion_pipeline=ingestion_pipeline,
        parent_chunk_store=parent_chunk_store,
        reranker=reranker,
        loader=loader,
        chat_model=chat_model,
        rag_engine=rag_engine,
    )


def wire_legacy_modules(container: Container) -> None:
    """迁移期:把装配好的实例注入旧模块的模块级引用。"""
    import agent
    import api
    import cache as cache_module

    api.parent_chunk_store = container.parent_chunk_store
    api.milvus_manager = container.milvus_manager
    api.embedding_service = container.embedding_service
    api.ingestion_pipeline = container.ingestion_pipeline

    agent.model = container.chat_model
    agent.cache = container.cache
    agent.rag_engine = container.rag_engine

    cache_module.cache = container.cache
