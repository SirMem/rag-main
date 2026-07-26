"""Composition root:应用启动时统一装配所有 adapter 与重资源。

业务模块不在 import 时创建全局 adapter;lifespan 调用 build_container
完成装配,并经 wire_legacy_modules 注入到迁移期的旧模块(兼容 facade 阶段,
随 04-07 号 ticket 逐批消失)。
"""
from dataclasses import dataclass
from typing import Any

from langchain.chat_models import init_chat_model

from src.core.config import Settings, get_settings


@dataclass
class Container:
    settings: Settings
    cache: Any
    embedding_service: Any
    milvus_manager: Any
    milvus_writer: Any
    parent_chunk_store: Any
    loader: Any
    chat_model: Any


def build_container(settings: Settings | None = None) -> Container:
    settings = settings or get_settings()

    from cache import RedisCache
    from document_loader import DocumentLoader
    from embedding import EmbeddingService
    from milvus_client import MilvusManager
    from milvus_writer import MilvusWriter
    from parent_chunk_store import ParentChunkStore

    cache = RedisCache(settings)
    embedding_service = EmbeddingService(
        state_path=settings.bm25_state_path or None, settings=settings
    )
    milvus_manager = MilvusManager(settings)
    parent_chunk_store = ParentChunkStore(cache=cache)
    milvus_writer = MilvusWriter(
        embedding_service=embedding_service, milvus_manager=milvus_manager
    )
    loader = DocumentLoader()

    chat_model = init_chat_model(
        model=settings.model,
        model_provider="openai",
        api_key=settings.ark_api_key,
        base_url=settings.base_url,
        temperature=0.3,
        stream_usage=True,
    )

    return Container(
        settings=settings,
        cache=cache,
        embedding_service=embedding_service,
        milvus_manager=milvus_manager,
        milvus_writer=milvus_writer,
        parent_chunk_store=parent_chunk_store,
        loader=loader,
        chat_model=chat_model,
    )


def wire_legacy_modules(container: Container) -> None:
    """迁移期:把装配好的实例注入旧模块的模块级引用。"""
    import agent
    import api
    import cache as cache_module
    import parent_chunk_store as parent_chunk_store_module
    import rag_utils

    api.loader = container.loader
    api.parent_chunk_store = container.parent_chunk_store
    api.milvus_manager = container.milvus_manager
    api.milvus_writer = container.milvus_writer
    api.embedding_service = container.embedding_service

    agent.model = container.chat_model
    agent.cache = container.cache

    cache_module.cache = container.cache
    parent_chunk_store_module.cache = container.cache

    rag_utils._milvus_manager = container.milvus_manager
    rag_utils._parent_chunk_store = container.parent_chunk_store
    rag_utils._embedding_service = container.embedding_service
