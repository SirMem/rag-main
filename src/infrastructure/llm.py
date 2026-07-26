"""LLM provider adapter:统一从配置构建聊天模型客户端。"""
from langchain.chat_models import init_chat_model

from src.core.config import Settings, get_settings


def build_chat_model(settings: Settings | None = None, temperature: float = 0.3):
    settings = settings or get_settings()
    return init_chat_model(
        model=settings.model,
        model_provider="openai",
        api_key=settings.ark_api_key,
        base_url=settings.base_url,
        temperature=temperature,
        stream_usage=True,
    )


def build_router_model(settings: Settings | None = None):
    """查询扩展策略路由模型;未配置时返回 None(降级为 step_back)。"""
    settings = settings or get_settings()
    if not settings.ark_api_key or not settings.model:
        return None
    return init_chat_model(
        model=settings.model,
        model_provider="openai",
        api_key=settings.ark_api_key,
        base_url=settings.base_url,
        temperature=0,
        stream_usage=True,
    )


def build_expansion_model(settings: Settings | None = None):
    """Step-back/HyDE 扩展模型;未配置时返回 None(扩展返回空串)。"""
    settings = settings or get_settings()
    if not settings.ark_api_key or not settings.model:
        return None
    return init_chat_model(
        model=settings.model,
        model_provider="openai",
        api_key=settings.ark_api_key,
        base_url=settings.base_url,
        temperature=0.2,
    )


def build_grader_model(settings: Settings | None = None):
    settings = settings or get_settings()
    if not settings.ark_api_key or not settings.grade_model:
        return None
    return init_chat_model(
        model=settings.grade_model,
        model_provider="openai",
        api_key=settings.ark_api_key,
        base_url=settings.base_url,
        temperature=0,
        stream_usage=True,
    )
