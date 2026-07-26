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
