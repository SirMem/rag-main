"""统一类型化配置:所有环境变量在此收口。

模块不再各自 os.getenv;需要配置时调用 get_settings()(进程内缓存)。
字段名与既有环境变量一一对应,默认值与旧实现保持一致。
"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    # 服务
    host: str = "0.0.0.0"
    port: int = 8000
    # 部署 worker 数声明(WEB_CONCURRENCY);自建 BM25 策略要求单 worker
    web_concurrency: int = 1

    # PostgreSQL
    database_url: str = "postgresql+psycopg2://postgres:postgres@localhost:5432/langchain_app"

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    redis_key_prefix: str = "supermew"
    redis_cache_ttl_seconds: int = 300

    # Milvus
    milvus_host: str = "localhost"
    milvus_port: str = "19530"
    milvus_collection: str = "embeddings_collection"
    dense_embedding_dim: int = 1024

    # Embedding / BM25
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"
    bm25_state_path: str = ""  # 空值时使用 data/bm25_state.json
    sparse_strategy: str = "self_built_bm25"  # 稀疏检索策略(可切换)

    # LLM
    ark_api_key: str = ""
    model: str = ""
    base_url: str = ""
    grade_model: str = "gpt-4.1"

    # Rerank
    rerank_model: str = ""
    rerank_binding_host: str = ""
    rerank_api_key: str = ""

    # 检索
    auto_merge_enabled: bool = True
    auto_merge_threshold: int = 2
    leaf_retrieve_level: int = 3

    # 认证
    jwt_secret_key: str = "change-this-secret"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 1440
    admin_invite_code: str = ""
    password_pbkdf2_rounds: int = 310000

    # 天气工具
    amap_weather_api: str = ""
    amap_api_key: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
