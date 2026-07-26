"""兼容 facade:实现已迁至 src/infrastructure/redis_cache.py。"""
from src.infrastructure.redis_cache import RedisCache  # noqa: F401

# 迁移期:由 composition root 在启动时注入实例(不在 import 时创建)
cache: RedisCache | None = None
