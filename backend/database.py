"""兼容 facade:实现已迁至 src/infrastructure/database.py。"""
from src.infrastructure.database import Base, SessionLocal, get_engine, init_db  # noqa: F401
