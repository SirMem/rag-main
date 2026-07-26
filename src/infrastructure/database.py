"""PostgreSQL/SQLAlchemy adapter:引擎、会话工厂与建表。"""
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

_engine = None

# 未绑定的 sessionmaker;init_db 时经 configure 绑定引擎
SessionLocal = sessionmaker(autoflush=False, autocommit=False, expire_on_commit=False)
Base = declarative_base()


def get_engine():
    """惰性创建引擎(composition root 初始化时触发,不在 import 时连接)。"""
    global _engine
    if _engine is None:
        from src.core.config import get_settings

        database_url = get_settings().database_url
        # SQLite is used by the test harness; it needs cross-thread connections.
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        _engine = create_engine(database_url, pool_pre_ping=True, connect_args=connect_args)
    return _engine


def init_db() -> None:
    # 延迟导入,确保 ORM 模型注册到 Base.metadata
    from src.infrastructure import orm  # noqa: F401

    engine = get_engine()
    SessionLocal.configure(bind=engine)
    Base.metadata.create_all(bind=engine)
