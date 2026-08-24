import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

# 兼容入口:保证以 python backend/app.py 启动时可解析 src 包
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from src import composition  # noqa: E402
from src.api.errors import register_exception_handlers  # noqa: E402
from src.api.router import router  # noqa: E402
from src.core.config import get_settings  # noqa: E402
from src.infrastructure.database import init_db  # noqa: E402

"""后端的生命周期?
@asynccontextmanager是干什么的，相当于启动进行吗

"""

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Composition root:启动时统一装配配置、数据库与所有 adapter/服务。"""
    settings = get_settings()
    container = composition.build_container(settings)
    app.state.container = container
    init_db()
    # 启动自愈:进程中断时停留在中间状态的文档标记为 failed 供重试
    container.knowledge_service.recover_stale_documents()
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="Cute Cat Bot API", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # No-cache middleware for development
    """这是干什么的"""
    @app.middleware("http")
    async def _no_cache(request, call_next):
        response = await call_next(request)
        path = request.url.path or ""
        if path == "/" or path.endswith((".html", ".js", ".css")):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

    register_exception_handlers(app)
    app.include_router(router)

    # serve frontend static files at root
    if FRONTEND_DIR.exists():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")

    return app


app = create_app()

"""uvicorn.run是干什么的"""
if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(app, host=settings.host, port=settings.port)
