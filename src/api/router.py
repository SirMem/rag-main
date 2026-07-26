"""聚合各域路由(HTTP 路径与既有契约完全一致,均挂根路径)。"""
from fastapi import APIRouter

from src.api.routes_auth import router as auth_router
from src.api.routes_chat import router as chat_router
from src.api.routes_documents import router as documents_router
from src.api.routes_sessions import router as sessions_router

router = APIRouter()
router.include_router(auth_router)
router.include_router(sessions_router)
router.include_router(chat_router)
router.include_router(documents_router)
