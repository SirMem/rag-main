"""认证路由:请求校验 → 调 identity 服务 → 响应转换。"""
import anyio.to_thread
from fastapi import APIRouter, Depends

from src.api.deps import get_container, get_current_user, get_db
from src.api.schemas import AuthResponse, CurrentUserResponse, LoginRequest, RegisterRequest
from src.models.domain import UserRecord

router = APIRouter()


@router.post("/auth/register", response_model=AuthResponse)
async def register(request: RegisterRequest, db=Depends(get_db), container=Depends(get_container)):
    # 密码哈希与数据库操作均为阻塞调用,移入线程池
    result = await anyio.to_thread.run_sync(
        lambda: container.identity_service.register(
            db, request.username, request.password, request.role, request.admin_code
        )
    )
    return AuthResponse(access_token=result.access_token, username=result.username, role=result.role)


@router.post("/auth/login", response_model=AuthResponse)
async def login(request: LoginRequest, db=Depends(get_db), container=Depends(get_container)):
    result = await anyio.to_thread.run_sync(
        lambda: container.identity_service.login(db, request.username, request.password)
    )
    return AuthResponse(access_token=result.access_token, username=result.username, role=result.role)


@router.get("/auth/me", response_model=CurrentUserResponse)
async def me(current_user: UserRecord = Depends(get_current_user)):
    return CurrentUserResponse(username=current_user.username, role=current_user.role)
