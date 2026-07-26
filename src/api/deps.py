"""FastAPI 依赖:数据库会话、容器访问、当前用户与管理员校验。"""
from fastapi import Depends, Request
from fastapi.security import OAuth2PasswordBearer

from src.infrastructure.database import SessionLocal
from src.models.domain import UserRecord

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_container(request: Request):
    return request.app.state.container


def get_current_user(
    request: Request,
    token: str = Depends(oauth2_scheme),
    db=Depends(get_db),
) -> UserRecord:
    identity = request.app.state.container.identity_service
    return identity.get_user_by_token(db, token)


def require_admin(current_user: UserRecord = Depends(get_current_user)) -> UserRecord:
    from src.core.identity import IdentityService

    return IdentityService.require_admin(current_user)
