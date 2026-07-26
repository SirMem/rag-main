"""领域错误 → HTTP 状态码的集中映射(全应用唯一映射点)。"""
from fastapi import Request
from fastapi.responses import JSONResponse

from src.models.errors import (
    AuthError,
    ConflictError,
    DocumentProcessingError,
    DomainError,
    NotFoundError,
    PermissionDeniedError,
    UpstreamRateLimitError,
    UpstreamServiceError,
    ValidationError,
)


def _response(status_code: int, detail: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": detail}, headers=headers)


def register_exception_handlers(app) -> None:
    @app.exception_handler(ValidationError)
    async def _validation(request: Request, exc: ValidationError):
        return _response(400, str(exc))

    @app.exception_handler(AuthError)
    async def _auth(request: Request, exc: AuthError):
        return _response(401, str(exc), headers={"WWW-Authenticate": "Bearer"})

    @app.exception_handler(PermissionDeniedError)
    async def _permission(request: Request, exc: PermissionDeniedError):
        return _response(403, str(exc))

    @app.exception_handler(NotFoundError)
    async def _not_found(request: Request, exc: NotFoundError):
        return _response(404, str(exc))

    @app.exception_handler(ConflictError)
    async def _conflict(request: Request, exc: ConflictError):
        return _response(409, str(exc))

    @app.exception_handler(UpstreamRateLimitError)
    async def _rate_limit(request: Request, exc: UpstreamRateLimitError):
        return _response(
            429,
            (
                "上游模型服务触发限流/额度限制（429）。请检查账号额度/模型状态。\n"
                f"原始错误：{exc}"
            ),
        )

    @app.exception_handler(UpstreamServiceError)
    async def _upstream(request: Request, exc: UpstreamServiceError):
        return _response(exc.status_code, str(exc))

    @app.exception_handler(DocumentProcessingError)
    async def _document(request: Request, exc: DocumentProcessingError):
        return _response(500, str(exc))

    @app.exception_handler(DomainError)
    async def _domain(request: Request, exc: DomainError):
        return _response(500, str(exc))
