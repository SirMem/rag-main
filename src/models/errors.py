"""领域错误体系:core 抛领域错误,由 api 层映射为 HTTP 状态码。"""


class DomainError(Exception):
    """领域错误基类。"""


class AuthError(DomainError):
    """认证失败(无效凭据/令牌)。"""


class PermissionDeniedError(DomainError):
    """权限不足。"""


class NotFoundError(DomainError):
    """资源不存在。"""


class ConflictError(DomainError):
    """资源冲突(如用户名已存在)。"""


class ValidationError(DomainError):
    """输入不合法。"""


class DocumentProcessingError(DomainError):
    """文档解析/分块/入库失败。"""


class InvalidStateTransition(DomainError):
    """文档状态机不允许的状态转移。"""


class UpstreamRateLimitError(DomainError):
    """上游模型服务限流/额度限制。"""


class UpstreamServiceError(DomainError):
    """上游服务异常(带原始状态码)。"""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code
