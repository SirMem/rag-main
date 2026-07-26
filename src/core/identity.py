"""身份模块:注册、登录、密码哈希、JWT 与角色规则。

抛领域错误(src.models.errors),由 api 层统一映射 HTTP 状态码。
"""
import base64
import hashlib
import hmac
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from jose import JWTError, jwt

from src.core.config import get_settings
from src.models.domain import UserRecord
from src.models.errors import AuthError, ConflictError, PermissionDeniedError, ValidationError


@dataclass(frozen=True)
class AuthResult:
    access_token: str
    username: str
    role: str


def verify_password(plain_password: str, password_hash: str) -> bool:
    if not plain_password or not password_hash:
        return False

    # New format: pbkdf2_sha256$<rounds>$<salt_b64>$<digest_b64>
    if password_hash.startswith("pbkdf2_sha256$"):
        try:
            _, rounds, salt_b64, digest_b64 = password_hash.split("$", 3)
            salt = base64.b64decode(salt_b64.encode("ascii"))
            expected = base64.b64decode(digest_b64.encode("ascii"))
            calculated = hashlib.pbkdf2_hmac(
                "sha256",
                plain_password.encode("utf-8"),
                salt,
                int(rounds),
            )
            return hmac.compare_digest(calculated, expected)
        except Exception:
            return False

    # Backward compatibility for legacy passlib/bcrypt hashes.
    if password_hash.startswith("$2") or password_hash.startswith("$bcrypt"):
        try:
            from passlib.context import CryptContext

            legacy_context = CryptContext(schemes=["bcrypt_sha256", "bcrypt"], deprecated="auto")
            return legacy_context.verify(plain_password, password_hash)
        except Exception:
            return False

    return False


def get_password_hash(password: str) -> str:
    if not password:
        raise ValueError("password is required")

    rounds = get_settings().password_pbkdf2_rounds
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, rounds)
    salt_b64 = base64.b64encode(salt).decode("ascii")
    digest_b64 = base64.b64encode(digest).decode("ascii")
    return f"pbkdf2_sha256${rounds}${salt_b64}${digest_b64}"


class IdentityService:
    def __init__(self, user_repository, settings_provider=get_settings):
        self._users = user_repository
        self._settings = settings_provider

    def resolve_role(self, requested_role: str | None, admin_code: str | None) -> str:
        role = (requested_role or "user").strip().lower()
        if role != "admin":
            return "user"
        invite_code = self._settings().admin_invite_code
        if invite_code and admin_code == invite_code:
            return "admin"
        raise PermissionDeniedError("管理员邀请码错误")

    def register(self, db, username: str, password: str, requested_role: str | None, admin_code: str | None) -> AuthResult:
        username = (username or "").strip()
        password = (password or "").strip()
        if not username or not password:
            raise ValidationError("用户名和密码不能为空")

        if self._users.get_by_username(db, username):
            raise ConflictError("用户名已存在")

        role = self.resolve_role(requested_role, admin_code)
        self._users.create(db, username=username, password_hash=get_password_hash(password), role=role)
        return AuthResult(access_token=self.create_access_token(username, role), username=username, role=role)

    def login(self, db, username: str, password: str) -> AuthResult:
        user = self._users.get_by_username(db, username)
        if not user or not verify_password(password, user.password_hash):
            raise AuthError("用户名或密码错误")
        return AuthResult(
            access_token=self.create_access_token(user.username, user.role),
            username=user.username,
            role=user.role,
        )

    def create_access_token(self, username: str, role: str) -> str:
        settings = self._settings()
        expire = datetime.now(timezone.utc) + timedelta(minutes=settings.jwt_expire_minutes)
        payload = {"sub": username, "role": role, "exp": expire}
        return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)

    def get_user_by_token(self, db, token: str) -> UserRecord:
        settings = self._settings()
        try:
            payload = jwt.decode(token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])
            username = payload.get("sub")
            if not username:
                raise AuthError("无效或过期的认证令牌")
        except JWTError:
            raise AuthError("无效或过期的认证令牌")

        user = self._users.get_by_username(db, username)
        if not user:
            raise AuthError("无效或过期的认证令牌")
        return user

    @staticmethod
    def require_admin(user: UserRecord) -> UserRecord:
        if user.role != "admin":
            raise PermissionDeniedError("管理员权限不足")
        return user
