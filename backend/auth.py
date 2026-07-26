"""兼容 facade:身份逻辑已迁至 src/core/identity.py,依赖项至 src/api/deps.py。"""
from src.api.deps import get_current_user, get_db, require_admin  # noqa: F401
from src.core.identity import IdentityService, get_password_hash, verify_password  # noqa: F401
