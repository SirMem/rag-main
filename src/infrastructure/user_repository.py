"""用户仓储 adapter:ORM 查询收敛于此,向 core 返回领域记录而非 ORM 对象。"""
from src.models.domain import UserRecord
from src.infrastructure.orm import User


def _to_record(user: User) -> UserRecord:
    return UserRecord(
        id=user.id,
        username=user.username,
        password_hash=user.password_hash,
        role=user.role,
    )


class UserRepository:
    def get_by_username(self, db, username: str) -> UserRecord | None:
        user = db.query(User).filter(User.username == username).first()
        return _to_record(user) if user else None

    def create(self, db, username: str, password_hash: str, role: str) -> UserRecord:
        user = User(username=username, password_hash=password_hash, role=role)
        db.add(user)
        db.commit()
        db.refresh(user)
        return _to_record(user)
