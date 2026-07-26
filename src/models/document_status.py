"""文档生命周期状态机(纯领域规则,无持久化依赖)。

uploaded → parsing → chunking → indexing → active
              │          │          │
              └──────────┴──────────┴──→ failed(记录阶段+原因,可重试)
active(旧版本) → superseded → 清理完成后删除记录
active/failed → deleting → (三处存储清理完成后删除记录) / failed(cleanup,可重试)
failed → uploaded(摄取重试);failed(cleanup) → deleting(删除重试)
"""
from enum import Enum

from src.models.errors import InvalidStateTransition


class DocumentStatus(str, Enum):
    UPLOADED = "uploaded"
    PARSING = "parsing"
    CHUNKING = "chunking"
    INDEXING = "indexing"
    ACTIVE = "active"
    FAILED = "failed"
    SUPERSEDED = "superseded"
    DELETING = "deleting"


ALLOWED_TRANSITIONS: dict[DocumentStatus, set[DocumentStatus]] = {
    DocumentStatus.UPLOADED: {DocumentStatus.PARSING, DocumentStatus.FAILED},
    DocumentStatus.PARSING: {DocumentStatus.CHUNKING, DocumentStatus.FAILED},
    DocumentStatus.CHUNKING: {DocumentStatus.INDEXING, DocumentStatus.FAILED},
    DocumentStatus.INDEXING: {DocumentStatus.ACTIVE, DocumentStatus.FAILED},
    DocumentStatus.ACTIVE: {DocumentStatus.SUPERSEDED, DocumentStatus.DELETING},
    DocumentStatus.FAILED: {DocumentStatus.UPLOADED, DocumentStatus.DELETING},
    DocumentStatus.SUPERSEDED: set(),
    DocumentStatus.DELETING: {DocumentStatus.FAILED},
}

# 摄取失败可归属的阶段
FAILURE_STAGES = ("parsing", "chunking", "indexing", "cleanup")


def validate_transition(current: str, new: str) -> None:
    """校验状态转移;非法转移抛 InvalidStateTransition。"""
    try:
        current_status = DocumentStatus(current)
        new_status = DocumentStatus(new)
    except ValueError as exc:
        raise InvalidStateTransition(f"未知的文档状态: {exc}")

    if new_status not in ALLOWED_TRANSITIONS[current_status]:
        raise InvalidStateTransition(f"不允许的状态转移: {current} → {new}")
