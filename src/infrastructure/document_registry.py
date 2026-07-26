"""documents 表仓储:文档生命周期的唯一事实源。

状态转移规则由领域层(src.models.document_status)校验;
每次状态变更追加带时间戳的历史记录。
"""
from datetime import datetime

from src.infrastructure.database import SessionLocal
from src.infrastructure.orm import Document
from src.models.document_status import DocumentStatus, validate_transition
from src.models.errors import NotFoundError


def _to_dict(row: Document) -> dict:
    return {
        "id": row.id,
        "filename": row.filename,
        "version": row.version,
        "status": row.status,
        "file_type": row.file_type,
        "failed_stage": row.failed_stage,
        "error_message": row.error_message,
        "parent_count": row.parent_count,
        "leaf_count": row.leaf_count,
        "status_history": row.status_history or [],
        "created_at": row.created_at.isoformat(),
        "updated_at": row.updated_at.isoformat(),
    }


class DocumentRegistry:
    def __init__(self, session_factory=SessionLocal):
        self._session_factory = session_factory

    def create_or_replace(self, filename: str, file_type: str) -> dict:
        """为(重新)上传创建新生命周期记录;同名旧记录被替换,版本号递增。"""
        db = self._session_factory()
        try:
            now = datetime.utcnow()
            existing = (
                db.query(Document)
                .filter(Document.filename == filename)
                .order_by(Document.version.desc())
                .first()
            )
            version = existing.version + 1 if existing else 1
            if existing:
                db.delete(existing)
                db.flush()

            row = Document(
                filename=filename,
                version=version,
                status=DocumentStatus.UPLOADED.value,
                file_type=file_type,
                status_history=[{"status": DocumentStatus.UPLOADED.value, "at": now.isoformat()}],
                created_at=now,
                updated_at=now,
            )
            db.add(row)
            db.commit()
            db.refresh(row)
            return _to_dict(row)
        finally:
            db.close()

    def _get_row(self, db, document_id: int) -> Document:
        row = db.query(Document).filter(Document.id == document_id).first()
        if not row:
            raise NotFoundError(f"文档记录不存在: {document_id}")
        return row

    def transition(
        self,
        document_id: int,
        new_status: DocumentStatus,
        failed_stage: str | None = None,
        error_message: str | None = None,
    ) -> dict:
        db = self._session_factory()
        try:
            row = self._get_row(db, document_id)
            validate_transition(row.status, new_status.value)

            now = datetime.utcnow()
            row.status = new_status.value
            row.failed_stage = failed_stage
            row.error_message = error_message
            row.status_history = (row.status_history or []) + [
                {"status": new_status.value, "at": now.isoformat()}
            ]
            row.updated_at = now
            db.commit()
            db.refresh(row)
            return _to_dict(row)
        finally:
            db.close()

    def fail(self, document_id: int, stage: str, error_message: str) -> dict:
        return self.transition(
            document_id, DocumentStatus.FAILED, failed_stage=stage, error_message=error_message
        )

    def update_counts(self, document_id: int, parent_count: int, leaf_count: int) -> None:
        db = self._session_factory()
        try:
            row = self._get_row(db, document_id)
            row.parent_count = parent_count
            row.leaf_count = leaf_count
            row.updated_at = datetime.utcnow()
            db.commit()
        finally:
            db.close()

    def get(self, document_id: int) -> dict:
        db = self._session_factory()
        try:
            return _to_dict(self._get_row(db, document_id))
        finally:
            db.close()

    def get_by_filename(self, filename: str) -> dict | None:
        db = self._session_factory()
        try:
            row = (
                db.query(Document)
                .filter(Document.filename == filename)
                .order_by(Document.version.desc())
                .first()
            )
            return _to_dict(row) if row else None
        finally:
            db.close()

    def list_documents(self) -> list[dict]:
        db = self._session_factory()
        try:
            rows = db.query(Document).order_by(Document.updated_at.desc()).all()
            return [_to_dict(row) for row in rows]
        finally:
            db.close()

    def delete_by_filename(self, filename: str) -> int:
        db = self._session_factory()
        try:
            deleted = (
                db.query(Document)
                .filter(Document.filename == filename)
                .delete(synchronize_session=False)
            )
            db.commit()
            return deleted
        finally:
            db.close()
