"""父级分块文档存储(用于 Auto-merging Retriever),按 (chunk_id, doc_version) 定位。"""
from datetime import datetime
from typing import List, Optional, Tuple

from sqlalchemy import and_, or_

from src.infrastructure.database import SessionLocal
from src.infrastructure.orm import ParentChunk


class ParentChunkStore:
    """基于 PostgreSQL + Redis 的父级分块存储。"""

    def __init__(self, cache):
        self._cache = cache

    @staticmethod
    def _to_dict(item: ParentChunk) -> dict:
        return {
            "text": item.text,
            "filename": item.filename,
            "file_type": item.file_type,
            "file_path": item.file_path,
            "page_number": item.page_number,
            "chunk_id": item.chunk_id,
            "parent_chunk_id": item.parent_chunk_id,
            "root_chunk_id": item.root_chunk_id,
            "chunk_level": item.chunk_level,
            "chunk_idx": item.chunk_idx,
            "doc_version": item.doc_version,
        }

    @staticmethod
    def _cache_key(chunk_id: str, doc_version: int) -> str:
        return f"parent_chunk:{chunk_id}:v{doc_version}"

    def upsert_documents(self, docs: List[dict]) -> int:
        """写入/更新父级分块(携带 doc_version),返回写入条数。"""
        if not docs:
            return 0

        db = SessionLocal()
        upserted = 0
        try:
            for doc in docs:
                chunk_id = (doc.get("chunk_id") or "").strip()
                if not chunk_id:
                    continue
                doc_version = int(doc.get("doc_version", 0) or 0)

                record = (
                    db.query(ParentChunk)
                    .filter(ParentChunk.chunk_id == chunk_id, ParentChunk.doc_version == doc_version)
                    .first()
                )
                payload = {
                    "text": doc.get("text", ""),
                    "filename": doc.get("filename", ""),
                    "file_type": doc.get("file_type", ""),
                    "file_path": doc.get("file_path", ""),
                    "page_number": int(doc.get("page_number", 0) or 0),
                    "parent_chunk_id": doc.get("parent_chunk_id", ""),
                    "root_chunk_id": doc.get("root_chunk_id", ""),
                    "chunk_level": int(doc.get("chunk_level", 0) or 0),
                    "chunk_idx": int(doc.get("chunk_idx", 0) or 0),
                    "updated_at": datetime.utcnow(),
                }
                cache_payload = {
                    "chunk_id": chunk_id,
                    "doc_version": doc_version,
                    **{
                        k: payload[k]
                        for k in (
                            "text", "filename", "file_type", "file_path", "page_number",
                            "parent_chunk_id", "root_chunk_id", "chunk_level", "chunk_idx",
                        )
                    },
                }
                if record:
                    for key, value in payload.items():
                        setattr(record, key, value)
                else:
                    db.add(ParentChunk(chunk_id=chunk_id, doc_version=doc_version, **payload))

                self._cache.set_json(self._cache_key(chunk_id, doc_version), cache_payload)
                upserted += 1

            db.commit()
        finally:
            db.close()

        return upserted

    def get_documents_by_refs(self, refs: List[Tuple[str, Optional[int]]]) -> List[dict]:
        """按 (chunk_id, doc_version) 批量取父块;version 为 None 时退化为按 chunk_id 匹配(兼容旧数据)。"""
        if not refs:
            return []

        normalized: List[Tuple[str, Optional[int]]] = []
        for chunk_id, version in refs:
            key = (chunk_id or "").strip()
            if key:
                normalized.append((key, version))

        results: dict = {}
        missing: List[Tuple[str, Optional[int]]] = []
        for chunk_id, version in normalized:
            if version is not None:
                cached = self._cache.get_json(self._cache_key(chunk_id, int(version)))
                if cached:
                    results[(chunk_id, version)] = cached
                    continue
            missing.append((chunk_id, version))

        if missing:
            db = SessionLocal()
            try:
                clauses = []
                for chunk_id, version in missing:
                    if version is None:
                        clauses.append(ParentChunk.chunk_id == chunk_id)
                    else:
                        clauses.append(
                            and_(ParentChunk.chunk_id == chunk_id, ParentChunk.doc_version == int(version))
                        )
                rows = db.query(ParentChunk).filter(or_(*clauses)).all()
                by_exact = {}
                by_id = {}
                for row in rows:
                    payload = self._to_dict(row)
                    by_exact[(row.chunk_id, row.doc_version)] = payload
                    by_id.setdefault(row.chunk_id, payload)
                    self._cache.set_json(self._cache_key(row.chunk_id, row.doc_version), payload)
                for chunk_id, version in missing:
                    if version is not None and (chunk_id, int(version)) in by_exact:
                        results[(chunk_id, version)] = by_exact[(chunk_id, int(version))]
                    elif version is None and chunk_id in by_id:
                        results[(chunk_id, version)] = by_id[chunk_id]
            finally:
                db.close()

        return [results[ref] for ref in normalized if ref in results]

    def delete_by_filename(self, filename: str, doc_version: Optional[int] = None) -> int:
        """删除父级分块(可限定版本),返回删除条数。"""
        if not filename:
            return 0

        db = SessionLocal()
        try:
            query = db.query(ParentChunk).filter(ParentChunk.filename == filename)
            if doc_version is not None:
                query = query.filter(ParentChunk.doc_version == int(doc_version))
            rows = query.all()
            deleted = len(rows)
            if deleted > 0:
                for row in rows:
                    self._cache.delete(self._cache_key(row.chunk_id, row.doc_version))
                    db.delete(row)
                db.commit()
            return deleted
        finally:
            db.close()
