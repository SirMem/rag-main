"""实现 src.core.ports 各 port 的内存 fake,经 composition 容器注入。"""
import fnmatch
import json
import re
from datetime import datetime, timezone

from src.models.document_status import DocumentStatus, validate_transition


class FakeMilvusManager:
    """VectorStorePort 的内存实现,支持现有代码用到的过滤表达式。"""

    RESULT_FIELDS = [
        "text",
        "filename",
        "file_type",
        "page_number",
        "chunk_id",
        "parent_chunk_id",
        "root_chunk_id",
        "chunk_level",
        "chunk_idx",
        "doc_version",
    ]

    def __init__(self):
        self.rows: list[dict] = []
        self._auto_id = 0

    @classmethod
    def _match(cls, row: dict, expr: str) -> bool:
        expr = (expr or "").strip()
        if not expr:
            return True
        return all(cls._match_clause(row, clause.strip()) for clause in expr.split(" and "))

    @staticmethod
    def _match_clause(row: dict, expr: str) -> bool:
        m = re.fullmatch(r'filename\s*==\s*"([^"]*)"', expr)
        if m:
            return row.get("filename") == m.group(1)
        m = re.fullmatch(r"chunk_level\s*==\s*(\d+)", expr)
        if m:
            return int(row.get("chunk_level", 0)) == int(m.group(1))
        m = re.fullmatch(r"doc_version\s*==\s*(\d+)", expr)
        if m:
            version = row.get("doc_version")
            return version is not None and int(version) == int(m.group(1))
        m = re.fullmatch(r"doc_version\s*!=\s*(\d+)", expr)
        if m:
            version = row.get("doc_version")
            return version is not None and int(version) != int(m.group(1))
        m = re.fullmatch(r"chunk_id in \[(.*)\]", expr)
        if m:
            ids = re.findall(r'"([^"]*)"', m.group(1))
            return row.get("chunk_id") in ids
        raise AssertionError(f"fake milvus 不支持的过滤表达式: {expr}")

    @staticmethod
    def _project(row: dict, output_fields) -> dict:
        if not output_fields:
            return dict(row)
        return {field: row.get(field) for field in output_fields}

    def init_collection(self, dense_dim=None):
        return None

    def insert(self, data):
        for item in data:
            self._auto_id += 1
            stored = dict(item)
            stored["id"] = self._auto_id
            self.rows.append(stored)
        return {"insert_count": len(data)}

    def query(self, filter_expr="", output_fields=None, limit=10000, offset=0):
        matched = [r for r in self.rows if self._match(r, filter_expr)]
        return [self._project(r, output_fields) for r in matched[offset : offset + limit]]

    def query_all(self, filter_expr="", output_fields=None):
        fields = output_fields or ["filename", "file_type"]
        return [self._project(r, fields) for r in self.rows if self._match(r, filter_expr)]

    def delete(self, filter_expr):
        before = len(self.rows)
        self.rows[:] = [r for r in self.rows if not self._match(r, filter_expr)]
        return {"delete_count": before - len(self.rows)}

    def _score_and_rank(self, dense_embedding, filter_expr, top_k):
        scored = []
        for row in self.rows:
            if not self._match(row, filter_expr):
                continue
            row_vec = row.get("dense_embedding") or []
            score = sum(a * b for a, b in zip(dense_embedding, row_vec))
            scored.append((score, row))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        results = []
        for score, row in scored[:top_k]:
            formatted = {"id": row.get("id"), "score": float(score)}
            for field in self.RESULT_FIELDS:
                if field == "doc_version":
                    formatted[field] = row.get(field)
                else:
                    default = 0 if field in ("page_number", "chunk_level", "chunk_idx") else ""
                    formatted[field] = row.get(field, default)
            results.append(formatted)
        return results

    def hybrid_retrieve(self, dense_embedding, sparse_embedding, top_k=5, rrf_k=60, filter_expr=""):
        return self._score_and_rank(dense_embedding, filter_expr, top_k)

    def dense_retrieve(self, dense_embedding, top_k=5, filter_expr=""):
        return self._score_and_rank(dense_embedding, filter_expr, top_k)

    def has_collection(self):
        return True


class FakeParentChunkStore:
    """ParentChunkStorePort 的内存实现,按 (chunk_id, doc_version) 定位。"""

    def __init__(self):
        self.chunks: dict[tuple, dict] = {}

    def upsert_documents(self, docs):
        count = 0
        for doc in docs:
            chunk_id = (doc.get("chunk_id") or "").strip()
            if not chunk_id:
                continue
            version = int(doc.get("doc_version", 0) or 0)
            self.chunks[(chunk_id, version)] = dict(doc)
            count += 1
        return count

    def get_documents_by_refs(self, refs):
        results = []
        for chunk_id, version in refs:
            if version is not None and (chunk_id, int(version)) in self.chunks:
                results.append(self.chunks[(chunk_id, int(version))])
            elif version is None:
                matches = [v for (cid, _), v in self.chunks.items() if cid == chunk_id]
                if matches:
                    results.append(matches[0])
        return results

    def delete_by_filename(self, filename, doc_version=None):
        doomed = [
            key
            for key, value in self.chunks.items()
            if value.get("filename") == filename
            and (doc_version is None or key[1] == int(doc_version))
        ]
        for key in doomed:
            self.chunks.pop(key)
        return len(doomed)


class FakeDocumentRegistry:
    """DocumentRegistry 的内存实现;状态转移复用领域校验规则。"""

    def __init__(self):
        self.records: dict[int, dict] = {}
        self._next_id = 0

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def create_version(self, filename, file_type):
        old = [r for r in self.records.values() if r["filename"] == filename]
        version = max((r["version"] for r in old), default=0) + 1
        self._next_id += 1
        now = self._now()
        record = {
            "id": self._next_id,
            "filename": filename,
            "version": version,
            "status": DocumentStatus.UPLOADED.value,
            "file_type": file_type,
            "failed_stage": None,
            "error_message": None,
            "parent_count": 0,
            "leaf_count": 0,
            "status_history": [{"status": DocumentStatus.UPLOADED.value, "at": now}],
            "created_at": now,
            "updated_at": now,
        }
        self.records[record["id"]] = record
        return dict(record)

    def transition(self, document_id, new_status, failed_stage=None, error_message=None):
        record = self.records[document_id]
        validate_transition(record["status"], new_status.value)
        record["status"] = new_status.value
        record["failed_stage"] = failed_stage
        record["error_message"] = error_message
        record["status_history"] = record["status_history"] + [
            {"status": new_status.value, "at": self._now()}
        ]
        record["updated_at"] = self._now()
        return dict(record)

    def fail(self, document_id, stage, error_message):
        return self.transition(
            document_id, DocumentStatus.FAILED, failed_stage=stage, error_message=error_message
        )

    def activate(self, document_id):
        record = self.records[document_id]
        validate_transition(record["status"], DocumentStatus.ACTIVE.value)
        for other in self.records.values():
            if (
                other["filename"] == record["filename"]
                and other["id"] != document_id
                and other["status"] == DocumentStatus.ACTIVE.value
            ):
                validate_transition(other["status"], DocumentStatus.SUPERSEDED.value)
                other["status"] = DocumentStatus.SUPERSEDED.value
                other["status_history"] = other["status_history"] + [
                    {"status": DocumentStatus.SUPERSEDED.value, "at": self._now()}
                ]
        record["status"] = DocumentStatus.ACTIVE.value
        record["failed_stage"] = None
        record["error_message"] = None
        record["status_history"] = record["status_history"] + [
            {"status": DocumentStatus.ACTIVE.value, "at": self._now()}
        ]
        return dict(record)

    def active_version_map(self):
        return {
            r["filename"]: r["version"]
            for r in self.records.values()
            if r["status"] == DocumentStatus.ACTIVE.value
        }

    def get_active_record(self, filename):
        for r in self.records.values():
            if r["filename"] == filename and r["status"] == DocumentStatus.ACTIVE.value:
                return dict(r)
        return None

    def list_by_filename(self, filename):
        return sorted(
            (dict(r) for r in self.records.values() if r["filename"] == filename),
            key=lambda r: r["version"],
        )

    def delete_record(self, document_id):
        self.records.pop(document_id, None)

    def update_counts(self, document_id, parent_count, leaf_count):
        self.records[document_id]["parent_count"] = parent_count
        self.records[document_id]["leaf_count"] = leaf_count

    def get(self, document_id):
        return dict(self.records[document_id])

    def get_by_filename(self, filename):
        matches = [r for r in self.records.values() if r["filename"] == filename]
        return dict(max(matches, key=lambda r: r["version"])) if matches else None

    def list_documents(self):
        return [dict(r) for r in self.records.values()]

    def delete_by_filename(self, filename):
        doomed = [rid for rid, r in self.records.items() if r["filename"] == filename]
        for rid in doomed:
            self.records.pop(rid)
        return len(doomed)


class FakeCache:
    """CachePort 的内存实现。"""

    def __init__(self):
        self.store: dict[str, str] = {}

    def get_json(self, key):
        value = self.store.get(key)
        return json.loads(value) if value else None

    def set_json(self, key, value, ttl=None):
        self.store[key] = json.dumps(value, ensure_ascii=False)

    def delete(self, key):
        self.store.pop(key, None)

    def delete_pattern(self, pattern):
        for existing in [k for k in self.store if fnmatch.fnmatch(k, pattern)]:
            self.store.pop(existing, None)
