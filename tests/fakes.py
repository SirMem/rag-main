"""实现 src.core.ports 各 port 的内存 fake,经 composition 容器注入。"""
import fnmatch
import json
import re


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
    ]

    def __init__(self):
        self.rows: list[dict] = []
        self._auto_id = 0

    @staticmethod
    def _match(row: dict, expr: str) -> bool:
        expr = (expr or "").strip()
        if not expr:
            return True
        m = re.fullmatch(r'filename\s*==\s*"([^"]*)"', expr)
        if m:
            return row.get("filename") == m.group(1)
        m = re.fullmatch(r"chunk_level\s*==\s*(\d+)", expr)
        if m:
            return int(row.get("chunk_level", 0)) == int(m.group(1))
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
    """ParentChunkStorePort 的内存实现。"""

    def __init__(self):
        self.chunks: dict[str, dict] = {}

    def upsert_documents(self, docs):
        count = 0
        for doc in docs:
            chunk_id = (doc.get("chunk_id") or "").strip()
            if not chunk_id:
                continue
            self.chunks[chunk_id] = dict(doc)
            count += 1
        return count

    def get_documents_by_ids(self, chunk_ids):
        return [self.chunks[c] for c in chunk_ids if c in self.chunks]

    def delete_by_filename(self, filename):
        doomed = [k for k, v in self.chunks.items() if v.get("filename") == filename]
        for k in doomed:
            self.chunks.pop(k)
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
