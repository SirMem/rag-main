"""知识库模块:文档上传/覆盖/删除/列表的业务编排。

documents 表(经 DocumentRegistry)是文档生命周期的唯一事实源:
摄取按状态机推进 uploaded → parsing → chunking → indexing → active,
任一阶段失败记录 failed(阶段+原因)。抛领域错误,由 api 层映射状态码。
"""
import os
from pathlib import Path

from src.models.document_status import DocumentStatus
from src.models.domain import IngestResult
from src.models.errors import ConflictError, NotFoundError, ValidationError

_FILE_TYPES = {
    ".pdf": "PDF",
    ".docx": "Word",
    ".doc": "Word",
    ".xlsx": "Excel",
    ".xls": "Excel",
}
SUPPORTED_SUFFIXES = tuple(_FILE_TYPES.keys())


def file_type_of(filename: str) -> str:
    lower = filename.lower()
    for suffix, file_type in _FILE_TYPES.items():
        if lower.endswith(suffix):
            return file_type
    return ""


class KnowledgeBaseService:
    def __init__(self, vector_store, parent_store, embedder, pipeline, registry,
                 upload_dir: Path, sparse_strategy=None):
        self._vector_store = vector_store
        self._parent_store = parent_store
        self._embedder = embedder
        self._pipeline = pipeline
        self._registry = registry
        self._sparse_strategy = sparse_strategy
        self.upload_dir = Path(upload_dir)

    def _on_texts_removed(self, texts: list[str]) -> None:
        if self._sparse_strategy is not None:
            self._sparse_strategy.on_documents_removed(texts)
        else:
            self._embedder.increment_remove_documents(texts)

    def _remove_vector_data(self, filter_expr: str) -> None:
        """按过滤条件删除向量数据,并对称扣减 BM25 统计。"""
        rows = self._vector_store.query_all(filter_expr=filter_expr, output_fields=["text"])
        self._on_texts_removed([r.get("text") or "" for r in rows])
        self._vector_store.delete(filter_expr)

    def _cleanup_version_data(self, filename: str, version: int) -> None:
        """清理指定版本的三处数据(幂等:重试与旧版本清理共用)。"""
        self._remove_vector_data(f'filename == "{filename}" and doc_version == {int(version)}')
        self._parent_store.delete_by_filename(filename, doc_version=int(version))

    def list_documents(self) -> list[dict]:
        """文档列表:直接来自 documents 表(唯一事实源),不再扫描向量库。"""
        latest: dict[str, dict] = {}
        for record in self._registry.list_documents():
            current = latest.get(record["filename"])
            if current is None or record["version"] > current["version"]:
                latest[record["filename"]] = record
        return [
            {
                "filename": record["filename"],
                "file_type": record["file_type"],
                "chunk_count": record["leaf_count"],
                "uploaded_at": record["created_at"],
                "status": record["status"],
                "version": record["version"],
                "failed_stage": record["failed_stage"],
                "error_message": record["error_message"],
            }
            for record in latest.values()
        ]

    def get_document_status(self, filename: str) -> dict | None:
        return self._registry.get_by_filename(filename)

    @staticmethod
    def validate_filename(filename: str) -> None:
        if not filename:
            raise ValidationError("文件名不能为空")
        if not filename.lower().endswith(SUPPORTED_SUFFIXES):
            raise ValidationError("仅支持 PDF、Word 和 Excel 文档")

    def begin_upload(self, filename: str, content: bytes) -> dict:
        """接收上传:保存文件并创建新版本 documents 记录(uploaded),立即返回。

        旧 active 版本保持可检索,直到新版本就绪后原子切换(零空窗更新)。
        """
        self.validate_filename(filename)

        os.makedirs(self.upload_dir, exist_ok=True)
        file_path = self.upload_dir / filename
        with open(file_path, "wb") as f:
            f.write(content)

        return self._registry.create_version(filename, file_type_of(filename))

    def process_document(self, document_id: int, filename: str, raise_errors: bool = False):
        """后台摄取:按状态机推进;以 (文件名, 版本) 为幂等键。

        写入全程旧版本继续服务;就绪后 activate 原子切换,再后台清理被取代版本。
        后台任务模式(raise_errors=False)下异常不向上抛,失败信息落在 documents 记录。
        """
        record = self._registry.get(document_id)
        version = record["version"]

        stage = "parsing"
        try:
            self._vector_store.init_collection()
            # 幂等:清理本版本可能存在的部分写入(重试场景)
            self._cleanup_version_data(filename, version)

            self._registry.transition(document_id, DocumentStatus.PARSING)
            chunks = self._pipeline.parse_chunks(str(self.upload_dir / filename), filename)
            for chunk in chunks:
                chunk["doc_version"] = version

            stage = "chunking"
            self._registry.transition(document_id, DocumentStatus.CHUNKING)
            parent_docs, leaf_docs = self._pipeline.partition(chunks)

            stage = "indexing"
            self._registry.transition(document_id, DocumentStatus.INDEXING)
            self._pipeline.index(parent_docs, leaf_docs)

            self._registry.update_counts(document_id, len(parent_docs), len(leaf_docs))
            # 原子切换:本版本 active,同名旧 active 同事务置 superseded
            self._registry.activate(document_id)

            # 后台清理被取代/遗留版本的三处数据
            self._cleanup_stale_versions(filename, keep_version=version)

            return IngestResult(
                filename=filename, parent_count=len(parent_docs), leaf_count=len(leaf_docs)
            )
        except Exception as exc:
            try:
                self._registry.fail(document_id, stage, str(exc))
            except Exception:
                pass
            if raise_errors:
                raise
            return None

    def _cleanup_stale_versions(self, filename: str, keep_version: int) -> None:
        """清理 superseded 与更早的 failed 版本;清理失败不影响已激活的新版本。"""
        try:
            for record in self._registry.list_by_filename(filename):
                if record["version"] == keep_version:
                    continue
                if record["status"] in (DocumentStatus.SUPERSEDED.value, DocumentStatus.FAILED.value):
                    self._cleanup_version_data(filename, record["version"])
                    self._registry.delete_record(record["id"])
        except Exception:
            pass

    def upload(self, filename: str, content: bytes) -> IngestResult:
        """同步上传(单测/内部工具用):接收 + 摄取一步完成,失败抛出。"""
        record = self.begin_upload(filename, content)
        return self.process_document(record["id"], filename, raise_errors=True)

    def retry(self, filename: str) -> dict:
        """失败文档重试。

        摄取失败(parsing/chunking/indexing)→ 回到 uploaded,调用方重新调度摄取;
        清理失败(cleanup)→ 恢复删除流程,完成后返回 status="deleted"。
        """
        record = self._registry.get_by_filename(filename)
        if not record:
            raise NotFoundError(f"文档不存在: {filename}")
        if record["status"] != DocumentStatus.FAILED.value:
            raise ConflictError(f"只有失败状态的文档可以重试(当前: {record['status']})")

        if record["failed_stage"] == "cleanup":
            self._resume_deletion(record, filename)
            return {**record, "status": "deleted"}

        if not (self.upload_dir / filename).exists():
            raise ValidationError("原始文件已不存在，请重新上传")
        return self._registry.transition(record["id"], DocumentStatus.UPLOADED)

    def recover_stale_documents(self) -> int:
        """启动自愈:进程崩溃时停留在中间状态的文档标记为 failed 供重试。"""
        in_flight = {
            DocumentStatus.UPLOADED.value,
            DocumentStatus.PARSING.value,
            DocumentStatus.CHUNKING.value,
            DocumentStatus.INDEXING.value,
        }
        recovered = 0
        for record in self._registry.list_documents():
            if record["status"] == DocumentStatus.DELETING.value:
                self._registry.fail(record["id"], "cleanup", "进程中断，删除未完成；可重试")
                recovered += 1
                continue
            if record["status"] not in in_flight:
                continue
            stage = record["status"] if record["status"] != DocumentStatus.UPLOADED.value else "parsing"
            self._registry.fail(record["id"], stage, "进程中断，摄取未完成；可重试")
            recovered += 1
        return recovered

    def _purge_all_versions(self, filename: str) -> int:
        """清理文档全部版本的三处数据(BM25 统计对称扣减 → 向量 → 父块)。"""
        rows = self._vector_store.query_all(
            filter_expr=f'filename == "{filename}"', output_fields=["text"]
        )
        self._on_texts_removed([r.get("text") or "" for r in rows])
        result = self._vector_store.delete(f'filename == "{filename}"')
        self._parent_store.delete_by_filename(filename)
        return result.get("delete_count", 0) if isinstance(result, dict) else 0

    def _resume_deletion(self, record: dict, filename: str) -> int:
        """(重试路径)从 failed(cleanup) 恢复删除;再失败依旧记录并抛出。"""
        self._registry.transition(record["id"], DocumentStatus.DELETING)
        try:
            deleted = self._purge_all_versions(filename)
            self._registry.delete_by_filename(filename)
            return deleted
        except Exception as exc:
            self._registry.fail(record["id"], "cleanup", str(exc))
            raise

    def delete(self, filename: str) -> int:
        """删除文档:经状态机推进(deleting → 记录移除);任何清理失败被记录且可重试。

        返回删除的向量条数。摄取进行中的文档不允许删除。
        """
        self._vector_store.init_collection()

        record = self._registry.get_by_filename(filename)
        if record is None:
            # 无登记记录的遗留数据:直接清理(保持宽容语义)
            return self._purge_all_versions(filename)

        deletable = {DocumentStatus.ACTIVE.value, DocumentStatus.FAILED.value}
        if record["status"] not in deletable:
            raise ConflictError(f"文档正在处理中,无法删除(当前: {record['status']})")

        self._registry.transition(record["id"], DocumentStatus.DELETING)
        try:
            deleted = self._purge_all_versions(filename)
            self._registry.delete_by_filename(filename)
            return deleted
        except Exception as exc:
            # 失败进入可重试状态,原因可见;不静默吞错
            self._registry.fail(record["id"], "cleanup", str(exc))
            raise
