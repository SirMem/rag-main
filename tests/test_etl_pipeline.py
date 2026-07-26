"""ETL 摄取管线单测:三级分块层级/ID 稳定性、Leaf-only 入库、解析边界。

全部使用 fake 存储,无 Docker 依赖。
"""
import zipfile

import pytest

from conftest import make_fake_chunks
from fakes import FakeMilvusManager, FakeParentChunkStore
from src.etl.chunking import ThreeLevelChunker, build_chunk_id
from src.etl.loader import DocumentLoader, resolve_loader
from src.etl.pipeline import IngestionPipeline
from src.infrastructure.embedding import EmbeddingService
from src.models.errors import DocumentProcessingError

LONG_TEXT = "。".join(f"第{i}段:三级递归滑动分块策略验证文本,包含中英文 mixed content {i}" for i in range(80))


class TestThreeLevelChunker:
    def setup_method(self):
        self.chunker = ThreeLevelChunker()
        self.base = {"filename": "样例.docx", "file_path": "/tmp/样例.docx", "file_type": "Word", "page_number": 0}

    def test_empty_text_produces_no_chunks(self):
        assert self.chunker.split_page("", self.base, 0) == []

    def test_hierarchy_and_id_format(self):
        chunks = self.chunker.split_page(LONG_TEXT, self.base, 0)
        by_level = {level: [c for c in chunks if c["chunk_level"] == level] for level in (1, 2, 3)}
        assert by_level[1] and by_level[2] and by_level[3]

        by_id = {c["chunk_id"]: c for c in chunks}
        for l1 in by_level[1]:
            assert l1["parent_chunk_id"] == ""
            assert l1["root_chunk_id"] == l1["chunk_id"]
        for l2 in by_level[2]:
            parent = by_id[l2["parent_chunk_id"]]
            assert parent["chunk_level"] == 1
            assert l2["root_chunk_id"] == parent["chunk_id"]
        for l3 in by_level[3]:
            parent = by_id[l3["parent_chunk_id"]]
            assert parent["chunk_level"] == 2
            assert l3["root_chunk_id"] == parent["root_chunk_id"]

        assert by_level[1][0]["chunk_id"] == build_chunk_id("样例.docx", 0, 1, 0)
        for c in chunks:
            assert c["chunk_id"].startswith("样例.docx::p0::l")

    def test_chunk_ids_stable_across_runs(self):
        first = [c["chunk_id"] for c in self.chunker.split_page(LONG_TEXT, self.base, 0)]
        second = [c["chunk_id"] for c in ThreeLevelChunker().split_page(LONG_TEXT, self.base, 0)]
        assert first == second

    def test_chunk_idx_globally_increasing(self):
        chunks = self.chunker.split_page(LONG_TEXT, self.base, 7)
        assert [c["chunk_idx"] for c in chunks] == list(range(7, 7 + len(chunks)))


class _StubLoader:
    def __init__(self, chunks):
        self._chunks = chunks

    def load_document(self, file_path, filename):
        return self._chunks


class TestIngestionPipeline:
    @pytest.fixture
    def deps(self, tmp_path):
        return {
            "embedder": EmbeddingService(state_path=tmp_path / "bm25.json"),
            "vector_store": FakeMilvusManager(),
            "parent_store": FakeParentChunkStore(),
        }

    def _pipeline(self, chunks, deps):
        return IngestionPipeline(loader=_StubLoader(chunks), **deps)

    def test_leaf_only_storage(self, deps):
        chunks = make_fake_chunks("文档.docx")
        result = self._pipeline(chunks, deps).ingest_file("/tmp/文档.docx", "文档.docx")

        assert result.parent_count == 2 and result.leaf_count == 2
        # 向量库只存 L3 叶子块
        assert all(r["chunk_level"] == 3 for r in deps["vector_store"].rows)
        assert len(deps["vector_store"].rows) == 2
        # 父块存储只存 L1/L2
        levels = {c["chunk_level"] for c in deps["parent_store"].chunks.values()}
        assert levels == {1, 2}
        # BM25 语料统计与叶子块数量一致
        assert deps["embedder"]._total_docs == 2
        # 写入行携带稠密+稀疏向量与完整层级元数据
        row = deps["vector_store"].rows[0]
        assert row["dense_embedding"] and isinstance(row["sparse_embedding"], dict)
        assert row["parent_chunk_id"] and row["root_chunk_id"]

    def test_no_content_raises(self, deps):
        with pytest.raises(DocumentProcessingError, match="未能提取内容"):
            self._pipeline([], deps).ingest_file("/tmp/x.docx", "x.docx")

    def test_no_leaf_chunks_raises(self, deps):
        only_parents = [c for c in make_fake_chunks("y.docx") if c["chunk_level"] in (1, 2)]
        with pytest.raises(DocumentProcessingError, match="未生成可检索叶子分块"):
            self._pipeline(only_parents, deps).ingest_file("/tmp/y.docx", "y.docx")

    def test_parse_failure_wrapped(self, deps):
        class _BrokenLoader:
            def load_document(self, file_path, filename):
                raise RuntimeError("corrupt file")

        pipeline = IngestionPipeline(loader=_BrokenLoader(), **deps)
        with pytest.raises(DocumentProcessingError, match="文档处理失败"):
            pipeline.ingest_file("/tmp/z.docx", "z.docx")
        # 失败时不产生任何部分写入
        assert not deps["vector_store"].rows
        assert not deps["parent_store"].chunks


class TestDocumentParsing:
    def test_unsupported_extension_rejected(self):
        with pytest.raises(ValueError, match="不支持的文件类型"):
            resolve_loader("/tmp/notes.txt", "notes.txt")

    def test_word_document_parsed_into_three_levels(self, tmp_path):
        docx_path = tmp_path / "真实文档.docx"
        _write_minimal_docx(docx_path, "混合检索系统支持稠密向量与稀疏向量。" * 40)

        chunks = DocumentLoader().load_document(str(docx_path), "真实文档.docx")
        assert chunks
        assert {c["file_type"] for c in chunks} == {"Word"}
        assert {c["chunk_level"] for c in chunks} >= {1, 2, 3}

    def test_blank_pdf_yields_no_chunks(self, tmp_path):
        from pypdf import PdfWriter

        pdf_path = tmp_path / "blank.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        with open(pdf_path, "wb") as f:
            writer.write(f)

        assert DocumentLoader().load_document(str(pdf_path), "blank.pdf") == []


def _write_minimal_docx(path, text: str) -> None:
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("word/document.xml", document_xml)
