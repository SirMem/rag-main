"""文档加载:文件类型识别 + 解析为原始页,再交给三级分块。

不依赖 FastAPI/HTTP 类型;输入是文件路径,输出是分块 dict 列表。
"""
import os

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, UnstructuredExcelLoader

from src.etl.chunking import ThreeLevelChunker

SUPPORTED_SUFFIXES = (".pdf", ".docx", ".doc", ".xlsx", ".xls")


def resolve_loader(file_path: str, filename: str):
    """按扩展名选择解析器;不支持的类型抛 ValueError。"""
    file_lower = filename.lower()
    if file_lower.endswith(".pdf"):
        return "PDF", PyPDFLoader(file_path)
    if file_lower.endswith((".docx", ".doc")):
        return "Word", Docx2txtLoader(file_path)
    if file_lower.endswith((".xlsx", ".xls")):
        return "Excel", UnstructuredExcelLoader(file_path)
    raise ValueError(f"不支持的文件类型: {filename}")


class DocumentLoader:
    """文档加载和分片服务(公开契约与旧 backend.document_loader 一致)。"""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self._chunker = ThreeLevelChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def load_document(self, file_path: str, filename: str) -> list[dict]:
        """加载单个文档并做三级分块。"""
        doc_type, loader = resolve_loader(file_path, filename)

        try:
            raw_docs = loader.load()
            documents = []
            page_global_chunk_idx = 0
            for doc in raw_docs:
                base_doc = {
                    "filename": filename,
                    "file_path": file_path,
                    "file_type": doc_type,
                    "page_number": doc.metadata.get("page", 0),
                }
                page_chunks = self._chunker.split_page(
                    text=(doc.page_content or "").strip(),
                    base_doc=base_doc,
                    page_global_chunk_idx=page_global_chunk_idx,
                )
                page_global_chunk_idx += len(page_chunks)
                documents.extend(page_chunks)
            return documents
        except Exception as e:
            raise Exception(f"处理文档失败: {str(e)}")

    def load_documents_from_folder(self, folder_path: str) -> list[dict]:
        """从文件夹加载所有支持的文档并分片。"""
        all_documents = []
        for filename in os.listdir(folder_path):
            if not filename.lower().endswith(SUPPORTED_SUFFIXES):
                continue
            file_path = os.path.join(folder_path, filename)
            try:
                all_documents.extend(self.load_document(file_path, filename))
            except Exception:
                continue
        return all_documents
