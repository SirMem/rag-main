"""L1/L2/L3 三级递归滑动分块策略(纯逻辑,无框架/存储依赖)。

分块参数、chunk ID 规则与父子关系语义为既有数据契约,不可变更:
chunk_id = "{filename}::p{page}::l{level}::{index}"
L1: parent="" root=self;L2: parent=L1 root=L1;L3: parent=L2 root=L1。
"""
from typing import Dict, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "，", "、", " ", ""]


def build_chunk_id(filename: str, page_number: int, level: int, index: int) -> str:
    return f"{filename}::p{page_number}::l{level}::{index}"


class ThreeLevelChunker:
    """把一页文本切成三级层级分块。"""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        # 保留原有参数换算逻辑以兼容既有分块粒度
        level_1_size = max(1200, chunk_size * 2)
        level_1_overlap = max(240, chunk_overlap * 2)
        level_2_size = max(600, chunk_size)
        level_2_overlap = max(120, chunk_overlap)
        level_3_size = max(300, chunk_size // 2)
        level_3_overlap = max(60, chunk_overlap // 2)

        def _splitter(size: int, overlap: int) -> RecursiveCharacterTextSplitter:
            return RecursiveCharacterTextSplitter(
                chunk_size=size,
                chunk_overlap=overlap,
                add_start_index=True,
                separators=_SEPARATORS,
            )

        self._splitter_level_1 = _splitter(level_1_size, level_1_overlap)
        self._splitter_level_2 = _splitter(level_2_size, level_2_overlap)
        self._splitter_level_3 = _splitter(level_3_size, level_3_overlap)

    def split_page(self, text: str, base_doc: Dict, page_global_chunk_idx: int) -> List[Dict]:
        """把一页文本切为三级分块;返回按生成顺序排列的分块 dict 列表。"""
        if not text:
            return []

        chunks: List[Dict] = []
        page_number = int(base_doc.get("page_number", 0))
        filename = base_doc["filename"]

        level_1_docs = self._splitter_level_1.create_documents([text], [base_doc])
        level_1_counter = 0
        level_2_counter = 0
        level_3_counter = 0

        for level_1_doc in level_1_docs:
            level_1_text = (level_1_doc.page_content or "").strip()
            if not level_1_text:
                continue
            level_1_id = build_chunk_id(filename, page_number, 1, level_1_counter)
            level_1_counter += 1

            chunks.append({
                **base_doc,
                "text": level_1_text,
                "chunk_id": level_1_id,
                "parent_chunk_id": "",
                "root_chunk_id": level_1_id,
                "chunk_level": 1,
                "chunk_idx": page_global_chunk_idx,
            })
            page_global_chunk_idx += 1

            level_2_docs = self._splitter_level_2.create_documents([level_1_text], [base_doc])
            for level_2_doc in level_2_docs:
                level_2_text = (level_2_doc.page_content or "").strip()
                if not level_2_text:
                    continue
                level_2_id = build_chunk_id(filename, page_number, 2, level_2_counter)
                level_2_counter += 1

                chunks.append({
                    **base_doc,
                    "text": level_2_text,
                    "chunk_id": level_2_id,
                    "parent_chunk_id": level_1_id,
                    "root_chunk_id": level_1_id,
                    "chunk_level": 2,
                    "chunk_idx": page_global_chunk_idx,
                })
                page_global_chunk_idx += 1

                level_3_docs = self._splitter_level_3.create_documents([level_2_text], [base_doc])
                for level_3_doc in level_3_docs:
                    level_3_text = (level_3_doc.page_content or "").strip()
                    if not level_3_text:
                        continue
                    level_3_id = build_chunk_id(filename, page_number, 3, level_3_counter)
                    level_3_counter += 1
                    chunks.append({
                        **base_doc,
                        "text": level_3_text,
                        "chunk_id": level_3_id,
                        "parent_chunk_id": level_2_id,
                        "root_chunk_id": level_1_id,
                        "chunk_level": 3,
                        "chunk_idx": page_global_chunk_idx,
                    })
                    page_global_chunk_idx += 1

        return chunks
