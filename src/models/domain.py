"""领域模型与值对象:不依赖 FastAPI、SQLAlchemy 或任何基础设施类型。

迁移期说明:检索链路当前仍以 dict 传递分块数据(行为兼容优先),
这些类型先作为 ports 的语义参照与新代码的目标类型;
检索管线契约化(ticket 06)后成为唯一载体。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class UserRecord:
    """用户领域记录(与 ORM 解耦)。"""

    id: int
    username: str
    password_hash: str
    role: str


@dataclass(frozen=True)
class ChunkRef:
    """三级分块的层级标识。"""

    chunk_id: str
    parent_chunk_id: str = ""
    root_chunk_id: str = ""
    chunk_level: int = 0


@dataclass
class DocumentChunk:
    """一个分块及其溯源元数据(L1/L2 父块与 L3 叶子块共用)。"""

    text: str
    filename: str
    file_type: str = ""
    file_path: str = ""
    page_number: int = 0
    chunk_idx: int = 0
    ref: ChunkRef = field(default_factory=lambda: ChunkRef(chunk_id=""))


@dataclass
class RetrievedChunk:
    """检索命中的分块:分块本体 + 检索阶段附加的评分信息。"""

    chunk: DocumentChunk
    score: float = 0.0
    rrf_rank: Optional[int] = None
    rerank_score: Optional[float] = None
    merged_from_children: bool = False
    merged_child_count: int = 0


@dataclass(frozen=True)
class IngestResult:
    """文档摄取结果。"""

    filename: str
    parent_count: int
    leaf_count: int
