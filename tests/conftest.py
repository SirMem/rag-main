"""行为基线测试装置。

在导入任何 backend 模块之前:
1. 设置隔离的环境变量(SQLite 数据库、临时 BM25 状态、假 LLM 凭据);
2. 用桩模块替换 langchain_huggingface,避免加载 BGE-M3 模型;
3. 将 MilvusManager 替换为进程内内存实现。

测试通过 HTTP/SSE 边界断言外部行为,不触碰内部实现细节。
"""
import hashlib
import json
import os
import re
import sys
import tempfile
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"

_TMP_DIR = Path(tempfile.mkdtemp(prefix="supermew-baseline-"))

os.environ.update(
    {
        "DATABASE_URL": f"sqlite:///{(_TMP_DIR / 'baseline.db').as_posix()}",
        "BM25_STATE_PATH": str(_TMP_DIR / "bm25_state.json"),
        "REDIS_URL": "redis://127.0.0.1:1/0",
        "ARK_API_KEY": "test-key",
        "MODEL": "fake-chat-model",
        "GRADE_MODEL": "fake-grade-model",
        "BASE_URL": "http://127.0.0.1:9/v1",
        "JWT_SECRET_KEY": "baseline-test-secret",
        "ADMIN_INVITE_CODE": "admin-code-123",
        "PASSWORD_PBKDF2_ROUNDS": "1000",
        "EMBEDDING_MODEL": "fake-embedding-model",
    }
)


def _fake_dense_vector(text: str) -> list[float]:
    digest = hashlib.sha256((text or "").encode("utf-8")).digest()
    return [b / 255.0 for b in digest[:8]]


class _FakeHuggingFaceEmbeddings:
    """替代真实 BGE-M3 加载:确定性向量,零模型开销。"""

    def __init__(self, **kwargs):
        pass

    def embed_documents(self, texts):
        return [_fake_dense_vector(t) for t in texts]

    def embed_query(self, text):
        return _fake_dense_vector(text)


_fake_hf_module = types.ModuleType("langchain_huggingface")
_fake_hf_module.HuggingFaceEmbeddings = _FakeHuggingFaceEmbeddings
sys.modules["langchain_huggingface"] = _fake_hf_module

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(BACKEND_DIR))

# ---------------------------------------------------------------------------
# 经 composition 容器注入 fake adapter(实现 src.core.ports 各 port)
# ---------------------------------------------------------------------------
from fakes import FakeCache, FakeMilvusManager  # noqa: E402

import src.composition as composition  # noqa: E402

FAKE_MILVUS = FakeMilvusManager()
FAKE_CACHE = FakeCache()
MILVUS_ROWS = FAKE_MILVUS.rows
CACHE_STORE = FAKE_CACHE.store

_real_build_container = composition.build_container


def _test_build_container(settings=None, overrides=None):
    merged = dict(overrides or {})
    merged.setdefault("milvus_manager", FAKE_MILVUS)
    merged.setdefault("cache", FAKE_CACHE)
    return _real_build_container(settings, merged)


composition.build_container = _test_build_container

# ---------------------------------------------------------------------------
# 应用与 fixtures
# ---------------------------------------------------------------------------
import asyncio  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.messages import AIMessage, AIMessageChunk  # noqa: E402

import src.core.chat as chat_module  # noqa: E402
from src.infrastructure.database import Base, get_engine  # noqa: E402

SAMPLE_TRACE = {
    "tool_used": True,
    "tool_name": "search_knowledge_base",
    "query": "什么是测试",
    "expanded_query": "什么是测试",
    "retrieval_stage": "initial",
    "retrieval_mode": "hybrid",
    "candidate_k": 15,
    "leaf_retrieve_level": 3,
    "rerank_enabled": False,
    "rerank_applied": False,
    "auto_merge_enabled": True,
    "auto_merge_applied": False,
    "retrieved_chunks": [
        {"filename": "测试文档.docx", "page_number": 0, "text": "测试片段", "score": 0.9, "rrf_rank": 1}
    ],
}

STREAM_PIECES = ["你好", "，这是", "流式回答"]


class _UpstreamStatusError(Exception):
    """模拟上游 SDK 异常:携带类型化 status_code(如 openai.APIStatusError)。"""

    def __init__(self, message, status_code):
        super().__init__(message)
        self.status_code = status_code


class FakeAgent:
    """在 Agent 边界替身:内容确定,经请求级 ChatExecution 触发步骤/trace/错误路径。

    协定(测试用):消息含 `kb:` → 模拟知识库检索路径;含 `err429:` → 上游限流异常;
    含 `boom:` → 流式中途异常;含 `slow` → 分块间延迟(用于并发交错)。
    """

    def __init__(self, ctx):
        self.ctx = ctx

    def _kb_effects(self, user_text: str):
        self.ctx.emit_step("🔍", "正在检索知识库...", f"查询: {user_text[:50]}")
        self.ctx.emit_step("✅", "检索完成，找到 1 个片段", "模式: hybrid")
        self.ctx.rag_context = {"rag_trace": {**SAMPLE_TRACE, "query": user_text}}

    def invoke(self, payload, config=None):
        user_text = payload["messages"][-1].content
        if user_text.startswith("err429:"):
            raise _UpstreamStatusError("Error code: 429 - Rate limit exceeded", 429)
        if "kb:" in user_text:
            self.ctx.rag_context = {"rag_trace": {**SAMPLE_TRACE, "query": user_text}}
            return {"messages": payload["messages"] + [AIMessage(content="基于知识库的回答")]}
        return {"messages": payload["messages"] + [AIMessage(content=f"回答: {user_text}")]}

    async def astream(self, payload, stream_mode=None, config=None):
        user_text = payload["messages"][-1].content
        delay = 0.03 if "slow" in user_text else 0
        if "kb:" in user_text:
            self._kb_effects(user_text)
            await asyncio.sleep(0)
        for piece in STREAM_PIECES:
            if user_text.startswith("boom:") and piece == STREAM_PIECES[1]:
                raise RuntimeError("stream exploded")
            yield AIMessageChunk(content=piece), {}
            await asyncio.sleep(delay)


@pytest.fixture(scope="session")
def client():
    import app as app_module

    with TestClient(app_module.app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def clean_state(client, monkeypatch, tmp_path):
    # 数据库清空
    with get_engine().begin() as conn:
        for table in reversed(Base.metadata.sorted_tables):
            conn.execute(table.delete())
    # 内存 Milvus 与缓存清空
    MILVUS_ROWS.clear()
    CACHE_STORE.clear()
    # BM25 统计重置(实例来自 composition root 装配的容器)
    embedding_service = client.app.state.container.embedding_service
    embedding_service._vocab.clear()
    embedding_service._doc_freq.clear()
    embedding_service._vocab_counter = 0
    embedding_service._total_docs = 0
    embedding_service._sum_token_len = 0
    embedding_service._avg_doc_len = 1.0
    # Agent 替身(在 ChatService._build_agent 边界,保留请求级 ctx 语义) + 上传目录隔离
    monkeypatch.setattr(chat_module.ChatService, "_build_agent", lambda self, ctx: FakeAgent(ctx))
    monkeypatch.setattr(
        client.app.state.container.knowledge_service, "upload_dir", tmp_path / "documents"
    )
    yield


@pytest.fixture
def register_user(client):
    def _register(username: str, password: str = "pass1234", role: str = "user", admin_code: str | None = None):
        payload = {"username": username, "password": password, "role": role}
        if admin_code is not None:
            payload["admin_code"] = admin_code
        response = client.post("/auth/register", json=payload)
        assert response.status_code == 200, response.text
        return response.json()["access_token"]

    return _register


@pytest.fixture
def auth_headers(register_user):
    def _headers(username: str, **kwargs):
        token = register_user(username, **kwargs)
        return {"Authorization": f"Bearer {token}"}

    return _headers


def collect_sse_events(response) -> list:
    """解析 SSE 响应体为事件列表;[DONE] 标记保留为字符串。"""
    events = []
    for line in response.iter_lines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :]
        if payload == "[DONE]":
            events.append("[DONE]")
        else:
            events.append(json.loads(payload))
    return events


def make_fake_chunks(filename: str, file_type: str = "Word") -> list[dict]:
    """构造与真实三级分块同构的分块集(1 个 L1、1 个 L2、2 个 L3)。"""
    base = {"filename": filename, "file_path": f"/tmp/{filename}", "file_type": file_type, "page_number": 0}
    l1_id = f"{filename}::p0::l1::0"
    l2_id = f"{filename}::p0::l2::0"
    return [
        {**base, "text": f"{filename} 的一级分块内容", "chunk_id": l1_id, "parent_chunk_id": "", "root_chunk_id": l1_id, "chunk_level": 1, "chunk_idx": 0},
        {**base, "text": f"{filename} 的二级分块内容", "chunk_id": l2_id, "parent_chunk_id": l1_id, "root_chunk_id": l1_id, "chunk_level": 2, "chunk_idx": 1},
        {**base, "text": f"{filename} 的三级分块甲", "chunk_id": f"{filename}::p0::l3::0", "parent_chunk_id": l2_id, "root_chunk_id": l1_id, "chunk_level": 3, "chunk_idx": 2},
        {**base, "text": f"{filename} 的三级分块乙", "chunk_id": f"{filename}::p0::l3::1", "parent_chunk_id": l2_id, "root_chunk_id": l1_id, "chunk_level": 3, "chunk_idx": 3},
    ]
