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
# 内存版 Milvus:类级替换 MilvusManager 的方法,支持现有代码用到的过滤表达式
# ---------------------------------------------------------------------------
import milvus_client  # noqa: E402

MILVUS_ROWS: list[dict] = []
_MILVUS_AUTO_ID = [0]


def _milvus_match(row: dict, expr: str) -> bool:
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


def _project(row: dict, output_fields) -> dict:
    if not output_fields:
        return dict(row)
    return {field: row.get(field) for field in output_fields}


def _fake_init_collection(self, dense_dim=None):
    return None


def _fake_insert(self, data):
    for item in data:
        _MILVUS_AUTO_ID[0] += 1
        stored = dict(item)
        stored["id"] = _MILVUS_AUTO_ID[0]
        MILVUS_ROWS.append(stored)
    return {"insert_count": len(data)}


def _fake_query(self, filter_expr="", output_fields=None, limit=10000, offset=0):
    matched = [r for r in MILVUS_ROWS if _milvus_match(r, filter_expr)]
    return [_project(r, output_fields) for r in matched[offset : offset + limit]]


def _fake_query_all(self, filter_expr="", output_fields=None):
    fields = output_fields or ["filename", "file_type"]
    return [_project(r, fields) for r in MILVUS_ROWS if _milvus_match(r, filter_expr)]


def _fake_delete(self, filter_expr):
    before = len(MILVUS_ROWS)
    MILVUS_ROWS[:] = [r for r in MILVUS_ROWS if not _milvus_match(r, filter_expr)]
    return {"delete_count": before - len(MILVUS_ROWS)}


_RESULT_FIELDS = [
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


def _score_and_rank(dense_embedding, filter_expr, top_k):
    scored = []
    for row in MILVUS_ROWS:
        if not _milvus_match(row, filter_expr):
            continue
        row_vec = row.get("dense_embedding") or []
        score = sum(a * b for a, b in zip(dense_embedding, row_vec))
        scored.append((score, row))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    results = []
    for score, row in scored[:top_k]:
        formatted = {"id": row.get("id"), "score": float(score)}
        for field in _RESULT_FIELDS:
            formatted[field] = row.get(field, "" if field not in ("page_number", "chunk_level", "chunk_idx") else 0)
        results.append(formatted)
    return results


def _fake_hybrid_retrieve(self, dense_embedding, sparse_embedding, top_k=5, rrf_k=60, filter_expr=""):
    return _score_and_rank(dense_embedding, filter_expr, top_k)


def _fake_dense_retrieve(self, dense_embedding, top_k=5, filter_expr=""):
    return _score_and_rank(dense_embedding, filter_expr, top_k)


def _fake_has_collection(self):
    return True


milvus_client.MilvusManager.init_collection = _fake_init_collection
milvus_client.MilvusManager.insert = _fake_insert
milvus_client.MilvusManager.query = _fake_query
milvus_client.MilvusManager.query_all = _fake_query_all
milvus_client.MilvusManager.delete = _fake_delete
milvus_client.MilvusManager.hybrid_retrieve = _fake_hybrid_retrieve
milvus_client.MilvusManager.dense_retrieve = _fake_dense_retrieve
milvus_client.MilvusManager.has_collection = _fake_has_collection

# ---------------------------------------------------------------------------
# 内存版缓存:避免等待真实 Redis 连接失败,并真实覆盖缓存读写/失效路径
# ---------------------------------------------------------------------------
import fnmatch  # noqa: E402

import cache as cache_module  # noqa: E402

CACHE_STORE: dict[str, str] = {}


def _cache_get_json(self, key):
    value = CACHE_STORE.get(self._key(key))
    return json.loads(value) if value else None


def _cache_set_json(self, key, value, ttl=None):
    CACHE_STORE[self._key(key)] = json.dumps(value, ensure_ascii=False)


def _cache_delete(self, key):
    CACHE_STORE.pop(self._key(key), None)


def _cache_delete_pattern(self, pattern):
    full = self._key(pattern)
    for existing in [k for k in CACHE_STORE if fnmatch.fnmatch(k, full)]:
        CACHE_STORE.pop(existing, None)


cache_module.RedisCache.get_json = _cache_get_json
cache_module.RedisCache.set_json = _cache_set_json
cache_module.RedisCache.delete = _cache_delete
cache_module.RedisCache.delete_pattern = _cache_delete_pattern

# ---------------------------------------------------------------------------
# 应用与 fixtures
# ---------------------------------------------------------------------------
import asyncio  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.messages import AIMessage, AIMessageChunk  # noqa: E402

import agent as agent_module  # noqa: E402
import api as api_module  # noqa: E402
from database import Base, get_engine  # noqa: E402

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
            raise Exception("Error code: 429 - Rate limit exceeded")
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
    # Agent 替身(在 build_agent 边界,保留请求级 ctx 语义) + 上传目录隔离
    monkeypatch.setattr(agent_module, "build_agent", lambda ctx: FakeAgent(ctx))
    monkeypatch.setattr(api_module, "UPLOAD_DIR", tmp_path / "documents")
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
