# uvicorn + uv 多阶段构建的应用镜像。
# 运行时仅含主依赖(--no-dev,不带 pytest/httpx)。

# ---- builder:解析并缓存锁定的依赖 ----
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --no-install-project

# ---- runtime:精简运行镜像 ----
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
ENV PATH="/app/.venv/bin:$PATH" \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app
WORKDIR /app

COPY --from=builder /app/.venv .venv/
COPY . .

# 应用监听(compose 里映射到 8000)
EXPOSE 8000

# 由 backend/app.py 保证 src 可解析;embedding/BM25 状态写入 data/(compose 挂卷)
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]