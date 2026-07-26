"""parent_chunks 增加 doc_version 并改为 (chunk_id, doc_version) 复合主键。

同一文档新旧版本的父块在切换窗口内共存,复合主键避免 chunk_id 冲突。

Revision ID: 0002_parent_version
Revises: 0001_documents
"""
import sqlalchemy as sa
from alembic import op

revision = "0002_parent_version"
down_revision = "0001_documents"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "parent_chunks" not in inspector.get_table_names():
        # 全新环境:表由 create_all 兜底创建(已含 doc_version),无需迁移
        return

    columns = {col["name"] for col in inspector.get_columns("parent_chunks")}
    if "doc_version" in columns:
        return

    with op.batch_alter_table("parent_chunks") as batch:
        batch.add_column(sa.Column("doc_version", sa.Integer(), nullable=False, server_default="0"))

    # 复合主键:SQLite 经 batch 模式重建表;PostgreSQL 直接改约束
    with op.batch_alter_table("parent_chunks") as batch:
        try:
            batch.drop_constraint("parent_chunks_pkey", type_="primary")
        except Exception:
            pass
        batch.create_primary_key("pk_parent_chunks", ["chunk_id", "doc_version"])


def downgrade() -> None:
    with op.batch_alter_table("parent_chunks") as batch:
        batch.drop_column("doc_version")
