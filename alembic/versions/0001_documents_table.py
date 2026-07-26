"""documents 表:知识库文档唯一事实源(状态机 + 版本化)。

Revision ID: 0001_documents
Revises:
"""
import sqlalchemy as sa
from alembic import op

revision = "0001_documents"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "documents",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("filename", sa.String(length=255), nullable=False, index=True),
        sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("status", sa.String(length=20), nullable=False, index=True),
        sa.Column("file_type", sa.String(length=50), nullable=False, server_default=""),
        sa.Column("failed_stage", sa.String(length=20), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("parent_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("leaf_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("status_history", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint("filename", "version", name="uq_document_filename_version"),
    )


def downgrade() -> None:
    op.drop_table("documents")
