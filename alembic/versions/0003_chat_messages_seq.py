"""chat_messages 增加会话内序号 seq(存量按 id 顺序回填)+ 唯一约束。

Revision ID: 0003_messages_seq
Revises: 0002_parent_version
"""
import sqlalchemy as sa
from alembic import op

revision = "0003_messages_seq"
down_revision = "0002_parent_version"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "chat_messages" not in inspector.get_table_names():
        # 全新环境:表由 create_all 兜底创建(已含 seq),无需迁移
        return

    columns = {col["name"] for col in inspector.get_columns("chat_messages")}
    if "seq" in columns:
        return

    with op.batch_alter_table("chat_messages") as batch:
        batch.add_column(sa.Column("seq", sa.Integer(), nullable=False, server_default="0"))

    # 存量消息按 id 顺序回填会话内序号(SQLite/PostgreSQL 兼容写法)
    op.execute(
        "UPDATE chat_messages SET seq = ("
        "SELECT COUNT(*) FROM chat_messages AS m2 "
        "WHERE m2.session_ref_id = chat_messages.session_ref_id AND m2.id <= chat_messages.id"
        ")"
    )

    op.create_unique_constraint(
        "uq_chat_message_session_seq", "chat_messages", ["session_ref_id", "seq"]
    )


def downgrade() -> None:
    op.drop_constraint("uq_chat_message_session_seq", "chat_messages")
    with op.batch_alter_table("chat_messages") as batch:
        batch.drop_column("seq")
