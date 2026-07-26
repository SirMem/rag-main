"""会话存储 adapter(PostgreSQL + Redis 缓存协调)。"""
from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.infrastructure.database import SessionLocal
from src.infrastructure.orm import ChatMessage, ChatSession, User


class ConversationStore:
    """对话持久化与缓存协调。"""

    def __init__(self, cache, session_factory=SessionLocal):
        self._cache = cache
        self._session_factory = session_factory

    @staticmethod
    def _messages_cache_key(user_id: str, session_id: str) -> str:
        return f"chat_messages:{user_id}:{session_id}"

    @staticmethod
    def _sessions_cache_key(user_id: str) -> str:
        return f"chat_sessions:{user_id}"

    @staticmethod
    def _to_langchain_messages(records: list[dict]) -> list:
        messages = []
        for msg_data in records:
            msg_type = msg_data.get("type")
            content = msg_data.get("content", "")
            if msg_type == "human":
                messages.append(HumanMessage(content=content))
            elif msg_type == "ai":
                messages.append(AIMessage(content=content))
            elif msg_type == "system":
                messages.append(SystemMessage(content=content))
        return messages

    def _get_or_create_session(self, db, user, session_id: str) -> ChatSession:
        session = (
            db.query(ChatSession)
            .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
            .first()
        )
        if not session:
            session = ChatSession(user_id=user.id, session_id=session_id, metadata_json={})
            db.add(session)
            db.flush()
        return session

    def append_turn(
        self,
        user_id: str,
        session_id: str,
        human_text: str,
        ai_text: str,
        rag_trace: dict | None = None,
    ) -> None:
        """追加一轮对话(2 行插入):写入量与会话总长度无关。

        序号在事务内基于当前最大 seq 分配;唯一约束 (session, seq) 拦截并发冲突,
        冲突时重试重新取号,保证不丢消息、序号连续。
        """
        for attempt in range(3):
            db = self._session_factory()
            try:
                user = db.query(User).filter(User.username == user_id).first()
                if not user:
                    return
                session = self._get_or_create_session(db, user, session_id)

                last_seq = (
                    db.query(ChatMessage.seq)
                    .filter(ChatMessage.session_ref_id == session.id)
                    .order_by(ChatMessage.seq.desc())
                    .limit(1)
                    .scalar()
                ) or 0

                now = datetime.utcnow()
                db.add(ChatMessage(
                    session_ref_id=session.id, seq=last_seq + 1,
                    message_type="human", content=human_text, timestamp=now, rag_trace=None,
                ))
                db.add(ChatMessage(
                    session_ref_id=session.id, seq=last_seq + 2,
                    message_type="ai", content=ai_text, timestamp=now, rag_trace=rag_trace,
                ))
                session.updated_at = now
                db.commit()

                self._cache.delete(self._messages_cache_key(user_id, session_id))
                self._cache.delete(self._sessions_cache_key(user_id))
                return
            except Exception:
                db.rollback()
                if attempt == 2:
                    raise
            finally:
                db.close()

    def _summary_state(self, session: ChatSession) -> tuple[str, int]:
        meta = session.metadata_json or {}
        return meta.get("summary", ""), int(meta.get("summary_upto_seq", 0) or 0)

    def get_context_records(self, user_id: str, session_id: str) -> tuple[str, list[dict]]:
        """返回 (摘要文本, 摘要检查点之后的消息记录);供 LLM 上下文组装与压缩判断。"""
        db = self._session_factory()
        try:
            user = db.query(User).filter(User.username == user_id).first()
            if not user:
                return "", []
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                return "", []

            summary, upto_seq = self._summary_state(session)
            rows = (
                db.query(ChatMessage)
                .filter(ChatMessage.session_ref_id == session.id, ChatMessage.seq > upto_seq)
                .order_by(ChatMessage.seq.asc())
                .all()
            )
            records = [
                {"type": row.message_type, "content": row.content, "seq": row.seq}
                for row in rows
            ]
            return summary, records
        finally:
            db.close()

    def load_context(self, user_id: str, session_id: str) -> list:
        """组装 LLM 上下文:摘要(如有)+ 检查点之后的消息(langchain 形态)。"""
        summary, records = self.get_context_records(user_id, session_id)
        messages = []
        if summary:
            messages.append(SystemMessage(content=f"之前的对话摘要：\n{summary}"))
        messages.extend(self._to_langchain_messages(records))
        return messages

    def set_summary(self, user_id: str, session_id: str, summary: str, upto_seq: int) -> None:
        """摘要压缩位置记录在会话上;历史消息与溯源不受影响。"""
        db = self._session_factory()
        try:
            user = db.query(User).filter(User.username == user_id).first()
            if not user:
                return
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                return
            session.metadata_json = {
                **(session.metadata_json or {}),
                "summary": summary,
                "summary_upto_seq": int(upto_seq),
            }
            session.updated_at = datetime.utcnow()
            db.commit()
        finally:
            db.close()

    def list_session_infos(self, user_id: str) -> list[dict]:
        cached = self._cache.get_json(self._sessions_cache_key(user_id))
        if cached is not None:
            return cached

        db = self._session_factory()
        try:
            user = db.query(User).filter(User.username == user_id).first()
            if not user:
                return []

            sessions = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id)
                .order_by(ChatSession.updated_at.desc())
                .all()
            )
            result = []
            for s in sessions:
                count = db.query(ChatMessage).filter(ChatMessage.session_ref_id == s.id).count()
                result.append(
                    {
                        "session_id": s.session_id,
                        "updated_at": s.updated_at.isoformat(),
                        "message_count": count,
                    }
                )
            self._cache.set_json(self._sessions_cache_key(user_id), result)
            return result
        finally:
            db.close()

    def get_session_messages(self, user_id: str, session_id: str) -> list[dict]:
        cached = self._cache.get_json(self._messages_cache_key(user_id, session_id))
        if cached is not None:
            return cached

        db = self._session_factory()
        try:
            user = db.query(User).filter(User.username == user_id).first()
            if not user:
                return []
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                return []

            rows = (
                db.query(ChatMessage)
                .filter(ChatMessage.session_ref_id == session.id)
                .order_by(ChatMessage.seq.asc(), ChatMessage.id.asc())
                .all()
            )
            result = [
                {
                    "type": row.message_type,
                    "content": row.content,
                    "timestamp": row.timestamp.isoformat(),
                    "rag_trace": row.rag_trace,
                }
                for row in rows
            ]
            self._cache.set_json(self._messages_cache_key(user_id, session_id), result)
            return result
        finally:
            db.close()

    def delete_session(self, user_id: str, session_id: str) -> bool:
        """删除指定用户的会话，返回是否删除成功"""
        db = self._session_factory()
        try:
            user = db.query(User).filter(User.username == user_id).first()
            if not user:
                return False
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                return False

            db.delete(session)
            db.commit()
            self._cache.delete(self._messages_cache_key(user_id, session_id))
            self._cache.delete(self._sessions_cache_key(user_id))
            return True
        finally:
            db.close()
