"""会话路由。"""
import anyio.to_thread
from fastapi import APIRouter, Depends, HTTPException

from src.api.deps import get_container, get_current_user
from src.api.schemas import (
    MessageInfo,
    SessionDeleteResponse,
    SessionInfo,
    SessionListResponse,
    SessionMessagesResponse,
)
from src.models.domain import UserRecord
from src.models.errors import DomainError

router = APIRouter()


@router.get("/sessions/{session_id}", response_model=SessionMessagesResponse)
async def get_session_messages(
    session_id: str,
    current_user: UserRecord = Depends(get_current_user),
    container=Depends(get_container),
):
    """获取指定会话的所有消息"""
    try:
        records = await anyio.to_thread.run_sync(
            container.conversation_store.get_session_messages, current_user.username, session_id
        )
        messages = [
            MessageInfo(
                type=msg["type"],
                content=msg["content"],
                timestamp=msg["timestamp"],
                rag_trace=msg.get("rag_trace"),
            )
            for msg in records
        ]
        return SessionMessagesResponse(messages=messages)
    except (DomainError, HTTPException):
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sessions", response_model=SessionListResponse)
async def list_sessions(
    current_user: UserRecord = Depends(get_current_user), container=Depends(get_container)
):
    """获取当前用户的所有会话列表"""
    try:
        infos = await anyio.to_thread.run_sync(
            container.conversation_store.list_session_infos, current_user.username
        )
        sessions = [SessionInfo(**item) for item in infos]
        sessions.sort(key=lambda x: x.updated_at, reverse=True)
        return SessionListResponse(sessions=sessions)
    except (DomainError, HTTPException):
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/sessions/{session_id}", response_model=SessionDeleteResponse)
async def delete_session(
    session_id: str,
    current_user: UserRecord = Depends(get_current_user),
    container=Depends(get_container),
):
    """删除当前用户的指定会话"""
    try:
        deleted = await anyio.to_thread.run_sync(
            container.conversation_store.delete_session, current_user.username, session_id
        )
        if not deleted:
            raise HTTPException(status_code=404, detail="会话不存在")
        return SessionDeleteResponse(session_id=session_id, message="成功删除会话")
    except (DomainError, HTTPException):
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
