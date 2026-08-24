"""问答路由(非流式 + SSE 流式)。"""
import json

import anyio.to_thread
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from src.api.deps import get_container, get_current_user
from src.api.schemas import ChatRequest, ChatResponse
from src.models.domain import UserRecord
from src.models.errors import DomainError

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    request: ChatRequest,
    current_user: UserRecord = Depends(get_current_user),
    container=Depends(get_container),
):
    try:
        session_id = request.session_id or "default_session"
        # Agent 调用(含 LLM/检索)是阻塞链路,移入线程池执行
        resp = await anyio.to_thread.run_sync(
            container.chat_service.chat, request.message, current_user.username, session_id
        )
        return ChatResponse(**resp)
    except (DomainError, HTTPException):
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


"""Depend是干什么的"""
@router.post("/chat/stream")
async def chat_stream_endpoint(
    request: ChatRequest,
    current_user: UserRecord = Depends(get_current_user),
    container=Depends(get_container),
):
    """跟 Agent 对话 (流式)"""

    async def event_generator():
        try:
            session_id = request.session_id or "default_session"
            async for chunk in container.chat_service.chat_stream(
                request.message, current_user.username, session_id
            ):
                yield chunk
        except Exception as e:
            error_data = {"type": "error", "content": str(e)}
            yield f"data: {json.dumps(error_data)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

"""StreamingResponse是干什么的"""