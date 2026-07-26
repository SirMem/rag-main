"""请求级执行上下文:替代跨请求共享的模块级全局状态。

每次聊天请求创建独立的 ChatExecution,携带用户/会话标识、事件 sink、
工具调用预算与 RAG 溯源上下文,穿透 Agent → LangGraph → 检索工具的整条调用链。
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Optional, Protocol


class EventSink(Protocol):
    def emit_step(self, icon: str, label: str, detail: str = "") -> None: ...


class NullEventSink:
    """非流式请求使用:丢弃步骤事件。"""

    def emit_step(self, icon: str, label: str, detail: str = "") -> None:
        return None


class QueueEventSink:
    """把 RAG 步骤线程安全地推入所属请求的 asyncio 队列。

    检索工具可能在线程池中执行,因此经 call_soon_threadsafe 调度回请求所在事件循环。
    """

    def __init__(self, queue: asyncio.Queue, loop: asyncio.AbstractEventLoop):
        self._queue = queue
        self._loop = loop

    def emit_step(self, icon: str, label: str, detail: str = "") -> None:
        event = {"type": "rag_step", "step": {"icon": icon, "label": label, "detail": detail}}
        try:
            if not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self._queue.put_nowait, event)
        except RuntimeError:
            pass


@dataclass
class ChatExecution:
    """单次聊天请求的执行上下文。"""

    user_id: str
    session_id: str
    event_sink: EventSink = field(default_factory=NullEventSink)
    knowledge_tool_budget: int = 1
    knowledge_tool_calls: int = 0
    rag_context: Optional[dict] = None

    def emit_step(self, icon: str, label: str, detail: str = "") -> None:
        self.event_sink.emit_step(icon, label, detail)

    def try_consume_knowledge_call(self) -> bool:
        """占用一次知识库工具调用额度;超出预算返回 False。"""
        if self.knowledge_tool_calls >= self.knowledge_tool_budget:
            return False
        self.knowledge_tool_calls += 1
        return True
