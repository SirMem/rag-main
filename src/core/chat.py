"""聊天模块:经 RagEngine 小接口与请求级执行上下文编排问答。

上游模型异常按类型化状态码映射为领域错误(不再正则解析错误字符串)。
"""
import asyncio
import json

import anyio.to_thread
from langchain.agents import create_agent
from langchain_core.messages import AIMessageChunk, HumanMessage

from src.core.execution_context import ChatExecution, QueueEventSink
from src.core.agent_tools import make_tools
from src.models.errors import UpstreamRateLimitError, UpstreamServiceError

SYSTEM_PROMPT = (
    "You are a cute cat bot that loves to help users. "
    "When responding, you may use tools to assist. "
    "Use search_knowledge_base when users ask document/knowledge questions. "
    "Do not call the same tool repeatedly in one turn. At most one knowledge tool call per turn. "
    "Once you call search_knowledge_base and receive its result, you MUST immediately produce the Final Answer based on that result. "
    "After receiving search_knowledge_base result, you MUST NOT call any tool again (including get_current_weather or search_knowledge_base). "
    "If the retrieved context is insufficient, answer honestly that you don't know instead of making up facts. "
    "If tool results include a Step-back Question/Answer, use that general principle to reason and answer, "
    "but do not reveal chain-of-thought. "
    "If you don't know the answer, admit it honestly."
)

SUMMARY_TRIGGER = 50
SUMMARY_KEEP_FROM = 40


def _map_upstream_error(exc: Exception) -> Exception:
    """按异常携带的状态码分类上游错误;无状态码则原样抛出。"""
    status = getattr(exc, "status_code", None)
    if status == 429:
        return UpstreamRateLimitError(str(exc))
    if isinstance(status, int):
        return UpstreamServiceError(str(exc), status_code=status)
    return exc


class ChatService:
    def __init__(self, chat_model, rag_engine, conversations):
        self._model = chat_model
        self._rag_engine = rag_engine
        self._conversations = conversations

        """
        怎么构建的RAG engine"""

    def _build_agent(self, ctx: ChatExecution):
        """为单次请求构建 Agent:工具经闭包持有该请求的执行上下文。"""
        return create_agent(
            model=self._model,
            tools=make_tools(ctx, self._rag_engine),
            system_prompt=SYSTEM_PROMPT,
        )

    def _summarize_records(self, records: list[dict]) -> str:
        old_conversation = "\n".join(
            f"{'用户' if r['type'] == 'human' else 'AI'}: {r['content']}" for r in records
        )
        summary_prompt = f"""请总结以下对话的关键信息：

{old_conversation}
总结（包含用户信息、重要事实、待办事项）："""
        return self._model.invoke(summary_prompt).content

    def _maybe_compact(self, user_id: str, session_id: str) -> None:
        """摘要压缩:超过阈值时总结较早消息,检查点记录在会话上;消息本身不改写。"""
        summary, records = self._conversations.get_context_records(user_id, session_id)
        if len(records) <= SUMMARY_TRIGGER:
            return
        head = records[:SUMMARY_KEEP_FROM]
        merged_summary = self._summarize_records(head)
        if summary:
            merged_summary = f"{summary}\n{merged_summary}"
        self._conversations.set_summary(user_id, session_id, merged_summary, upto_seq=head[-1]["seq"])

    def chat(self, user_text: str, user_id: str, session_id: str) -> dict:
        """非流式问答(同步;由 api 层移入线程池执行)。"""
        messages = self._conversations.load_context(user_id, session_id)

        ctx = ChatExecution(user_id=user_id, session_id=session_id)
        agent = self._build_agent(ctx)

        messages.append(HumanMessage(content=user_text))
        try:
            result = agent.invoke({"messages": messages}, config={"recursion_limit": 8})
        except Exception as exc:
            raise _map_upstream_error(exc)

        response_content = ""
        if isinstance(result, dict):
            if "output" in result:
                response_content = result["output"]
            elif "messages" in result and result["messages"]:
                msg = result["messages"][-1]
                response_content = getattr(msg, "content", str(msg))
            else:
                response_content = str(result)
        elif hasattr(result, "content"):
            response_content = result.content
        else:
            response_content = str(result)

        rag_trace = (ctx.rag_context or {}).get("rag_trace")
        # 追加写入:每轮只插入本轮的 human/ai 两条消息
        self._conversations.append_turn(user_id, session_id, user_text, response_content, rag_trace)
        self._maybe_compact(user_id, session_id)

        return {"response": response_content, "rag_trace": rag_trace}

    async def chat_stream(self, user_text: str, user_id: str, session_id: str):
        """流式问答:统一输出队列 + 后台任务;RAG 步骤经请求级 QueueEventSink
        在工具执行期间实时推送,与其他并发请求完全隔离。"""
        """anyio的作用是多线程吗
        asyncio
        event_sink=QueueEventSink(output_queue, loop),
        _agent_worker的思路又是什么
        """
        messages = await anyio.to_thread.run_sync(self._conversations.load_context, user_id, session_id)

        output_queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        ctx = ChatExecution(
            user_id=user_id,
            session_id=session_id,
            event_sink=QueueEventSink(output_queue, loop),
        )
        agent = self._build_agent(ctx)

        messages.append(HumanMessage(content=user_text))

        full_response = ""

        async def _agent_worker():
            nonlocal full_response
            try:
                async for msg, metadata in agent.astream(
                    {"messages": messages},
                    stream_mode="messages",
                    config={"recursion_limit": 8},
                ):
                    if not isinstance(msg, AIMessageChunk):
                        continue
                    if getattr(msg, "tool_call_chunks", None):
                        continue

                    content = ""
                    if isinstance(msg.content, str):
                        content = msg.content
                    elif isinstance(msg.content, list):
                        for block in msg.content:
                            if isinstance(block, str):
                                content += block
                            elif isinstance(block, dict) and block.get("type") == "text":
                                content += block.get("text", "")

                    if content:
                        full_response += content
                        await output_queue.put({"type": "content", "content": content})
            except Exception as e:
                await output_queue.put({"type": "error", "content": str(e)})
            finally:
                # 哨兵：通知主循环 agent 已完成
                await output_queue.put(None)

        agent_task = asyncio.create_task(_agent_worker())

        try:
            while True:
                event = await output_queue.get()
                if event is None:
                    break
                yield f"data: {json.dumps(event)}\n\n"
        except GeneratorExit:
            # 客户端断开连接时只取消本请求的后台任务,不影响其他并发请求
            agent_task.cancel()
            try:
                await agent_task
            except asyncio.CancelledError:
                pass
            raise
        finally:
            if not agent_task.done():
                agent_task.cancel()

        rag_trace = (ctx.rag_context or {}).get("rag_trace")

        if rag_trace:
            yield f"data: {json.dumps({'type': 'trace', 'rag_trace': rag_trace})}\n\n"

        yield "data: [DONE]\n\n"

        # 追加写入 + 按需压缩(阻塞调用移入线程池)
        await anyio.to_thread.run_sync(
            lambda: self._conversations.append_turn(user_id, session_id, user_text, full_response, rag_trace)
        )
        await anyio.to_thread.run_sync(self._maybe_compact, user_id, session_id)
