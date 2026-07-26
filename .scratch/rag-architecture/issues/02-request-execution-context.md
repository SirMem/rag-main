# 02 — 请求级 ExecutionContext,消灭跨请求全局状态

**What to build:** 修复并发正确性 Bug:两个用户同时提问时,彼此的 RAG 检索步骤、溯源 trace、工具调用预算完全隔离,客户端中断只取消自己的生成任务。

为每次聊天请求创建独立的 execution context(至少包含用户标识、会话标识、事件 sink、工具调用预算、trace 收集器),穿透 Agent → LangGraph → 检索工具的整条调用链。工具通过线程安全的事件 sink 向当前请求的 SSE 流发送步骤,替代现有的进程级全局变量(`_LAST_RAG_CONTEXT`、`_RAG_STEP_QUEUE`、`_RAG_STEP_LOOP`、`_KNOWLEDGE_TOOL_CALLS_THIS_TURN` 四处必须全部消失)。

**Blocked by:** 01 — 行为基线回归测试装置

**Status:** ready-for-agent

- [ ] 并发隔离测试:A 的 rag_step 不进入 B 的流、A 的 trace 不覆盖 B、A 的工具预算不影响 B、A 取消后 B 继续生成
- [ ] 全部四个模块级全局变量被移除,请求级状态只存在于 execution context
- [ ] 同步工具在线程池中仍能安全地向所属请求的 SSE 流发事件
- [ ] 基线回归测试全绿(SSE 协议与响应结构不变)
