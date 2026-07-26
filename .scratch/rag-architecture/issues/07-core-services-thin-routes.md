# 07 — core 业务模块与薄路由迁移(migrate)

**What to build:** 剩余业务逻辑各归其位:身份模块(注册/登录/JWT/角色规则,返回领域错误由 API 层映射状态码)、会话模块(读写/删除/摘要/缓存协调,Agent 不再直接操作 ORM 与缓存 key)、聊天模块(经 RAG 小接口与 execution context 编排流式/非流式问答)、知识库模块(上传/覆盖/删除/列表的业务编排,调用 ETL 管线)。

HTTP 路由按域拆分为薄适配层:只做请求校验、鉴权依赖、调用 core、错误映射与响应转换。所有 HTTP 路径、请求响应字段、SSE 协议、鉴权边界保持兼容,前端零改动。

**Blocked by:** 05 — ETL 摄取管线模块化;06 — core/rag 深模块

**Status:** ready-for-agent

- [ ] 路由层不出现基础设施类型与业务编排,每个 route 可在注入假实现后无 Docker 测试
- [ ] core 各模块(identity/conversation/chat/knowledge_base)有基于 fake 依赖的行为单测
- [ ] 领域错误与 HTTP 状态码的映射集中在 API 层,错误字符串正则解析消失
- [ ] 前端不改一行代码即可正常使用全部功能,基线回归测试全绿
