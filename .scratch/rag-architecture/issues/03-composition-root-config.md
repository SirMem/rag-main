# 03 — Composition root + 统一配置 + lifespan 装配(expand)

**What to build:** 应用获得一个集中、可见的组装点:启动时统一加载配置并装配数据库、缓存、向量库、embedding、LLM 等重资源,通过应用生命周期(lifespan)管理创建与关闭;散落各模块的环境变量读取收口到统一的类型化配置。

这是分层迁移的 expand 起点:建立新的顶层包骨架与 composition root,旧模块保持可用(后续 ticket 逐批迁移其内容并转为兼容 facade)。部署入口保持兼容,应用外部行为不变。

**Blocked by:** 01 — 行为基线回归测试装置

**Status:** ready-for-agent

- [ ] 所有配置项收口到单一类型化配置对象,模块内不再散落读取环境变量
- [ ] 重资源在 lifespan 中创建与关闭,业务模块不在 import 时创建全局 adapter
- [ ] 新顶层包骨架就位,composition root 是唯一组装点
- [ ] 已废弃的启动事件写法被替换
- [ ] 原启动方式仍可用,基线回归测试全绿
