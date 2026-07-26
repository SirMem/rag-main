# 08 — 收缩:删除旧实现 + 依赖规则守卫(contract)

**What to build:** expand–contract 的收口:确认所有调用方已迁移后,删除旧的兼容 facade 与旧实现,项目中不再存在两套业务逻辑。依赖方向规则(api→core、core→models/ports、infrastructure→models、composition root 组装一切;core 不依赖 FastAPI/ORM/pymilvus/redis)用自动化手段固化,未来违反即测试失败。README 与启动说明同步新结构。

**Blocked by:** 07 — core 业务模块与薄路由迁移

**Status:** ready-for-agent

- [ ] 旧实现全部删除,无兼容 facade 残留
- [ ] 依赖方向规则有自动化守卫(import 检查测试),违规可被 CI 捕获
- [ ] README/启动说明与新结构一致,新开发者可按文档跑起项目
- [ ] 基线回归测试与并发隔离测试全绿;重构 spec 的完成标准逐条满足
