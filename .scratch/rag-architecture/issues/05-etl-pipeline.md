# 05 — ETL 摄取管线模块化(migrate)

**What to build:** 文档摄取成为一条独立、可单测的管线:加载 → 清洗 → L1/L2/L3 三级分块 → chunk ID 生成 → Dense/Sparse embedding → 父块与叶子块入库。管线不依赖 FastAPI 或 HTTP 请求对象,通过 ports 使用解析、向量化与存储能力。

分块参数、chunk ID 规则、父子关系语义全部保持不变——已有向量数据与父块必须继续有效。

**Blocked by:** 04 — infrastructure 适配层与领域模型迁移

**Status:** ready-for-agent

- [ ] 三级分块的层级关系、父子引用、chunk ID 稳定性可在无 Docker 环境下用假存储单测
- [ ] PDF/Word/Excel 解析结果、空文档、无叶子块等边界情况有用例
- [ ] 管线不出现 HTTP 类型(UploadFile/Response 等)
- [ ] 上传接口经管线入库后,检索行为与基线一致(基线回归测试全绿)
