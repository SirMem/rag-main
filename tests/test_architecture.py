"""依赖方向守卫:违反分层规则的 import 会让本测试失败,CI 可捕获。

规则(见 docs/rag-architecture-refactor.spec.md):
- api → core / models(不得直接触碰 infrastructure 与技术库)
- core → models / core 内部(不得依赖 FastAPI/SQLAlchemy/pymilvus/redis/infrastructure/api)
- etl → models / etl 内部(不得依赖 FastAPI/api/core 业务/infrastructure)
- infrastructure → models / infrastructure 内部(允许读取 src.core.config;不得依赖 api/core 业务/etl)
- composition root 可以组装一切
"""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"

# 各包禁止 import 的前缀(标准库与通用三方库不在管控范围)
FORBIDDEN = {
    "api": ["src.infrastructure", "src.etl", "sqlalchemy", "pymilvus", "redis"],
    "core": ["src.infrastructure", "src.api", "fastapi", "sqlalchemy", "pymilvus", "redis", "starlette"],
    "etl": ["src.infrastructure", "src.api", "src.core", "fastapi", "sqlalchemy", "pymilvus", "redis"],
    "infrastructure": ["src.api", "src.etl", "fastapi", "starlette"],
}
# 特例:infrastructure 允许读取统一配置;core/etl 也允许 config(属 core 自身)
ALLOWED_EXCEPTIONS = {
    "infrastructure": ["src.core.config"],
    "etl": ["src.core.config"],
}
# composition root 是唯一可以组装一切的文件
EXEMPT_FILES = {SRC / "composition.py"}


def _imports_of(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
    return names


def test_dependency_rules():
    violations = []
    for package, forbidden_prefixes in FORBIDDEN.items():
        allowed = ALLOWED_EXCEPTIONS.get(package, [])
        for path in (SRC / package).rglob("*.py"):
            if path in EXEMPT_FILES:
                continue
            for imported in _imports_of(path):
                if any(imported == a or imported.startswith(a + ".") for a in allowed):
                    continue
                for prefix in forbidden_prefixes:
                    if imported == prefix or imported.startswith(prefix + "."):
                        violations.append(f"{path.relative_to(SRC.parent)} 依赖了 {imported}(违反 {package} 层规则)")
    assert not violations, "\n".join(violations)


def test_no_legacy_backend_modules_left():
    backend = SRC.parent / "backend"
    leftovers = sorted(p.name for p in backend.glob("*.py") if p.name != "app.py")
    assert leftovers == [], f"backend/ 中仍残留旧模块: {leftovers}"


def test_core_config_is_only_env_gateway():
    """环境变量读取只允许出现在统一配置模块。"""
    offenders = []
    for path in SRC.rglob("*.py"):
        if path == SRC / "core" / "config.py":
            continue
        text = path.read_text(encoding="utf-8")
        if "os.getenv" in text or "os.environ" in text:
            offenders.append(str(path.relative_to(SRC.parent)))
    assert offenders == [], f"配置读取散落在: {offenders}"
