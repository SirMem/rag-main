"""Agent 工具集:天气查询 + 知识库检索(经请求级上下文与 RagEngine)。"""
from typing import Optional

import requests
from langchain_core.tools import tool

from src.core.config import get_settings
from src.core.execution_context import ChatExecution

TOOL_LIMIT_MESSAGE = (
    "TOOL_CALL_LIMIT_REACHED: search_knowledge_base has already been called once in this turn. "
    "Use the existing retrieval result and provide the final answer directly."
)


def get_current_weather(location: str, extensions: Optional[str] = "base") -> str:
    """获取天气信息"""
    if not location:
        return "location参数不能为空"
    if extensions not in ("base", "all"):
        return "extensions参数错误，请输入base或all"

    settings = get_settings()
    if not settings.amap_weather_api or not settings.amap_api_key:
        return "天气服务未配置（缺少 AMAP_WEATHER_API 或 AMAP_API_KEY）"

    params = {
        "key": settings.amap_api_key,
        "city": location,
        "extensions": extensions,
        "output": "json",
    }

    try:
        resp = requests.get(settings.amap_weather_api, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if data.get("status") != "1":
            return f"查询失败：{data.get('info', '未知错误')}"

        if extensions == "base":
            lives = data.get("lives", [])
            if not lives:
                return f"未查询到 {location} 的天气数据"
            w = lives[0]
            return (
                f"【{w.get('city', location)} 实时天气】\n"
                f"天气状况：{w.get('weather', '未知')}\n"
                f"温度：{w.get('temperature', '未知')}℃\n"
                f"湿度：{w.get('humidity', '未知')}%\n"
                f"风向：{w.get('winddirection', '未知')}\n"
                f"风力：{w.get('windpower', '未知')}级\n"
                f"更新时间：{w.get('reporttime', '未知')}"
            )

        forecasts = data.get("forecasts", [])
        if not forecasts:
            return f"未查询到 {location} 的天气预报数据"
        f0 = forecasts[0]
        out = [f"【{f0.get('city', location)} 天气预报】", f"更新时间：{f0.get('reporttime', '未知')}", ""]
        today = (f0.get("casts") or [])[0] if f0.get("casts") else {}
        out += [
            "今日天气：",
            f"  白天：{today.get('dayweather','未知')}",
            f"  夜间：{today.get('nightweather','未知')}",
            f"  气温：{today.get('nighttemp','未知')}~{today.get('daytemp','未知')}℃",
        ]
        return "\n".join(out)

    except requests.exceptions.Timeout:
        return "错误：请求天气服务超时"
    except requests.exceptions.RequestException as e:
        return f"错误：天气服务请求失败 - {e}"
    except Exception as e:
        return f"错误：解析天气数据失败 - {e}"


def make_tools(ctx: ChatExecution, rag_engine) -> list:
    """为单次请求构造工具集;知识库工具经闭包持有该请求的执行上下文与 RAG 引擎。"""

    @tool("search_knowledge_base")
    def search_knowledge_base(query: str) -> str:
        """Search for information in the knowledge base using hybrid retrieval (dense + sparse vectors)."""
        if not ctx.try_consume_knowledge_call():
            return TOOL_LIMIT_MESSAGE

        rag_result = rag_engine.run(query, ctx)

        docs = rag_result.get("docs", []) if isinstance(rag_result, dict) else []
        rag_trace = rag_result.get("rag_trace", {}) if isinstance(rag_result, dict) else {}
        if rag_trace:
            ctx.rag_context = {"rag_trace": rag_trace}

        if not docs:
            return "No relevant documents found in the knowledge base."

        formatted = []
        for i, result in enumerate(docs, 1):
            source = result.get("filename", "Unknown")
            page = result.get("page_number", "N/A")
            text = result.get("text", "")
            formatted.append(f"[{i}] {source} (Page {page}):\n{text}")

        return "Retrieved Chunks:\n" + "\n\n---\n\n".join(formatted)

    return [get_current_weather, search_knowledge_base]
