"""外部 Rerank HTTP adapter(实现 RerankerPort),自带失败降级。

任何请求/解析异常都不会向上抛出:降级返回原始召回结果,
并把错误原因写入 meta["rerank_error"],保证问答链路可用性。
"""
import json
from typing import Any, Dict, List, Tuple

import requests

from src.core.config import Settings, get_settings


class HttpReranker:
    def __init__(self, settings: Settings | None = None):
        self._settings = settings or get_settings()

    @property
    def endpoint(self) -> str:
        host = self._settings.rerank_binding_host
        if not host:
            return ""
        host = host.strip().rstrip("/")
        return host if host.endswith("/v1/rerank") else f"{host}/v1/rerank"

    @property
    def enabled(self) -> bool:
        s = self._settings
        return bool(s.rerank_model and s.rerank_api_key and s.rerank_binding_host)

    def rerank(self, query: str, docs: List[dict], top_k: int) -> Tuple[List[dict], Dict[str, Any]]:
        docs_with_rank = [{**doc, "rrf_rank": i} for i, doc in enumerate(docs, 1)]
        meta: Dict[str, Any] = {
            "rerank_enabled": self.enabled,
            "rerank_applied": False,
            "rerank_model": self._settings.rerank_model,
            "rerank_endpoint": self.endpoint,
            "rerank_error": None,
            "candidate_count": len(docs_with_rank),
        }
        if not docs_with_rank or not meta["rerank_enabled"]:
            return docs_with_rank[:top_k], meta

        payload = {
            "model": self._settings.rerank_model,
            "query": query,
            "documents": [doc.get("text", "") for doc in docs_with_rank],
            "top_n": min(top_k, len(docs_with_rank)),
            "return_documents": False,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._settings.rerank_api_key}",
        }
        try:
            meta["rerank_applied"] = True
            response = requests.post(self.endpoint, headers=headers, json=payload, timeout=15)
            if response.status_code >= 400:
                meta["rerank_error"] = f"HTTP {response.status_code}: {response.text}"
                return docs_with_rank[:top_k], meta

            items = response.json().get("results", [])
            reranked = []
            for item in items:
                idx = item.get("index")
                if isinstance(idx, int) and 0 <= idx < len(docs_with_rank):
                    doc = dict(docs_with_rank[idx])
                    score = item.get("relevance_score")
                    if score is not None:
                        doc["rerank_score"] = score
                    reranked.append(doc)

            if reranked:
                return reranked[:top_k], meta

            meta["rerank_error"] = "empty_rerank_results"
            return docs_with_rank[:top_k], meta
        except (requests.RequestException, json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
            meta["rerank_error"] = str(e)
            return docs_with_rank[:top_k], meta
