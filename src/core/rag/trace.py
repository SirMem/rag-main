"""RAG trace 构建:各阶段结构化累积,字段与既有前端契约逐项一致。

新增管线阶段只需在此追加对应的构建/合并函数,不再手工在节点间搬运字段。
"""
from typing import Any, Dict, List, Tuple

_FIRST_NON_NULL_KEYS = ("rerank_model", "rerank_endpoint", "retrieval_mode", "candidate_k", "leaf_retrieve_level")


def build_initial_trace(query: str, results: List[dict], meta: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "tool_used": True,
        "tool_name": "search_knowledge_base",
        "query": query,
        "expanded_query": query,
        "retrieved_chunks": results,
        "initial_retrieved_chunks": results,
        "retrieval_stage": "initial",
        "rerank_enabled": meta.get("rerank_enabled"),
        "rerank_applied": meta.get("rerank_applied"),
        "rerank_model": meta.get("rerank_model"),
        "rerank_endpoint": meta.get("rerank_endpoint"),
        "rerank_error": meta.get("rerank_error"),
        "retrieval_mode": meta.get("retrieval_mode"),
        "candidate_k": meta.get("candidate_k"),
        "leaf_retrieve_level": meta.get("leaf_retrieve_level"),
        "auto_merge_enabled": meta.get("auto_merge_enabled"),
        "auto_merge_applied": meta.get("auto_merge_applied"),
        "auto_merge_threshold": meta.get("auto_merge_threshold"),
        "auto_merge_replaced_chunks": meta.get("auto_merge_replaced_chunks"),
        "auto_merge_steps": meta.get("auto_merge_steps"),
    }


def apply_grade(trace: Dict[str, Any], score: str, route: str) -> Dict[str, Any]:
    trace = dict(trace or {})
    trace.update({
        "grade_score": score,
        "grade_route": route,
        "rewrite_needed": route == "rewrite_question",
    })
    return trace


def apply_rewrite(trace: Dict[str, Any], strategy: str, expanded_query: str) -> Dict[str, Any]:
    trace = dict(trace or {})
    trace.update({
        "rewrite_strategy": strategy,
        "rewrite_query": expanded_query,
    })
    return trace


def merge_expansion_metas(labeled_metas: List[Tuple[str, Dict[str, Any]]]) -> Dict[str, Any]:
    """合并多路扩展检索(hyde/step_back)的 meta:布尔取或、首个非空、计数累加。"""
    merged: Dict[str, Any] = {
        "rerank_enabled": False,
        "rerank_applied": False,
        "rerank_model": None,
        "rerank_endpoint": None,
        "rerank_error": None,
        "retrieval_mode": None,
        "candidate_k": None,
        "leaf_retrieve_level": None,
        "auto_merge_enabled": None,
        "auto_merge_applied": False,
        "auto_merge_threshold": None,
        "auto_merge_replaced_chunks": 0,
        "auto_merge_steps": 0,
    }
    errors: List[str] = []
    for label, meta in labeled_metas:
        merged["rerank_enabled"] = merged["rerank_enabled"] or bool(meta.get("rerank_enabled"))
        merged["rerank_applied"] = merged["rerank_applied"] or bool(meta.get("rerank_applied"))
        merged["auto_merge_applied"] = merged["auto_merge_applied"] or bool(meta.get("auto_merge_applied"))
        for key in _FIRST_NON_NULL_KEYS:
            merged[key] = merged[key] or meta.get(key)
        merged["auto_merge_threshold"] = merged["auto_merge_threshold"] or meta.get("auto_merge_threshold")
        if merged["auto_merge_enabled"] is None:
            merged["auto_merge_enabled"] = meta.get("auto_merge_enabled")
        if meta.get("rerank_error"):
            errors.append(f"{label}:{meta.get('rerank_error')}")
        merged["auto_merge_replaced_chunks"] += int(meta.get("auto_merge_replaced_chunks") or 0)
        merged["auto_merge_steps"] += int(meta.get("auto_merge_steps") or 0)
    merged["rerank_error"] = "; ".join(errors) if errors else None
    return merged


def apply_expanded_stage(
    trace: Dict[str, Any],
    *,
    expanded_query: str,
    step_back_question: str,
    step_back_answer: str,
    hypothetical_doc: str,
    expansion_type: str,
    deduped: List[dict],
    merged_meta: Dict[str, Any],
) -> Dict[str, Any]:
    trace = dict(trace or {})
    trace.update({
        "expanded_query": expanded_query,
        "step_back_question": step_back_question,
        "step_back_answer": step_back_answer,
        "hypothetical_doc": hypothetical_doc,
        "expansion_type": expansion_type,
        "retrieved_chunks": deduped,
        "expanded_retrieved_chunks": deduped,
        "retrieval_stage": "expanded",
    })
    trace.update(merged_meta)
    return trace
