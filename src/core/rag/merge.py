"""Auto-merging:L3 子块召回结果按阈值合并到 L2/L1 父级上下文。"""
from collections import defaultdict
from typing import Any, Dict, List, Tuple

from src.core.config import get_settings


class AutoMerger:
    def __init__(self, parent_store, settings_provider=get_settings):
        self._parent_store = parent_store
        self._settings = settings_provider

    def merge(self, docs: List[dict], top_k: int) -> Tuple[List[dict], Dict[str, Any]]:
        s = self._settings()
        if not s.auto_merge_enabled or not docs:
            return docs[:top_k], {
                "auto_merge_enabled": s.auto_merge_enabled,
                "auto_merge_applied": False,
                "auto_merge_threshold": s.auto_merge_threshold,
                "auto_merge_replaced_chunks": 0,
                "auto_merge_steps": 0,
            }

        # 两段自动合并：L3->L2，再 L2->L1。
        merged_docs, merged_count_l3_l2 = self._merge_to_parent_level(docs, s.auto_merge_threshold)
        merged_docs, merged_count_l2_l1 = self._merge_to_parent_level(merged_docs, s.auto_merge_threshold)

        merged_docs.sort(key=lambda item: item.get("score", 0.0), reverse=True)
        merged_docs = merged_docs[:top_k]

        replaced_count = merged_count_l3_l2 + merged_count_l2_l1
        return merged_docs, {
            "auto_merge_enabled": s.auto_merge_enabled,
            "auto_merge_applied": replaced_count > 0,
            "auto_merge_threshold": s.auto_merge_threshold,
            "auto_merge_replaced_chunks": replaced_count,
            "auto_merge_steps": int(merged_count_l3_l2 > 0) + int(merged_count_l2_l1 > 0),
        }

    def _merge_to_parent_level(self, docs: List[dict], threshold: int) -> Tuple[List[dict], int]:
        groups: Dict[str, List[dict]] = defaultdict(list)
        for doc in docs:
            parent_id = (doc.get("parent_chunk_id") or "").strip()
            if parent_id:
                groups[parent_id].append(doc)

        merge_parent_ids = [pid for pid, children in groups.items() if len(children) >= threshold]
        if not merge_parent_ids:
            return docs, 0

        # 版本随子块传递:同名文档新旧版本共存窗口内也只会合并到同版本父块
        refs = [(pid, groups[pid][0].get("doc_version")) for pid in merge_parent_ids]
        parent_docs = self._parent_store.get_documents_by_refs(refs)
        parent_map = {item.get("chunk_id", ""): item for item in parent_docs if item.get("chunk_id")}

        merged_docs: List[dict] = []
        merged_count = 0
        for doc in docs:
            parent_id = (doc.get("parent_chunk_id") or "").strip()
            if not parent_id or parent_id not in parent_map:
                merged_docs.append(doc)
                continue
            parent_doc = dict(parent_map[parent_id])
            score = doc.get("score")
            if score is not None:
                parent_doc["score"] = max(float(parent_doc.get("score", score)), float(score))
            parent_doc["merged_from_children"] = True
            parent_doc["merged_child_count"] = len(groups[parent_id])
            merged_docs.append(parent_doc)
            merged_count += 1

        deduped: List[dict] = []
        seen = set()
        for item in merged_docs:
            key = item.get("chunk_id") or (item.get("filename"), item.get("page_number"), item.get("text"))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)

        return deduped, merged_count
