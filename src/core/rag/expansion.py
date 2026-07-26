"""查询扩展:Step-back 退步问题与 HyDE 假设性文档。"""


class QueryExpander:
    def __init__(self, model_factory):
        self._model_factory = model_factory
        self._model = None
        self._resolved = False

    def _get_model(self):
        if not self._resolved:
            self._model = self._model_factory()
            self._resolved = True
        return self._model

    def _generate_step_back_question(self, query: str) -> str:
        model = self._get_model()
        if not model:
            return ""
        prompt = (
            "请将用户的具体问题抽象成更高层次、更概括的‘退步问题’，"
            "用于探寻背后的通用原理或核心概念。只输出退步问题一句话，不要解释。\n"
            f"用户问题：{query}"
        )
        try:
            return (model.invoke(prompt).content or "").strip()
        except Exception:
            return ""

    def _answer_step_back_question(self, step_back_question: str) -> str:
        model = self._get_model()
        if not model or not step_back_question:
            return ""
        prompt = (
            "请简要回答以下退步问题，提供通用原理/背景知识，"
            "控制在120字以内。只输出答案，不要列出推理过程。\n"
            f"退步问题：{step_back_question}"
        )
        try:
            return (model.invoke(prompt).content or "").strip()
        except Exception:
            return ""

    def generate_hypothetical_document(self, query: str) -> str:
        model = self._get_model()
        if not model:
            return ""
        prompt = (
            "请基于用户问题生成一段‘假设性文档’，内容应像真实资料片段，"
            "用于帮助检索相关信息。文档可以包含合理推测，但需与问题语义相关。"
            "只输出文档正文，不要标题或解释。\n"
            f"用户问题：{query}"
        )
        try:
            return (model.invoke(prompt).content or "").strip()
        except Exception:
            return ""

    def step_back_expand(self, query: str) -> dict:
        step_back_question = self._generate_step_back_question(query)
        step_back_answer = self._answer_step_back_question(step_back_question)
        if step_back_question or step_back_answer:
            expanded_query = (
                f"{query}\n\n"
                f"退步问题：{step_back_question}\n"
                f"退步问题答案：{step_back_answer}"
            )
        else:
            expanded_query = query
        return {
            "step_back_question": step_back_question,
            "step_back_answer": step_back_answer,
            "expanded_query": expanded_query,
        }
