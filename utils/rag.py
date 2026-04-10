"""
RAG Module
==========
Builds a RAG prompt with retrieved ship context, then calls Qwen3.5-2B
to generate a natural-language ship identification report.
"""

from openai import OpenAI


class RAGGenerator:
    """Retrieve-reason-generate pipeline backed by Qwen3.5-2B."""

    SYSTEM_PROMPT = """你是一个专业的船舶识别与信息查询助手。用户会提供：
1. 从图片中识别到的船只信息（弦号、颜色、详细描述）
2. 数据库中检索到的相似船只记录

请根据这些信息，生成一份简洁专业的识别报告，包括：
- 识别到的弦号
- 船体颜色
- 详细描述
- 数据库匹配结果或相似船只推荐（含相似度分数）

如果弦号精确匹配，请明确指出。
如果没有精确匹配，请列出最相似的3艘船并给出推荐理由。"""

    def __init__(self, base_url: str = "http://localhost:8001/v1",
                 api_key: str = "EMPTY",
                 model: str = "Qwen3.5-2B"):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    def generate(self, query_info: dict, match_results: list) -> str:
        """
        Build RAG context and generate response.
        Args:
            query_info: { side_number, color, description }
            match_results: list of (side_number, similarity, ship_info) or exact match dict
        Returns: natural-language report string.
        """
        context = self._build_context(query_info, match_results)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": context},
            ],
            temperature=0.3,
            max_tokens=1024,
        )
        return resp.choices[0].message.content

    @staticmethod
    def _build_context(query: dict, matches: list) -> str:
        lines = [
            "## 从图片中识别到的船只信息",
            f"- 弦号：{query['side_number']}",
            f"- 颜色：{query['color']}",
            f"- 描述：{query['description']}",
            "",
            "## 数据库检索结果",
        ]
        if not matches:
            lines.append("未找到任何相似记录。")
        elif isinstance(matches, dict):
            # exact match
            lines.append(f"**精确匹配！** 找到弦号 {matches['side_number']} 的记录：")
            lines.append(f"- 颜色：{matches['color']}")
            lines.append(f"- 描述：{matches['description']}")
        else:
            lines.append("未找到精确匹配，以下为最相似的船只：")
            for i, (sid, sim, info) in enumerate(matches, 1):
                lines.append(f"{i}. 弦号: {sid} (相似度: {sim:.4f})")
                lines.append(f"   颜色: {info['color']}")
                lines.append(f"   描述: {info['description']}")
        return "\n".join(lines)
