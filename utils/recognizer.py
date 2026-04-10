"""
Ship Recognition Module
========================
Uses Qwen3.5-VL (vision-language model) to identify ship attributes
from cropped ship images: side number, color, detailed description.
"""

import base64
from openai import OpenAI


def encode_image(image_path: str) -> str:
    """Read image file and return base64 string."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


class ShipRecognizer:
    """Call Qwen3.5-VL to extract ship attributes from an image."""

    SYSTEM_PROMPT = """你是一个专业的船舶识别助手。根据提供的船只图片，请仔细分析并以严格的JSON格式输出以下信息：

{
  "side_number": "船的弦号（如果看不清请输出 \"UNKNOWN\"）",
  "color": "船体的主要颜色",
  "description": "对船只的详细描述，包括船型、大小、特征标志、甲板结构等可见特征，50-100字"
}

注意：
1. 只输出JSON，不要输出任何其他文字
2. 如果图片中有多艘船，只分析最清晰/最大的一艘
3. 弦号通常是船体上印的编号或字母数字组合
4. 颜色描述要具体，如"白色船体、红色甲板"等"""

    def __init__(self, base_url: str = "http://localhost:8000/v1",
                 api_key: str = "EMPTY",
                 model: str = "Qwen3.5-VL"):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    def recognise(self, image_path: str) -> dict:
        """
        Analyse a ship image and return structured info.
        Returns: { side_number, color, description }
        """
        b64 = encode_image(image_path)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/jpeg;base64,{b64}"
                    }},
                ]},
            ],
            temperature=0.1,
            max_tokens=512,
        )
        raw = resp.choices[0].message.content.strip()

        # parse JSON from response (handle markdown code blocks)
        import json
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        result = json.loads(raw.strip())
        return {
            "side_number": result.get("side_number", "UNKNOWN"),
            "color": result.get("color", "未知"),
            "description": result.get("description", ""),
        }
