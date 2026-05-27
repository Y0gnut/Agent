"""Layer 1: Data Agent - Raw data collection."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI

from prompts import DATA_AGENT_SYSTEM_PROMPT


class DataAgent:
    """Collects raw data on a research topic."""

    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY not found.")
        self.client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
        self.model = model

    def _extract_json(self, text: str) -> Dict[str, Any]:
        """Extract JSON from response text."""
        cleaned = re.sub(r'^```(?:json)?', '', text, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r'```$', '', cleaned).strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r'\{[\s\S]*\}', cleaned)
            if not match:
                raise ValueError(f"No valid JSON found in response: {text[:200]}")
            return json.loads(match.group(0))

    def collect(self, topic: str) -> Dict[str, Any]:
        """Collect raw data for a research topic."""
        user_prompt = f"""请针对以下研究主题收集大量原始数据，尽可能详尽。

研究主题：{topic}

数据收集要求：
1. 收集市场规模、增速、主要参与者、产品/服务、政策等各类数据
2. 每条数据必须包含真实来源和时间，不确定的标注[推测]
3. 数据越多越好，后续会有专门的分析层
4. 严格按照以下JSON格式返回，不要输出其他内容

返回的JSON必须包含：root.topic, root.collected_at, root.raw_data[], root.total_count, root.generated_ratio"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": DATA_AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=6000,
        )

        raw_text = response.choices[0].message.content if response.choices else ""
        if not raw_text:
            raise RuntimeError("DataAgent: Empty response from model")

        result = self._extract_json(raw_text)
        result["collected_at"] = datetime.now().isoformat()
        return result
