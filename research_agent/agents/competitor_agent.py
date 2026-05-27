"""Layer 2: Competitor Agent - Competitive analysis."""

from __future__ import annotations

import json
import os
from typing import Any, Dict

from dotenv import load_dotenv
from openai import OpenAI

from prompts import COMPETITOR_AGENT_SYSTEM_PROMPT


class CompetitorAgent:
    """Analyzes competitors and competitive landscape."""

    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY not found.")
        self.client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
        self.model = model

    def analyze(self, topic: str, raw_data: Dict[str, Any]) -> str:
        """Analyze competitors from raw data."""
        data_str = json.dumps(raw_data, ensure_ascii=False, indent=2)
        user_prompt = f"""研究主题：{topic}

以下是原始数据收集结果，请从中筛选与竞争对手相关的数据，
分析主要竞争对手的商业模式、市场地位和近期动态。

原始数据：
{data_str}

输出要求：
- 输出纯文本竞对分析报告，不要JSON
- 所有判断都必须基于原始数据，并在正文中标注证据来源（如：来源d002）
- 不要编造不在原始数据中的信息"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": COMPETITOR_AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=1400,
        )

        raw_text = response.choices[0].message.content if response.choices else ""
        if not raw_text:
            raise RuntimeError("CompetitorAgent: Empty response from model")

        return raw_text.strip()
