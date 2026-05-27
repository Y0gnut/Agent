"""Layer 3: Synthesis Agent - Synthesize three analysis results into final report."""

from __future__ import annotations

import os
from typing import Any, Dict

from dotenv import load_dotenv
from openai import OpenAI

from prompts import SYNTHESIS_AGENT_SYSTEM_PROMPT


class SynthesisAgent:
    """Synthesizes industry, competitor, and customer analyses into final report."""

    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY not found.")
        self.client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
        self.model = model

    def synthesize(
        self,
        topic: str,
        industry_report: str,
        competitor_report: str,
        customer_report: str,
        aligner_result: Dict[str, Any],
    ) -> str:
        """Synthesize three agent outputs into final strategic report."""
        combined_reports = f"""【行业分析报告】
{industry_report}

【竞对分析报告】
{competitor_report}

【客户分析报告】
{customer_report}
"""

        user_prompt = f"""研究主题：{topic}

以下是来自三个专职分析Agent的完整文本报告：

{combined_reports}

文本覆盖情况：
- 行业报告字数：{aligner_result.get('report_lengths', {}).get('industry', {}).get('characters', 0)}
- 竞对报告字数：{aligner_result.get('report_lengths', {}).get('competitor', {}).get('characters', 0)}
- 客户报告字数：{aligner_result.get('report_lengths', {}).get('customer', {}).get('characters', 0)}
- 总字符数：{aligner_result.get('text_coverage', {}).get('combined_characters', 0)}
- 数据缺口：{'; '.join(aligner_result.get('data_gaps', [])[:5]) or '无明显缺口'}

请基于这三份报告综合生成最终的战略研究总报告。
必须输出纯文本，不要JSON，不要代码块，直接给出可读的战略研究报告正文。
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYNTHESIS_AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=7000,
        )

        raw_text = response.choices[0].message.content if response.choices else ""
        if not raw_text:
            raise RuntimeError("SynthesisAgent: Empty response from model")

        return raw_text.strip()
