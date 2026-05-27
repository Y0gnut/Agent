"""Core research agent powered by Google Gemini API."""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any, Dict, List, Sequence

from dotenv import load_dotenv
from openai import OpenAI

from prompts import BASE_SYSTEM_INSTRUCTION, get_research_framework


OUTPUT_SCHEMA_HINT = {
    "research_topic": "研究主题",
    "summary": "三句话核心结论",
    "findings": [
        {
            "point": "关键发现",
            "evidence": "支撑证据",
            "source": "来源",
            "date": "时间",
            "confidence": "high/medium/low",
        }
    ],
    "uncertainties": ["待验证的问题1", "待验证的问题2"],
    "generated_ratio": "0-100%，表示有多少内容是AI推测而非真实数据",
}


class ResearchAgent:
    """Research agent that returns structured JSON outputs."""

    def __init__(self, model_name: str = "llama-3.3-70b-versatile") -> None:
        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY not found. Please set it in .env or environment.")

        self.client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
        self.model_name = model_name

    def _build_system_instruction(self, research_type: str) -> str:
        framework = get_research_framework(research_type)
        return (
            f"{BASE_SYSTEM_INSTRUCTION}\n\n"
            f"{framework}\n\n"
            "你必须严格输出 JSON，不要输出 markdown 代码块，不要输出额外解释。"
        )

    @staticmethod
    def _build_user_prompt(topic: str) -> str:
        return (
            "请围绕以下研究问题执行搜索并返回结构化结果：\n"
            f"研究问题：{topic}\n\n"
            "输出要求：\n"
            "1) 必须返回一个合法 JSON 对象\n"
            "2) JSON 字段必须与下面结构完全一致（字段名一致）\n"
            f"{json.dumps(OUTPUT_SCHEMA_HINT, ensure_ascii=False, indent=2)}\n"
            "3) findings 中的数字类信息必须提供来源与日期\n"
            "4) 若某条是常识推断，必须在 point 或 evidence 内标注 [推测]\n"
            "5) generated_ratio 为 0-100% 的字符串，例如 '25%'"
        )

    @staticmethod
    def _extract_json(raw_text: str) -> Dict[str, Any]:
        cleaned = (raw_text or "").strip()
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if not match:
                raise ValueError(f"Model response is not valid JSON: {raw_text}")
            return json.loads(match.group(0))

    @staticmethod
    def _normalize_output(data: Dict[str, Any], topic: str) -> Dict[str, Any]:
        normalized = {
            "research_topic": data.get("research_topic") or topic,
            "summary": data.get("summary") or "",
            "findings": data.get("findings") if isinstance(data.get("findings"), list) else [],
            "uncertainties": data.get("uncertainties") if isinstance(data.get("uncertainties"), list) else [],
            "generated_ratio": data.get("generated_ratio") or "unknown",
        }

        fixed_findings: List[Dict[str, Any]] = []
        for item in normalized["findings"]:
            if not isinstance(item, dict):
                continue
            fixed_findings.append(
                {
                    "point": item.get("point", ""),
                    "evidence": item.get("evidence", ""),
                    "source": item.get("source", ""),
                    "date": item.get("date", ""),
                    "confidence": item.get("confidence", "medium"),
                }
            )

        normalized["findings"] = fixed_findings
        return normalized

    def research(self, topic: str, research_type: str) -> Dict[str, Any]:
        """Run one research task and return structured JSON output."""
        system_instruction = self._build_system_instruction(research_type)
        user_prompt = self._build_user_prompt(topic)

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
            )
        except Exception as exc:  # noqa: BLE001
            error_text = str(exc)
            if "Quota exceeded" in error_text or "429" in error_text or "rate limit" in error_text.lower():
                raise RuntimeError(
                    "Groq API 配额或速率限制不足。请稍候后重试或检查 API 配额。"
                ) from exc
            if "not found" in error_text.lower() or "404" in error_text or "unknown model" in error_text.lower():
                raise RuntimeError(
                    f"当前模型不可用：{self.model_name}。请尝试 llama-3.3-70b-versatile 或其他可用 Groq 模型。"
                ) from exc
            raise

        raw_text = response.choices[0].message.content if response.choices else ""
        if not raw_text:
            raise RuntimeError("Groq returned empty response.")

        parsed = self._extract_json(raw_text)
        return self._normalize_output(parsed, topic=topic)

    async def batch_research(self, topics_list: Sequence[Dict[str, str]]) -> List[Dict[str, Any]]:
        """Run multiple research tasks concurrently with max 3 workers.

        topics_list item format:
        {
          "topic": "xxx",
          "research_type": "industry|competitor|customer"
        }
        """

        semaphore = asyncio.Semaphore(3)

        async def _run_one(task: Dict[str, str]) -> Dict[str, Any]:
            topic = (task or {}).get("topic", "").strip()
            r_type = (task or {}).get("research_type", "").strip()
            if not topic or not r_type:
                return {
                    "research_topic": topic or "",
                    "summary": "",
                    "findings": [],
                    "uncertainties": ["Invalid task: missing topic or research_type"],
                    "generated_ratio": "unknown",
                }

            async with semaphore:
                try:
                    return await asyncio.to_thread(self.research, topic, r_type)
                except Exception as exc:  # noqa: BLE001
                    return {
                        "research_topic": topic,
                        "summary": "",
                        "findings": [],
                        "uncertainties": [f"Research failed: {exc}"],
                        "generated_ratio": "unknown",
                    }

        tasks = [_run_one(item) for item in topics_list]
        return await asyncio.gather(*tasks)
