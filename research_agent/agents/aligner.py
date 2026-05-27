"""Layer 3: Evidence Aligner - Text length and gap inspection."""

from __future__ import annotations

from typing import Any, Dict, List


class EvidenceAligner:
    """Rule engine for lightweight report alignment and coverage inspection."""

    @staticmethod
    def align(
        industry_report: str,
        competitor_report: str,
        customer_report: str,
        raw_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Align text reports using length and simple gap inspection."""
        industry_report = industry_report or ""
        competitor_report = competitor_report or ""
        customer_report = customer_report or ""

        reports = {
            "industry": industry_report,
            "competitor": competitor_report,
            "customer": customer_report,
        }

        report_lengths = {
            name: {
                "characters": len(text),
                "estimated_words": len(text.split()),
                "estimated_paragraphs": len([p for p in text.splitlines() if p.strip()]),
            }
            for name, text in reports.items()
        }

        gap_markers = ["数据不足", "待验证", "不确定", "常识推断", "缺口", "推测"]
        detected_gaps: List[str] = []
        for name, text in reports.items():
            for marker in gap_markers:
                if marker in text:
                    detected_gaps.append(f"{name}报告包含提示词：{marker}")

        combined_length = sum(item["characters"] for item in report_lengths.values())
        if combined_length < 6000:
            detected_gaps.append("三份专项报告总字数偏少，叙述深度可能不足")
        if report_lengths["industry"]["characters"] < 1500:
            detected_gaps.append("行业报告未达到建议篇幅")
        if report_lengths["competitor"]["characters"] < 1500:
            detected_gaps.append("竞对报告未达到建议篇幅")
        if report_lengths["customer"]["characters"] < 1500:
            detected_gaps.append("客户报告未达到建议篇幅")

        if raw_data.get("raw_data"):
            raw_count = len(raw_data["raw_data"])
        else:
            raw_count = 0

        return {
            "report_lengths": report_lengths,
            "text_coverage": {
                "combined_characters": combined_length,
                "raw_data_count": raw_count,
                "report_count": len(reports),
            },
            "data_gaps": list(dict.fromkeys(detected_gaps)),
            "gaps_count": len(dict.fromkeys(detected_gaps)),
            "coverage_assessment": EvidenceAligner.assess_coverage(detected_gaps),
        }

    @staticmethod
    def assess_coverage(data_gaps: List[str], total_topics: int = 3) -> str:
        """Assess data coverage quality based on detected gaps."""
        gap_count = len(data_gaps)
        if gap_count == 0:
            return "充分"
        elif gap_count <= 2:
            return "一般"
        else:
            return "不足"
