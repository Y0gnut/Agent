"""Main entry point for three-layer research agent system."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, Dict

from agents import (
    CompetitorAgent,
    CustomerAgent,
    DataAgent,
    EvidenceAligner,
    IndustryAgent,
    SynthesisAgent,
)


async def run_layer2_concurrent(
    topic: str, raw_data: Dict[str, Any]
) -> tuple[str, str, str]:
    """Run Layer 2 agents with rate-limit-aware serialization."""
    industry_agent = IndustryAgent()
    competitor_agent = CompetitorAgent()
    customer_agent = CustomerAgent()

    industry_result = await asyncio.to_thread(
        _run_agent_with_retry, "IndustryAgent", industry_agent.analyze, topic, raw_data
    )
    competitor_result = await asyncio.to_thread(
        _run_agent_with_retry,
        "CompetitorAgent",
        competitor_agent.analyze,
        topic,
        raw_data,
    )
    customer_result = await asyncio.to_thread(
        _run_agent_with_retry, "CustomerAgent", customer_agent.analyze, topic, raw_data
    )

    return industry_result, competitor_result, customer_result


def _extract_retry_seconds(error_text: str) -> int:
    match = re.search(r"try again in ([0-9]+(?:\.[0-9]+)?)s", error_text)
    if match:
        return max(1, int(float(match.group(1)) + 1))
    return 20


def _run_agent_with_retry(agent_name: str, analyze_fn, topic: str, raw_data: Dict[str, Any]) -> str:
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            return analyze_fn(topic, raw_data)
        except Exception as exc:  # noqa: BLE001
            error_text = str(exc)
            if "rate limit" in error_text.lower() or "429" in error_text:
                wait_seconds = _extract_retry_seconds(error_text)
                print(
                    f"   ⚠ {agent_name} hit rate limit on attempt {attempt}/{max_attempts}; "
                    f"waiting {wait_seconds}s before retrying..."
                )
                time.sleep(wait_seconds)
                continue
            raise

    raise RuntimeError(f"{agent_name} failed after {max_attempts} attempts due to rate limits")


def orchestrate(topic: str) -> Dict[str, Any]:
    """Orchestrate three-layer research pipeline.
    
    Layer 1: DataAgent collects raw data
    Layer 2: IndustryAgent, CompetitorAgent, CustomerAgent analyze concurrently
    Layer 3: EvidenceAligner (rules) + SynthesisAgent (LLM) produce final report
    """
    print(f"📊 Research Topic: {topic}")
    print("\n" + "=" * 60)

    # Layer 1: Collect data
    print("\n🔍 Layer 1: DataAgent - Collecting raw data...")
    data_agent = DataAgent()
    raw_data = data_agent.collect(topic)
    print(
        f"   ✓ Collected {raw_data.get('total_count', 0)} data points "
        f"({raw_data.get('generated_ratio', '?')} speculative)"
    )

    # Layer 2: Analyze with three agents concurrently
    print("\n🎯 Layer 2: Three Agents - Running industry, competitor, customer analysis...")
    industry_report, competitor_report, customer_report = asyncio.run(
        run_layer2_concurrent(topic, raw_data)
    )
    print("   ✓ IndustryAgent analysis complete")
    print("   ✓ CompetitorAgent analysis complete")
    print("   ✓ CustomerAgent analysis complete")

    # Layer 3a: Evidence alignment (rules)
    print("\n🔗 Layer 3a: EvidenceAligner - Deduplicating and analyzing coverage...")
    aligner_result = EvidenceAligner.align(
        industry_report, competitor_report, customer_report, raw_data
    )
    print(f"   ✓ Evidence coverage: {aligner_result['coverage_assessment']}")
    print(f"   ✓ Data gaps identified: {aligner_result['gaps_count']} issues")

    # Layer 3b: Synthesis (LLM)
    print("\n🎁 Layer 3b: SynthesisAgent - Generating final report...")
    synthesis_agent = SynthesisAgent()
    final_report = synthesis_agent.synthesize(
        topic, industry_report, competitor_report, customer_report, aligner_result
    )
    print("   ✓ Final report generated")

    print("\n" + "=" * 60)

    # Compile final output
    return {
        "topic": topic,
        "layer1_raw_data": raw_data,
        "layer2": {
            "industry": industry_report,
            "competitor": competitor_report,
            "customer": customer_report,
        },
        "layer3": {
            "alignment": {
                "report_lengths": aligner_result["report_lengths"],
                "text_coverage": aligner_result["text_coverage"],
                "data_gaps": aligner_result["data_gaps"],
                "coverage_assessment": aligner_result["coverage_assessment"],
            },
            "final_report": final_report,
        },
    }


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Three-layer research agent system"
    )
    parser.add_argument("--topic", type=str, help="Research topic")
    parser.add_argument(
        "--output", type=str, help="Output JSON file path (optional)"
    )
    args = parser.parse_args()

    # Interactive io port if no topic provided
    topic = args.topic
    if not topic:
        print("=" * 60)
        print("🔬 Three-Layer Research Agent System")
        print("=" * 60)
        topic = input("\n请输入研究主题: ").strip()
        if not topic:
            print("❌ Topic cannot be empty")
            return

    try:
        result = orchestrate(topic)
        
        # Print final report
        if result.get("layer3", {}).get("final_report"):
            print("\n📄 FINAL RESEARCH REPORT:")
            print(result["layer3"]["final_report"])
        
        # Save to file if specified
        output_file = args.output
        if not output_file:
            output_file = input("\n是否保存完整结果？输入文件路径（留空跳过）: ").strip()
        
        if output_file:
            Path(output_file).write_text(
                json.dumps(result, ensure_ascii=False, indent=2)
            )
            print(f"\n✅ Full result saved to: {output_file}")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise


if __name__ == "__main__":
    main()
