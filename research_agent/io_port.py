"""Input/output port for receiving user input and returning research output."""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol


class ResearchCallable(Protocol):
    """Protocol for dependency injection in tests or alternative agents."""

    def research(self, topic: str, research_type: str) -> Dict[str, Any]:
        ...


def run_io_port(
    user_input: str,
    research_type: str = "industry",
    agent: Optional[ResearchCallable] = None,
) -> Dict[str, Any]:
    """Accept user input and return structured output.

    Returns:
    {
      "input": {"topic": str, "research_type": str},
      "output": { ...research json... }
    }
    """
    topic = (user_input or "").strip()
    if not topic:
        raise ValueError("user_input cannot be empty")

    r_type = (research_type or "").strip().lower()
    if r_type not in {"industry", "competitor", "customer"}:
        raise ValueError("research_type must be one of: industry, competitor, customer")

    runtime_agent = agent
    if runtime_agent is None:
        from agent import ResearchAgent

        runtime_agent = ResearchAgent()
    result = runtime_agent.research(topic, r_type)

    return {
        "input": {
            "topic": topic,
            "research_type": r_type,
        },
        "output": result,
    }
