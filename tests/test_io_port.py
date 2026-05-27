from __future__ import annotations

import sys
import unittest
from pathlib import Path

# Make research_agent importable when running from workspace root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "research_agent"))

from io_port import run_io_port  # noqa: E402


class FakeAgent:
    def research(self, topic: str, research_type: str):
        return {
            "research_topic": topic,
            "summary": f"mock summary for {research_type}",
            "findings": [],
            "uncertainties": [],
            "generated_ratio": "0%",
        }


class TestIoPort(unittest.TestCase):
    def test_run_io_port_returns_expected_payload(self):
        payload = run_io_port(
            user_input="中国 SaaS 市场进入策略",
            research_type="industry",
            agent=FakeAgent(),
        )

        self.assertEqual(payload["input"]["topic"], "中国 SaaS 市场进入策略")
        self.assertEqual(payload["input"]["research_type"], "industry")
        self.assertEqual(payload["output"]["research_topic"], "中国 SaaS 市场进入策略")
        self.assertEqual(payload["output"]["generated_ratio"], "0%")

    def test_run_io_port_rejects_empty_input(self):
        with self.assertRaises(ValueError):
            run_io_port(user_input="  ", research_type="industry", agent=FakeAgent())


if __name__ == "__main__":
    unittest.main()
