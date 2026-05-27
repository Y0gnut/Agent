"""Research Agent three-layer architecture package."""

from agents.competitor_agent import CompetitorAgent
from agents.customer_agent import CustomerAgent
from agents.data_agent import DataAgent
from agents.industry_agent import IndustryAgent
from agents.aligner import EvidenceAligner
from agents.synthesis_agent import SynthesisAgent

__all__ = [
    "DataAgent",
    "IndustryAgent",
    "CompetitorAgent",
    "CustomerAgent",
    "EvidenceAligner",
    "SynthesisAgent",
]
