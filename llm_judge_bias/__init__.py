"""Test LLM judges for bias before trusting their scores."""

from llm_judge_bias.judges import (
    Item,
    PairwiseFromScores,
    PairwiseJudge,
    PointwiseJudge,
    Score,
    Verdict,
    get_judge,
    register_judge,
)
from llm_judge_bias.judges.simulated import SimulatedJudge

__version__ = "0.1.0"

__all__ = [
    "Item",
    "PairwiseFromScores",
    "PairwiseJudge",
    "PointwiseJudge",
    "Score",
    "SimulatedJudge",
    "Verdict",
    "get_judge",
    "register_judge",
]
