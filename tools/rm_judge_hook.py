"""
Combine LLM-as-judge majority vote with a scalar RM score into a single
[0, 1] value to be written into NDimensionalMemory by the evolving loop.

The evolving loop produces, per round:
  - llm_judge: 0/1 from the verifier majority vote.
  - rm_score : raw scalar from ArmoRM-style RM (unbounded real).

Per-round there is only one policy_solution, so cross-candidate min-max
normalization is not applicable. We squash the RM scalar via sigmoid and
linearly combine it with the LLM judgment.
"""

import math
from typing import Optional


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


import math


def normalize_rm_score(rm_score: float) -> float:
    """
    ArmoRM output.score is already a preference score in [0, 1] in the
    official inference path. Keep it as-is, only guard numerical edge cases.
    """
    score = float(rm_score)

    if not math.isfinite(score):
        return 0.0

    return max(0.0, min(1.0, score))


def combine_score(
    llm_judge: float,
    rm_score: Optional[float],
    weight: float = 0.3,
) -> float:
    """Weighted combination written into solution_memory.

    Args:
        llm_judge: 0 or 1 from majority-voted verifier.
        rm_score : raw scalar RM output, or None if RM is disabled.
        weight   : RM weight in [0, 1]. Default 0.3 -> judge 0.7 / rm 0.3.

    Returns:
        Final score in [0, 1]. When rm_score is None, returns llm_judge.
    """
    judge = float(llm_judge)
    if rm_score is None:
        return judge
    w = max(0.0, min(1.0, float(weight)))
    return (1.0 - w) * judge + w * normalize_rm_score(rm_score)
