"""
Offline evaluate generated results using the Qwen2.5-Math reward function.

Reads JSON/JSONL/parquet output from main_generation.py, recomputes rewards
from the ``history`` field (by default), and reports avg@k and pass@k.

Mirrors the logic of ``alphaapollo/core/generation/verl/trainer/main_eval.py``
but uses argparse instead of Hydra and supports JSON/JSONL input.
"""

import argparse
import json
import sys
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure alphaapollo is importable when running from project root
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import numpy as np
import pandas as pd

from alphaapollo.core.environments.informal_math_training.utils.qwen_math import (
    compute_score,
)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def read_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    # standard JSON array
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            return [obj]
    except json.JSONDecodeError:
        pass

    # JSONL
    records: List[Dict[str, Any]] = []
    ok = True
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            ok = False
            break

    if ok and records:
        return records

    # concatenated JSON objects
    decoder = json.JSONDecoder()
    idx = 0
    n = len(text)
    while idx < n:
        while idx < n and text[idx].isspace():
            idx += 1
        if idx >= n:
            break
        obj, end = decoder.raw_decode(text, idx)
        if isinstance(obj, list):
            records.extend(obj)
        elif isinstance(obj, dict):
            records.append(obj)
        else:
            raise TypeError(f"Unsupported JSON type: {type(obj)}")
        idx = end

    return records


def load_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.suffix in {".json", ".jsonl"}:
        return read_json_or_jsonl(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path).to_dict(orient="records")
    raise ValueError(f"Unsupported input suffix: {path.suffix}")


# ---------------------------------------------------------------------------
# Ground-truth extraction
# ---------------------------------------------------------------------------

def _get_ground_truth(record: Dict[str, Any]) -> Optional[str]:
    """Extract ground truth from various possible field locations."""
    # reward_model.ground_truth  (verl-style parquet)
    rm = record.get("reward_model")
    if isinstance(rm, dict) and "ground_truth" in rm:
        return str(rm["ground_truth"])

    # env_kwargs.ground_truth  (generation JSON)
    env = record.get("env_kwargs")
    if isinstance(env, dict) and "ground_truth" in env:
        return str(env["ground_truth"])

    # extra_info.ground_truth
    extra = record.get("extra_info")
    if isinstance(extra, dict) and "ground_truth" in extra:
        return str(extra["ground_truth"])

    # top-level
    if "ground_truth" in record:
        return str(record["ground_truth"])

    return None


# ---------------------------------------------------------------------------
# Reward computation
# ---------------------------------------------------------------------------

def _flatten_reward(x: Any) -> float:
    if x is None:
        return 0.0
    if isinstance(x, (int, float, np.number)):
        return float(x)
    if isinstance(x, np.ndarray):
        return _flatten_reward(x.tolist())
    if isinstance(x, list):
        return sum(_flatten_reward(v) for v in x)
    return 0.0


def compute_rewards_from_history(
    records: List[Dict[str, Any]],
) -> List[List[float]]:
    """Recompute per-sample rewards from the ``history`` field.

    Data shape (one record = one question):
        record["history"]               # List of N rollout samples
        record["history"][i]            # List of turns for sample i
        record["history"][i][j]         # str, the full prompt+response of turn j

    Each sample's turns are concatenated into a single solution string,
    matching what env._get_reward does with text_actions.
    """
    per_problem: List[List[float]] = []

    for idx, record in enumerate(records):
        ground_truth = _get_ground_truth(record)
        if ground_truth is None:
            raise KeyError(
                f"Record {idx} has no ground_truth. Keys: {list(record.keys())}"
            )

        history = record.get("history")
        if history is None:
            raise KeyError(
                f"Record {idx} has no 'history' field. "
                f"Keys: {list(record.keys())}"
            )

        sample_scores: List[float] = []
        for sample in history:
            # Concatenate turns of this one rollout sample
            if isinstance(sample, list):
                solution_str = "".join(str(turn) for turn in sample)
            else:
                solution_str = str(sample)
            score = compute_score(solution_str, ground_truth)
            sample_scores.append(score)

        per_problem.append(sample_scores)

    return per_problem


# def read_rewards_from_field(
#     records: List[Dict[str, Any]],
# ) -> List[List[float]]:
#     """Read pre-computed rewards from the ``rewards`` field."""
#     per_problem: List[List[float]] = []

#     for idx, record in enumerate(records):
#         rewards = record.get("rewards")
#         if rewards is None:
#             raise KeyError(
#                 f"Record {idx} has no 'rewards' field. Keys: {list(record.keys())}"
#             )

#         sample_rewards: List[float] = []
#         for r in rewards:
#             total = _flatten_reward(r)
#             sample_rewards.append(1.0 if total > 0 else 0.0)

#         per_problem.append(sample_rewards)

#     return per_problem


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    per_problem_rewards: List[List[float]],
    k: int,
    strict_k: bool,
) -> Dict[str, Any]:
    """Compute avg@k and pass@k from a (n_questions, n_samples) reward array."""
    reward_arr = np.array(per_problem_rewards, dtype=float)
    correct_arr = (reward_arr > 0).astype(float)

    if strict_k:
        for i, row in enumerate(correct_arr):
            if len(row) < k:
                raise ValueError(
                    f"Problem {i} has {len(row)} samples, "
                    f"fewer than k={k}. Use strict_k=False to skip."
                )

    top_k_correct = correct_arr[:, :k]

    avg_at_k = float(np.mean(top_k_correct))
    pass_at_k = float(np.mean(np.any(top_k_correct, axis=1)))

    per_problem_pass = np.any(top_k_correct, axis=1).astype(float)
    per_problem_avg = np.mean(top_k_correct, axis=1)

    return {
        "k": k,
        "strict_k": strict_k,
        "num_questions": int(correct_arr.shape[0]),
        "total_samples": int(top_k_correct.size),

        "avg@k": avg_at_k,
        "pass@k": pass_at_k,

        "avg@k_percent": avg_at_k * 100.0,
        "pass@k_percent": pass_at_k * 100.0,

        f"avg@{k}": avg_at_k,
        f"pass@{k}": pass_at_k,

        f"avg@{k}_percent": avg_at_k * 100.0,
        f"pass@{k}_percent": pass_at_k * 100.0,

        "num_correct_samples": int(np.sum(top_k_correct)),
        "num_passed_questions": int(np.sum(per_problem_pass)),

        "per_problem_avg": per_problem_avg.tolist(),
        "per_problem_pass": per_problem_pass.tolist(),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def str2bool(x: str) -> bool:
    return str(x).lower() in {"true", "1", "yes", "y"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate generated results (avg@k, pass@k)."
    )
    parser.add_argument("--input", required=True, help="Path to JSON/JSONL/parquet")
    parser.add_argument("--output-dir", required=True, help="Directory for metrics.json")
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--strict-k", type=str, default="true")
    # parser.add_argument(
    #     "--use-cached-rewards",
    #     type=str,
    #     default="false",
    #     help="If true, read pre-computed rewards from the 'rewards' field "
    #          "instead of recomputing from 'history'.",
    # )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    strict_k = str2bool(args.strict_k)
    # use_cached = str2bool(args.use_cached_rewards)

    records = load_records(input_path)
    print(f"Loaded {len(records)} records from {input_path}")
    per_problem_rewards = compute_rewards_from_history(records)
    # if use_cached:
    #     per_problem_rewards = read_rewards_from_field(records)
    #     print("Using cached rewards from 'rewards' field")
    # else:
    #     per_problem_rewards = compute_rewards_from_history(records)
    #     print("Recomputed rewards from 'history' field using qwen_math.compute_score")

    report = compute_metrics(per_problem_rewards, k=args.k, strict_k=strict_k)

    # Persist
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Human-readable summary
    k = args.k
    print(f"\n{'='*60}")
    print(f"  avg@{k}:  {report[f'avg@{k}_percent']:.2f}%")
    print(f"  pass@{k}: {report[f'pass@{k}_percent']:.2f}%")
    print(f"  questions: {report['num_questions']}  "
          f"correct: {report['num_correct_samples']}  "
          f"passed: {report['num_passed_questions']}")
    print(f"{'='*60}")
    print(f"metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
