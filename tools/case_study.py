"""
Compare evo_no_rm vs evo_rm runs on AIME24 and surface representative cases.

Reads per-problem outputs produced by AlphaApollo's evolving loop:
  outputs/<dataset>/<tag>/<model>/test_<i>/problem*_output.json

Emits, under --out-dir:
  summary.csv           # one row per problem, both runs side by side
  positive.md           # PRM-corrected: no_rm WRONG, rm CORRECT
  negative.md           # PRM-misled : no_rm CORRECT, rm WRONG
  no_change.md          # both correct or both wrong

Each problem JSON has:
  problem_index, question, ground_truth
  step_outputs[*]:
    role: policy | verifier | verifier_aggregation
    evolving_round, step
    For policy steps:        policy_answer, policy_answer_correct
    For verifier_aggregation: majority_judgment, judgment_counts,
                              representative_report, rm_score (if RM run),
                              combined_score (if RM run)
  summary.success_rate
"""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def load_problem_files(root: Path) -> Dict[int, Dict[str, Any]]:
    """Walk a run output dir and return {problem_index: payload}."""
    if not root.exists():
        raise FileNotFoundError(f"Output root not found: {root}")
    files = sorted(root.rglob("problem*_output.json"))
    out: Dict[int, Dict[str, Any]] = {}
    for f in files:
        try:
            with f.open("r", encoding="utf-8") as fp:
                payload = json.load(fp)
        except Exception as e:
            print(f"[warn] skip unreadable {f}: {e}")
            continue
        idx = payload.get("problem_index")
        if idx is None:
            m = re.search(r"problem(\d+)_", f.name)
            if not m:
                continue
            idx = int(m.group(1))
        out[int(idx)] = payload
    return out


def final_correctness(payload: Dict[str, Any]) -> Optional[bool]:
    """Take the last policy step's correctness flag; fall back to None."""
    last_correct = None
    for step in payload.get("step_outputs", []) or []:
        if step.get("role") == "policy" and "policy_answer_correct" in step:
            last_correct = step.get("policy_answer_correct")
    if last_correct is not None:
        return bool(last_correct)
    sr = payload.get("summary", {}).get("success_rate")
    if sr is None:
        return None
    return float(sr) > 0.0


def extract_round_table(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Per-round (policy_answer_correct, majority_judgment, rm_score, combined_score)."""
    rounds: Dict[int, Dict[str, Any]] = {}
    for step in payload.get("step_outputs", []) or []:
        r = step.get("evolving_round")
        if r is None:
            continue
        slot = rounds.setdefault(int(r), {})
        if step.get("role") == "policy":
            if "policy_answer_correct" in step:
                slot["policy_correct"] = step.get("policy_answer_correct")
            if "policy_answer" in step:
                slot["policy_answer"] = step.get("policy_answer")
        elif step.get("role") == "verifier_aggregation":
            slot["majority_judgment"] = step.get("majority_judgment")
            slot["judgment_counts"] = step.get("judgment_counts")
            slot["rm_score"] = step.get("rm_score")
            slot["combined_score"] = step.get("combined_score")
    return [dict(round=k, **rounds[k]) for k in sorted(rounds.keys())]


def render_case_md(
    problem_idx: int,
    no_rm_payload: Dict[str, Any],
    rm_payload: Dict[str, Any],
) -> str:
    q = no_rm_payload.get("question") or rm_payload.get("question") or ""
    gold = no_rm_payload.get("ground_truth") or rm_payload.get("ground_truth") or ""
    no_rm_rounds = extract_round_table(no_rm_payload)
    rm_rounds = extract_round_table(rm_payload)

    def fmt_round(r: Dict[str, Any]) -> str:
        ans = (r.get("policy_answer") or "").strip().replace("\n", " ")
        if len(ans) > 120:
            ans = ans[:117] + "..."
        return (
            f"  - round={r.get('round')} "
            f"policy_correct={r.get('policy_correct')} "
            f"judge={r.get('majority_judgment')} "
            f"rm={r.get('rm_score')} "
            f"combined={r.get('combined_score')} "
            f"answer=`{ans}`"
        )

    parts = [
        f"## Problem #{problem_idx}",
        "",
        f"**Question**: {q}",
        "",
        f"**Gold**: `{gold}`",
        "",
        "### evo_no_rm rounds",
        *(fmt_round(r) for r in no_rm_rounds),
        "",
        "### evo_rm rounds",
        *(fmt_round(r) for r in rm_rounds),
        "",
        "---",
        "",
    ]
    return "\n".join(parts)


def classify(no_rm_correct: Optional[bool], rm_correct: Optional[bool]) -> str:
    if no_rm_correct is None or rm_correct is None:
        return "unknown"
    if (not no_rm_correct) and rm_correct:
        return "positive"  # PRM corrected
    if no_rm_correct and (not rm_correct):
        return "negative"  # PRM misled
    return "no_change"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--no-rm-dir", required=True, help="Run output dir for evo_no_rm")
    p.add_argument("--rm-dir", required=True, help="Run output dir for evo_rm")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-per-bucket", type=int, default=5)
    args = p.parse_args()

    no_rm = load_problem_files(Path(args.no_rm_dir))
    rm = load_problem_files(Path(args.rm_dir))
    common = sorted(set(no_rm.keys()) & set(rm.keys()))
    print(f"[case-study] no_rm={len(no_rm)} rm={len(rm)} common={len(common)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    buckets: Dict[str, List[Tuple[int, Dict, Dict]]] = {
        "positive": [], "negative": [], "no_change": [], "unknown": [],
    }

    summary_rows = []
    for idx in common:
        a, b = no_rm[idx], rm[idx]
        ac, bc = final_correctness(a), final_correctness(b)
        bucket = classify(ac, bc)
        buckets[bucket].append((idx, a, b))
        summary_rows.append({
            "problem_idx": idx,
            "evo_no_rm_correct": ac,
            "evo_rm_correct": bc,
            "bucket": bucket,
        })

    # summary.csv
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["problem_idx", "evo_no_rm_correct", "evo_rm_correct", "bucket"])
        w.writeheader()
        for row in summary_rows:
            w.writerow(row)

    counts = {k: len(v) for k, v in buckets.items()}
    print(f"[case-study] bucket counts: {counts}")

    for bucket in ("positive", "negative", "no_change"):
        items = buckets[bucket][: args.max_per_bucket]
        body = [f"# Bucket: {bucket} ({len(buckets[bucket])} total, showing {len(items)})", ""]
        for idx, a, b in items:
            body.append(render_case_md(idx, a, b))
        (out_dir / f"{bucket}.md").write_text("\n".join(body), encoding="utf-8")

    print(f"[case-study] wrote summary + {len(buckets)} bucket files to {out_dir}")


if __name__ == "__main__":
    main()
