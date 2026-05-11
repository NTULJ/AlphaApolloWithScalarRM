"""Generate the 6 figures embedded in main.tex (Q1/Q2 prepended frames).

Run:
    uv run --no-sync python tools/make_slide_figs.py
Outputs under figs/:
    q1_per_problem.pdf
    q2_main_bars.pdf
    q2_heatmap.pdf
    case_pos_p4.pdf
    case_neg_p6.pdf
    rm_score_by_judge.pdf
"""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

QUANTBLUE = "#0C3470"
QUANTRED = "#B41428"
LINEGRAY = "#DCE1E6"
DARKGRAY = "#505050"
GREEN_OK = "#1F8A3F"

# Match the LaTeX template: Times New Roman serif for English, KaiTi for CJK.
# All figure labels below are English-only so CJK font is not required for
# matplotlib rendering; the .tex deck handles Chinese via XeLaTeX + KaiTi.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
    "font.size": 10,
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": DARKGRAY,
    "axes.labelcolor": DARKGRAY,
    "xtick.color": DARKGRAY,
    "ytick.color": DARKGRAY,
})


def _per_round(payload):
    rounds = {}
    for s in payload.get("step_outputs", []):
        r = s.get("evolving_round")
        if r is None:
            continue
        if s.get("role") == "policy" and "policy_answer_correct" in s:
            rounds.setdefault(r, {})["correct"] = bool(s["policy_answer_correct"])
            rounds[r]["ans"] = s.get("policy_answer", "") or ""
        elif s.get("role") == "verifier_aggregation":
            rounds.setdefault(r, {})["judge"] = s.get("majority_judgment")
            rounds[r]["rm"] = s.get("rm_score")
            rounds[r]["combined"] = s.get("combined_score")
    return rounds


def _load_problem(tag, problem_idx):
    pat = ROOT / f"outputs/aime24/{tag}/Qwen_Qwen2.5-7B-Instruct/test_0"
    for f in sorted(pat.glob(f"problem{problem_idx}_*.json")):
        return json.load(open(f))
    raise FileNotFoundError(f"problem{problem_idx} not in {pat}")


# =================================================================
# fig1: Q1 per-problem avg@32 bar
# =================================================================
def fig1_q1_per_problem():
    m = json.load(open(ROOT / "outputs/q1/seed0_k20_p0.95_temp0.6/tool/metrics.json"))
    avg = m["per_problem_avg"]
    passed = m["per_problem_pass"]
    n = len(avg)
    x = np.arange(n)

    fig, ax = plt.subplots(figsize=(8.2, 2.5))
    colors = [QUANTBLUE if p > 0 else LINEGRAY for p in passed]
    ax.bar(x, [a * 100 for a in avg], color=colors, edgecolor="white", linewidth=0.4)
    ax.set_xlabel("Problem index (AIME24)")
    ax.set_ylabel("avg@32 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in range(n)], fontsize=7)
    ax.set_ylim(0, 100)
    ax.axhline(11.25, color=QUANTRED, linewidth=1.0, linestyle="--", label=f"overall avg@32 = 11.25%")
    handles = [
        mpatches.Patch(color=QUANTBLUE, label="passed ≥1/32 (12 problems)"),
        mpatches.Patch(color=LINEGRAY, label="never passed (18 problems)"),
    ]
    ax.legend(handles=handles + [ax.lines[-1]], loc="upper right", frameon=False, fontsize=8)
    fig.tight_layout()
    out = FIGS / "q1_per_problem.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


# =================================================================
# fig2: Q2 main results grouped bars
# =================================================================
def fig2_q2_main_bars():
    setups = ["Baseline\n(7B direct, k=1)", "No-RM evolution\n(10 rounds)", "+RM evolution\n(10 rounds)"]
    last_acc = [6.67, 16.67, 23.33]
    any_acc = [6.67, 23.33, 30.00]  # baseline last == any (k=1)

    x = np.arange(len(setups))
    width = 0.36

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    b1 = ax.bar(x - width / 2, last_acc, width, label="Last-round acc", color=QUANTBLUE, edgecolor="white")
    b2 = ax.bar(x + width / 2, any_acc, width, label="Any-round acc (Pass@10)", color=QUANTRED, edgecolor="white")

    for bars, vals in [(b1, last_acc), (b2, any_acc)]:
        for rect, v in zip(bars, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.6, f"{v:.2f}%",
                    ha="center", va="bottom", fontsize=9, color=DARKGRAY)

    ax.set_xticks(x)
    ax.set_xticklabels(setups)
    ax.set_ylabel("Accuracy on AIME24 (%)")
    ax.set_ylim(0, 38)
    ax.legend(frameon=False, loc="upper left", fontsize=9)

    # Annotate the delta from no_rm -> rm
    ax.annotate("", xy=(2 - width / 2, 23.33), xytext=(1 - width / 2, 16.67),
                arrowprops=dict(arrowstyle="->", color=GREEN_OK, lw=1.2))
    ax.text(1.5 - width / 2, 21.5, "+6.66 pp", color=GREEN_OK, fontsize=9, ha="center")

    ax.annotate("", xy=(2 + width / 2, 30.0), xytext=(1 + width / 2, 23.33),
                arrowprops=dict(arrowstyle="->", color=GREEN_OK, lw=1.2))
    ax.text(1.5 + width / 2, 27.5, "+6.67 pp", color=GREEN_OK, fontsize=9, ha="center")

    fig.tight_layout()
    out = FIGS / "q2_main_bars.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


# =================================================================
# fig3: per-problem heatmap (2 rows × 30 columns)
# =================================================================
def fig3_q2_heatmap():
    rows = []
    with open(ROOT / "outputs/q2/case_study/summary.csv") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            rows.append(r)
    rows.sort(key=lambda r: int(r["problem_idx"]))

    n = len(rows)
    grid = np.zeros((2, n))
    for j, r in enumerate(rows):
        grid[0, j] = 1 if r["evo_no_rm_correct"] == "True" else 0
        grid[1, j] = 1 if r["evo_rm_correct"] == "True" else 0
    buckets = [r["bucket"] for r in rows]

    fig, ax = plt.subplots(figsize=(8.6, 1.8))

    # custom cells: green if correct, red if wrong
    for i in range(2):
        for j in range(n):
            color = GREEN_OK if grid[i, j] else "#D6D6D6"
            ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, facecolor=color, edgecolor="white", linewidth=0.6))

    # bottom bucket markers
    bucket_color = {"positive": GREEN_OK, "negative": QUANTRED, "no_change": LINEGRAY}
    for j, b in enumerate(buckets):
        ax.add_patch(plt.Rectangle((j, -0.18), 1, 0.14, facecolor=bucket_color[b],
                                   edgecolor="white", linewidth=0.4))

    ax.set_xlim(0, n)
    ax.set_ylim(-0.25, 2.05)
    ax.set_xticks(np.arange(n) + 0.5)
    ax.set_xticklabels([str(i) for i in range(n)], fontsize=7)
    ax.set_yticks([0.5, 1.5, -0.11])
    ax.set_yticklabels(["+ RM", "no RM", "bucket"], fontsize=9)
    ax.set_xlabel("Problem index (AIME24)")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(left=False, bottom=False)

    legend_handles = [
        mpatches.Patch(color=GREEN_OK, label="correct (Last)"),
        mpatches.Patch(color="#D6D6D6", label="wrong"),
        mpatches.Patch(color=QUANTRED, label="negative (RM hurt)"),
        mpatches.Patch(color=LINEGRAY, label="no_change"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.35),
              ncol=4, frameon=False, fontsize=8)

    fig.tight_layout()
    out = FIGS / "q2_heatmap.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


# =================================================================
# fig4 / fig5: case-study trajectories
# =================================================================
def _trajectory(rounds, num_rounds=10):
    correct = []
    rm = []
    for r in range(num_rounds):
        d = rounds.get(r, {})
        correct.append(1 if d.get("correct") else 0)
        rm.append(d.get("rm"))
    return correct, rm


def _draw_case(problem_idx, gold, title, fname):
    no_rm = _per_round(_load_problem("q2_evo_no_rm", problem_idx))
    rm = _per_round(_load_problem("q2_evo_rm", problem_idx))
    c_no, _ = _trajectory(no_rm)
    c_rm, rm_scores = _trajectory(rm)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 3.2), sharex=True,
                                   gridspec_kw={"height_ratios": [1.5, 1]})
    x = np.arange(10)

    ax1.step(x, c_no, where="mid", color=QUANTBLUE, marker="o", linewidth=1.6,
             label=f"no-RM evolution  (final={'correct' if c_no[-1] else 'wrong'})")
    ax1.step(x, c_rm, where="mid", color=QUANTRED, marker="s", linewidth=1.6,
             label=f"+RM evolution    (final={'correct' if c_rm[-1] else 'wrong'})")
    ax1.set_ylabel(f"answer = {gold}?")
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["wrong", "correct"])
    ax1.set_ylim(-0.2, 1.2)
    ax1.legend(loc="center right", frameon=False, fontsize=9)
    ax1.set_title(title, fontsize=11, color=QUANTBLUE, loc="left", pad=4)

    # bottom: rm scores
    valid = [(i, v) for i, v in enumerate(rm_scores) if v is not None]
    if valid:
        xs, ys = zip(*valid)
        ax2.plot(xs, ys, color=QUANTRED, marker="s", linewidth=1.4, label="ArmoRM rm_score")
    ax2.set_xlabel("evolving round")
    ax2.set_ylabel("rm_score")
    ax2.set_ylim(0, 0.5)
    ax2.set_xticks(x)
    ax2.legend(loc="upper right", frameon=False, fontsize=9)

    fig.tight_layout()
    out = FIGS / fname
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


def fig4_case_pos_p4():
    _draw_case(4, gold="110", title="Problem #4 (positive): RM rescues",
               fname="case_pos_p4.pdf")


def fig5_case_neg_p6():
    _draw_case(6, gold="721", title="Problem #6 (negative): RM mis-leads",
               fname="case_neg_p6.pdf")


# =================================================================
# fig6: rm_score distribution by majority_judgment
# =================================================================
def fig6_rm_by_judge():
    files = sorted((ROOT / "outputs/aime24/q2_evo_rm/Qwen_Qwen2.5-7B-Instruct/test_0").glob("*.json"))
    rm_j0, rm_j1 = [], []
    for f in files:
        j = json.load(open(f))
        for s in j.get("step_outputs", []):
            if s.get("role") == "verifier_aggregation" and s.get("rm_score") is not None:
                if s.get("majority_judgment") == 0:
                    rm_j0.append(s["rm_score"])
                elif s.get("majority_judgment") == 1:
                    rm_j1.append(s["rm_score"])

    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    bins = np.linspace(0.05, 0.5, 25)
    ax.hist(rm_j0, bins=bins, color=QUANTRED, alpha=0.55,
            label=f"LLM-judge = 0 (wrong)  n={len(rm_j0)},  range [{min(rm_j0):.3f}, {max(rm_j0):.3f}]")
    ax.hist(rm_j1, bins=bins, color=QUANTBLUE, alpha=0.55,
            label=f"LLM-judge = 1 (right)  n={len(rm_j1)},  range [{min(rm_j1):.3f}, {max(rm_j1):.3f}]")
    ax.set_xlabel("ArmoRM rm_score")
    ax.set_ylabel("count")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("rm_score does not separate correct from wrong  →  signal is OOD",
                 fontsize=10, color=QUANTBLUE, loc="left", pad=4)
    fig.tight_layout()
    out = FIGS / "rm_score_by_judge.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


if __name__ == "__main__":
    print("=> generating figures into", FIGS)
    fig1_q1_per_problem()
    fig2_q2_main_bars()
    fig3_q2_heatmap()
    fig4_case_pos_p4()
    fig5_case_neg_p6()
    fig6_rm_by_judge()
    print("=> all done")
