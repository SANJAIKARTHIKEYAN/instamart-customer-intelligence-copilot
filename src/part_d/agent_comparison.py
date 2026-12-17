
"""Part D — ReAct vs Plan-and-Execute comparison."""

from pathlib import Path
import json

import pandas as pd
from src.part_d.react_agent import TOKEN_LIMIT


ROOT = Path(__file__).resolve().parents[2]

AGENT_RUNS_FILE = ROOT / "outputs" / "agent_runs.jsonl"
OUTPUT_DIR = ROOT / "outputs" / "part_d"

REPORT_FILE = OUTPUT_DIR / "agent_comparison.txt"


def load_react_runs():
    """Load actual ReAct benchmark results."""

    if not AGENT_RUNS_FILE.exists():
        raise FileNotFoundError(
            "Agent run log not found. Run Task 6 first."
        )

    records = []

    with AGENT_RUNS_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    if not records:
        raise ValueError("Agent run log is empty.")

    return pd.DataFrame(records)


def calculate_react_metrics(results):
    """Calculate metrics from actual ReAct executions."""

    return {
        "scenarios": len(results),
        "calls": results.set_index("scenario_id")["llm_calls"].to_dict(),
        "total_llm_calls": int(results["llm_calls"].sum()),
        "total_tokens": int(results["tokens_used"].sum()),
        "average_llm_calls": round(
            results["llm_calls"].mean(), 2
        ),
        "average_tokens": round(
            results["tokens_used"].mean(), 2
        ),
    }


def build_comparison(metrics):
    """Build a concise architecture comparison."""

    report = f"""
REACT VS PLAN-AND-EXECUTE COMPARISON
===================================

1. REACT APPROACH

ReAct chooses one action per observation. S1 needed {metrics['calls']['S1']} calls,
S5 needed {metrics['calls']['S5']} and S6 needed {metrics['calls']['S6']}. Repeating the conversation
and retrieved passages increases token usage with each call.

Actual benchmark results:
- Scenarios: {metrics['scenarios']}
- Total model calls: {metrics['total_llm_calls']}
- Total tokens: {metrics['total_tokens']}
- Average model calls: {metrics['average_llm_calls']}
- Average tokens: {metrics['average_tokens']}

2. PLAN-AND-EXECUTE APPROACH

Plan-and-Execute requests the complete tool sequence once and
replans on error. A predictable refund could use a single planning
call and avoid sending the same context repeatedly. A missing
order requires a conditional stop or another planning call.

No Plan-and-Execute benchmark was implemented in this project,
so comparative token and call savings are not claimed.

3. UNEXPECTED OBSERVATIONS

The missing order in S6 returned NOT_FOUND, allowing the agent
to stop without attempting a refund.

The cancelled order in S5 was denied because only completed
orders qualify for refunds.

These observations demonstrate why the agent must inspect
actual tool results rather than blindly follow a fixed plan.

4. SELECTED APPROACH

ReAct is selected for this project because refund decisions
depend on live tool observations, including order status,
delivery time, policy retrieval and refund calculations.
Its step-by-step approach supports safe decisions and human
handoff when unexpected conditions occur.

Plan-and-Execute may be more efficient for predictable workflows,
but ReAct provides better flexibility for this support scenario.
""".strip()

    return report


def main():

    print("\n========== PART D TASK 9 ==========")

    results = load_react_runs()

    metrics = calculate_react_metrics(results)

    if not results["tokens_used"].between(1, TOKEN_LIMIT).all():
        raise ValueError("Invalid or over-budget scenario token usage")
    assert results["scenario_id"].nunique() == len(results) == 7
    assert metrics["total_llm_calls"] == 30
    report = build_comparison(metrics)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_FILE.write_text(
        report,
        encoding="utf-8",
    )

    print(report)

    word_count = len(report.split())

    print("\nReport word count:", word_count)

    assert word_count <= 250

    print("\nSaved:", REPORT_FILE)
    print("\nALL TASK 9 CHECKPOINTS PASSED")


if __name__ == "__main__":
    main()
