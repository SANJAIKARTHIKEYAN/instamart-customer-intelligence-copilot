
"""Part D — Agent checkpointing, simulated crash and resume."""

from pathlib import Path
from src.part_d.checkpoints import checkpoint_path, load_checkpoint
import json

import pandas as pd
import mock_llm

from src.part_d.react_agent import run_agent, MAX_ITERATIONS, TOKEN_LIMIT, TIME_LIMIT_SECONDS


ROOT = Path(__file__).resolve().parents[2]

SCENARIOS_FILE = ROOT / "data" / "raw" / "agent_scenarios.csv"
OUTPUT_DIR = ROOT / "outputs" / "part_d"

CRASH_AFTER_TOOLS = 2


class SimulatedCrash(Exception):
    """Raised to demonstrate recovery from an interruption."""


def _run_from_state(state, crash_after_tools=None):
    """Use the normal agent loop and count active runtime across resumes."""
    run_id = state["run_id"]

    def checkpoint(progress):
        if progress["step_no"] == crash_after_tools:
            raise SimulatedCrash(f"Interrupted after {crash_after_tools} tools.")

    result = run_agent(
        user_message=state.get("user_message", ""),
        scenario_id=state["scenario_id"],
        max_iterations=state.get("max_iterations", MAX_ITERATIONS),
        token_limit=state.get("token_limit", TOKEN_LIMIT),
        time_limit_seconds=state.get("time_limit_seconds", TIME_LIMIT_SECONDS),
        run_id=run_id,
        saved_state=state,
        on_observation=checkpoint,
    )
    result.update(run_id=run_id, scenario_id=state["scenario_id"],
                  step_no=len(result["executed_tools"]))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "checkpoint_resume_result.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    return result


def start_agent(run_id, scenario_id, user_message):
    return _run_from_state(
        {"run_id": run_id, "scenario_id": scenario_id, "user_message": user_message},
        crash_after_tools=CRASH_AFTER_TOOLS,
    )


def resume_agent(run_id):
    return _run_from_state(load_checkpoint(run_id))


def main():

    print("\n========== PART D TASK 8 ==========")

    scenarios = pd.read_csv(
        SCENARIOS_FILE,
        keep_default_na=False,
    )

    s1 = scenarios[
        scenarios["scenario_id"] == "S1"
    ]

    if s1.empty:
        raise ValueError("S1 scenario not found.")

    scenario = s1.iloc[0]

    run_id = "S1_checkpoint_demo"

    # The mock agent is deterministic. Reset before starting.
    mock_llm.reset()

    print("\nSTEP 1 — START S1 AGENT")

    try:
        start_agent(
            run_id=run_id,
            scenario_id="S1",
            user_message=scenario["message"],
        )

        raise AssertionError(
            "The simulated crash did not occur."
        )

    except SimulatedCrash as error:
        print("\nSIMULATED CRASH:", error)

    # Verify that the checkpoint contains two completed tools.
    saved_state = load_checkpoint(run_id)

    assert saved_state["step_no"] == 2
    assert saved_state["executed_tools"] == [
        "get_order",
        "search_policy",
    ]

    assert len([
        message
        for message in saved_state["messages"]
        if message["role"] == "tool"
    ]) == 2

    print("\nSTEP 2 — CHECKPOINT VERIFIED")
    print("Saved steps:", saved_state["step_no"])
    print("Saved tools:", saved_state["executed_tools"])
    print("Saved token usage:", saved_state["tokens_used"])

    print("\nSTEP 3 — RESUME AGENT")

    result = resume_agent(run_id)

    print("\nSTEP 4 — FINAL RESULT")
    print("Status:", result["status"])
    print("Final answer:", result["final_answer"])
    print("Total model calls:", result["llm_calls"])
    print("Total tools executed:", result["step_no"])
    print("All executed tools:", result["executed_tools"])

    expected_tools = [
        "get_order",
        "search_policy",
        "calculate_refund",
        "issue_refund",
    ]

    # Verify exactly four tool executions, in order.
    assert result["executed_tools"] == expected_tools
    assert result["step_no"] == 4

    # S1 must finish with the expected refund.
    assert result["status"] == "REFUND"
    assert "128.25" in result["final_answer"]

    # Five model calls: four tool requests and one final answer.
    assert result["llm_calls"] == 5

    # Verify the checkpoint has been updated through step four.
    final_state = load_checkpoint(run_id)

    assert final_state["step_no"] == 4
    assert final_state["executed_tools"] == expected_tools

    print("\nCheckpoint file:", checkpoint_path(run_id))
    print(
        "Final result file:",
        OUTPUT_DIR / "checkpoint_resume_result.json",
    )

    print("\nALL TASK 8 CHECKPOINTS PASSED")


if __name__ == "__main__":
    main()
