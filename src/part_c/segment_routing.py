
"""Part C — Final few-shot triage and customer segment routing."""

from pathlib import Path

import pandas as pd
import mock_llm

from src.part_c.ticket_classification import (
    build_classification_messages,
)
from src.part_c.retry_validation import call_with_retry
from src.part_c.routing import route_batch, route_ticket
from src.part_c.token_budget import validate_model_output


ROOT = Path(__file__).resolve().parents[2]

TICKETS_FILE = (
    ROOT / "outputs" / "part_c" / "tickets_redacted.csv"
)

OUTPUT_DIR = ROOT / "outputs" / "part_c"

OUTPUT_FILE = OUTPUT_DIR / "triage_results.csv"
RETRY_FILE = OUTPUT_DIR / "final_retry_log.csv"

TOKEN_BUDGET = 100000


def run_final_triage(token_budget=TOKEN_BUDGET):
    """Run the complete few-shot pipeline and route all tickets."""

    if not TICKETS_FILE.exists():
        raise FileNotFoundError(
            f"Missing ticket file: {TICKETS_FILE}. "
            "Complete Part C Tasks 1 and 2 first."
        )

    tickets = pd.read_csv(
        TICKETS_FILE,
        keep_default_na=False,
    )

    # Reset immediately before this complete run.
    mock_llm.reset()

    results = []
    retry_log = []
    accumulated_tokens = 0

    for _, ticket in tickets.iterrows():

        customer_id = str(ticket["customer_id"])
        original_status = ticket["status"]

        category = ""
        status = original_status
        tokens_used = 0

        # Only eligible tickets may reach the model.
        if original_status == "eligible":

            # Check budget before calling the model.
            if accumulated_tokens >= token_budget:
                status = "budget_exhausted"

            else:
                messages = build_classification_messages(
                    ticket["text"],
                    few_shot=True,
                )

                response = call_with_retry(
                    messages=messages,
                    ticket_id=ticket["ticket_id"],
                    retry_log=retry_log,
                )

                model_text = response.choices[0].message.content

                tokens_used = int(
                    response.usage.total_tokens
                )

                accumulated_tokens += tokens_used

                category, reason, status = (
                    validate_model_output(model_text)
                )

        results.append({
            "ticket_id": ticket["ticket_id"],
            "customer_id": ticket["customer_id"],
            "status": status,
            "category": category,
            "tokens_used": tokens_used,
        })

    result_df = route_batch(pd.DataFrame(results))
    result_df.to_csv(OUTPUT_DIR.parent / "triage_results.csv", index=False)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    pd.DataFrame(
        retry_log,
        columns=[
            "ticket_id",
            "retry_number",
            "wait_seconds",
        ],
    ).to_csv(
        RETRY_FILE,
        index=False,
    )

    return result_df, accumulated_tokens, retry_log


def main():

    print("\n========== PART C TASK 7B ==========")

    result_df, total_tokens, retry_log = (
        run_final_triage()
    )

    print("Total tickets:", len(result_df))
    print("Token budget:", TOKEN_BUDGET)
    print("Total tokens used:", total_tokens)
    print("Retry events:", len(retry_log))

    print("\nClassification status counts:")
    print(result_df["status"].value_counts())

    print("\nRouting distribution:")
    print(result_df["route"].value_counts())

    print("\nPriority distribution:")
    print(result_df["priority"].value_counts())

    print("\nFraud routing check:")
    fraud_rows = result_df[
        result_df["category"] == "fraud"
    ]

    print("Fraud tickets:", len(fraud_rows))
    print(
        "Correctly routed to security:",
        (
            (fraud_rows["route"] == "security_team")
            & (fraud_rows["priority"] == "HIGH")
        ).sum(),
    )

    # Acceptance checks.
    assert len(result_df) == 164

    assert list(result_df.columns) == [
        "ticket_id",
        "customer_id",
        "status",
        "category",
        "segment_name",
        "priority",
        "route",
        "tokens_used",
    ]

    # All fraud classifications must reach the security team.
    assert (
        result_df.loc[
            result_df["category"] == "fraud",
            "route",
        ] == "security_team"
    ).all()

    # Human-review statuses must never be automatically routed.
    human_statuses = {
        "skipped_empty",
        "flagged_long",
        "flagged_invalid_output",
        "budget_exhausted",
    }

    human_rows = result_df[
        result_df["status"].isin(human_statuses)
    ]

    assert (human_rows["route"] == "human_review").all()

    # Premium routing must have HIGH priority.
    premium_rows = result_df[
        (result_df["route"] == "premium_desk")
    ]

    assert (premium_rows["priority"] == "HIGH").all()

    # Every valid classified ticket must have a route.
    valid_rows = result_df[
        result_df["status"].isin(
            ["classified_json", "classified_keyword"]
        )
    ]

    assert valid_rows["route"].isin([
        "security_team",
        "premium_desk",
        "support_queue",
    ]).all()

    assert total_tokens <= TOKEN_BUDGET

    print("\nSaved final results:", OUTPUT_FILE)
    print("Saved retry log:", RETRY_FILE)
    print("\nALL TASK 7B CHECKPOINTS PASSED")


if __name__ == "__main__":
    main()
