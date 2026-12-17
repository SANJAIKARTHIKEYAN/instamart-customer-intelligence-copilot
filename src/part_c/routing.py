"""Shared routing for the budget demonstration and final triage."""
from pathlib import Path

import pandas as pd

SEGMENTS_FILE = Path(__file__).resolve().parents[2] / "outputs" / "customer_segments.csv"


def route_ticket(status, category, is_premium):
    """Apply the official Part C routing rules."""

    human_review_statuses = {
        "skipped_empty",
        "flagged_long",
        "flagged_invalid_output",
        "budget_exhausted",
    }

    if status in human_review_statuses:
        return "human_review", "NORMAL"

    if category == "fraud":
        return "security_team", "HIGH"

    if is_premium:
        return "premium_desk", "HIGH"

    return "support_queue", "NORMAL"


def route_batch(results):
    segments = pd.read_csv(SEGMENTS_FILE, keep_default_na=False)
    if not segments["is_premium"].isin([True, False]).all():
        raise ValueError("is_premium must contain boolean flags")
    joined = results.merge(
        segments[["customer_id", "segment_name", "is_premium"]],
        how="left", on="customer_id", validate="many_to_one",
    )
    joined["segment_name"] = joined["segment_name"].fillna("")
    actions = [
        route_ticket(row.status, row.category, pd.notna(row.is_premium) and row.is_premium)
        for row in joined.itertuples()
    ]
    joined[["route", "priority"]] = actions
    return joined[["ticket_id", "customer_id", "status", "category", "segment_name",
                   "priority", "route", "tokens_used"]]
