"""Persist a complete post-observation snapshot for each run."""
from datetime import datetime, timezone
import json
from pathlib import Path

STATE_DIR = Path(__file__).resolve().parents[2] / "state"


def checkpoint_path(run_id):
    """Return the checkpoint file path for a run."""

    if not run_id or any(not (c.isalnum() or c in "-_") for c in run_id):
        raise ValueError("Invalid checkpoint run ID")
    return STATE_DIR / f"{run_id}.json"


def save_checkpoint(run_id, state):
    """Replace the prior checkpoint only after the new JSON is complete."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    path = checkpoint_path(run_id)
    record = dict(state, run_id=run_id, updated_at=datetime.now(timezone.utc).isoformat())
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    temp.replace(path)
    return path


def load_checkpoint(run_id):
    """Load a previously saved agent state."""

    path = checkpoint_path(run_id)

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


