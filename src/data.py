"""Load the labeled support-ticket dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config


def load_tickets(path: str | Path = config.TICKETS_PATH) -> pd.DataFrame:
    """Load tickets with columns: ticket_id, text, label."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Ticket dataset not found at {path}.")
    df = pd.read_csv(path)
    expected = {"ticket_id", "text", "label"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    return df
