"""Shared data loader so every teammate reads the session data the same way.

Usage (from a notebook in notebooks/):

    import sys; sys.path.append("..")
    from src.load_data import load_sessions
    df = load_sessions()
"""

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = REPO_ROOT / "data" / "processed" / "sessions_labeled_v2.parquet"


def load_sessions(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """Load the cleaned, labeled session table (one row per session with an add-to-cart).

    The path is resolved from the repo root, so this works from any working directory.
    ID columns (fullVisitorId, visitId) are strings and `date` is a datetime;
    see data/processed/DATA_DICTIONARY.md for every column.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Pull the latest repo, or ask the data lead for the processed file."
        )
    return pd.read_parquet(path)
