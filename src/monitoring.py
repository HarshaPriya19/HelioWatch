"""Historical replay. This walks a recorded file. It is not a live plant."""

from __future__ import annotations

import pandas as pd


def replay_slice(frame: pd.DataFrame, position: int) -> pd.DataFrame:
    """Rows revealed so far, in time order. Later actuals stay hidden."""
    position = int(max(0, min(position, len(frame) - 1)))
    return frame.iloc[: position + 1].copy()


def current_point(frame: pd.DataFrame, position: int) -> pd.Series:
    position = int(max(0, min(position, len(frame) - 1)))
    return frame.iloc[position]
