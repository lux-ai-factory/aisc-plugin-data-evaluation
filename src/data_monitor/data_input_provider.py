from collections.abc import Iterator
from datetime import datetime

import pandas as pd

from .iterators import DateIterator


def dataframe_iter(
    dataframe: pd.DataFrame,
    date_feature: str | None,
    frequency: str | None,
    window_size: str | None,
    date_round: str | None = "1 D",
) -> Iterator[tuple[datetime | None, pd.Series]]:
    if date_feature is not None:
        dataframe[date_feature] = pd.to_datetime(dataframe[date_feature])

    yield from DateIterator(dataframe, date_feature, frequency, window_size, date_round)
