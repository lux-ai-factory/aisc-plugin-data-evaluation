import io
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import pandas as pd

from .iterators import DateIterator


def read_dataframe(file_content: bytes | str | Path | pd.DataFrame) -> pd.DataFrame:
    """Read a Parquet or CSV dataset into a pandas DataFrame.

    This is a direct parse, used by ``parse_config_from_dataset``: the uploaded
    dataset arrives before an adapter is chosen, and pandas keeps the column
    dtypes the config form relies on. Evaluation *input slots* use data adapters
    (ADR 0009 D-22), not this helper.
    """
    if isinstance(file_content, pd.DataFrame):
        return file_content
    if isinstance(file_content, (str, Path)):
        file_content = Path(file_content).read_bytes()
    file_stream = io.BytesIO(file_content)
    try:
        return pd.read_parquet(file_stream)
    except Exception:
        file_stream.seek(0)
        try:
            return pd.read_csv(file_stream)
        except Exception as e:
            raise ValueError("File is neither a valid Parquet nor CSV.") from e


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
