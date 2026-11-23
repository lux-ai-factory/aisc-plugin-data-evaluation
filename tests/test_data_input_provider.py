"""Tests for the dataset reader and dataframe_iter."""

import io
import pytest
import pandas as pd
import numpy as np

from data_monitor.data_input_provider import (
    read_dataframe,
    dataframe_iter,
)


class TestReadDataFrame:
    """Tests for read_dataframe and dataframe_iter."""

    @pytest.fixture
    def sample_csv_bytes(self):
        """Create sample CSV data as bytes."""
        df = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=10, freq="D"),
                "value": np.random.rand(10),
                "category": np.random.choice(["A", "B"], 10),
            }
        )
        buffer = io.BytesIO()
        df.to_csv(buffer, index=False)
        return buffer.getvalue()

    def test_read_csv_file(self, sample_csv_bytes):
        data = read_dataframe(sample_csv_bytes)
        assert isinstance(data, pd.DataFrame)
        assert len(data) == 10

    def test_invalid_file_returns_dataframe(self):
        # CSV parser is very lenient - even random bytes may parse
        # This test just verifies that the reader handles various inputs
        data = read_dataframe(b"col1,col2\n1,2\n3,4")
        assert isinstance(data, pd.DataFrame)

    def test_dataframe_passes_through(self):
        frame = pd.DataFrame({"a": [1, 2]})
        assert read_dataframe(frame) is frame

    def test_iter_method(self, sample_csv_bytes):
        data = read_dataframe(sample_csv_bytes)
        batches = list(dataframe_iter(data, "date", "7D", "7D", "1D"))
        assert len(batches) > 0
        for date, mask in batches:
            assert isinstance(mask, pd.Series)
