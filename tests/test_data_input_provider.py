"""Tests for dataframe_iter."""

import numpy as np
import pandas as pd
import pytest

from data_monitor.data_input_provider import (
    dataframe_iter,
)


class TestDataFrameIter:
    """Tests for dataframe_iter."""

    @pytest.fixture
    def sample_dataframe(self):
        """Create a sample time-series DataFrame."""
        return pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=10, freq="D"),
                "value": np.random.rand(10),
                "category": np.random.choice(["A", "B"], 10),
            }
        )

    def test_iter_method(self, sample_dataframe):
        batches = list(dataframe_iter(sample_dataframe, "date", "7D", "7D", "1D"))
        assert len(batches) > 0
        for date, mask in batches:
            assert isinstance(mask, pd.Series)
