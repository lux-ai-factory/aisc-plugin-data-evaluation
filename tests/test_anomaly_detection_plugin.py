"""Integration tests for anomaly detection plugin using real datasets."""

from datetime import datetime
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from aisc_plugin_interface import DataShape, Feature

from data_monitor import DataAnomalyPlugin


def make_datashape(features: list[Feature]) -> dict:
    """Build a serialised project datashape payload (ADR 0009)."""
    return DataShape(
        source_dataset_pid=uuid4(),
        source_format="csv",
        derived_at=datetime.now(),
        row_count=100,
        features=features,
    ).model_dump()


def numeric_feature(
    name: str, min_: float, max_: float, role: str = "feature"
) -> Feature:
    return Feature(
        name=name,
        dtype="float64",
        semantic_type="numeric",
        role=role,
        null_count=0,
        unique_count=100,
        min=min_,
        max=max_,
    )


def categorical_feature(name: str, role: str = "feature") -> Feature:
    return Feature(
        name=name,
        dtype="object",
        semantic_type="categorical",
        role=role,
        null_count=0,
        unique_count=3,
    )


def date_feature(name: str, role: str = "date") -> Feature:
    return Feature(
        name=name,
        dtype="datetime64[ns]",
        semantic_type="datetime",
        role=role,
        null_count=0,
        unique_count=100,
    )


@pytest.fixture
def data_anomaly_plugin():
    """Create a data anomaly plugin instance."""
    plugin = DataAnomalyPlugin()
    return plugin


class TestDataAnomalyPlugin:
    """Tests for DataAnomalyPlugin class."""

    def test_plugin_name(self, data_anomaly_plugin):
        assert data_anomaly_plugin.plugin_name == "Data Anomaly"

    def test_display_icon(self, data_anomaly_plugin):
        assert data_anomaly_plugin.display_icon == "flag"

    def test_metric_names(self, data_anomaly_plugin):
        metric_names = data_anomaly_plugin.metric_names()
        expected = [
            "New Categories",
            "Missing Categories",
            "Upper Constraint Violations",
            "Lower Constraint Violations",
            "Distribution Outlier",
            "Anomaly Pass",
            "Anomaly Low",
            "Anomaly Severe",
        ]
        assert metric_names == expected

    def test_cannot_parse_config_from_dataset(self, data_anomaly_plugin):
        """The data shape is a project datashape, not derived from an upload."""
        assert (
            data_anomaly_plugin.feature_flags.can_parse_config_from_dataset is False
        )

    @pytest.fixture
    def reference_df(self):
        """Create reference DataFrame."""
        np.random.seed(42)
        return pd.DataFrame(
            {
                "age": np.random.randint(18, 65, 100),
                "score": np.random.uniform(20, 80, 100),
                "category": np.random.choice(["A", "B", "C"], 100),
            }
        )

    @pytest.fixture
    def normal_df(self, reference_df):
        """Create DataFrame similar to reference (no anomalies)."""
        np.random.seed(43)
        return pd.DataFrame(
            {
                "age": np.random.randint(18, 65, 50),
                "score": np.random.uniform(20, 80, 50),
                "category": np.random.choice(["A", "B", "C"], 50),
            }
        )

    @pytest.fixture
    def anomalous_df(self):
        """Create DataFrame with anomalies."""
        return pd.DataFrame(
            {
                "age": [10, 80, 25, 30, 100],  # Some outside 18-65 range
                "score": [-10, 50, 150, 60, 70],  # Some outside 0-100 range
                "category": ["A", "D", "E", "B", "F"],  # New categories D, E, F
            }
        )

    def _datashape(self) -> dict:
        return make_datashape(
            [
                numeric_feature("age", 18.0, 65.0),
                numeric_feature("score", 0.0, 100.0),
                categorical_feature("category"),
            ]
        )

    def test_set_input_content(self, data_anomaly_plugin, reference_df, normal_df):
        import pandas as pd

        data_anomaly_plugin.set_input_content("reference-dataset", reference_df)
        data_anomaly_plugin.set_input_content("evaluated-dataset", normal_df)

        assert isinstance(
            data_anomaly_plugin.get_input_data("reference-dataset"), pd.DataFrame
        )
        assert isinstance(
            data_anomaly_plugin.get_input_data("evaluated-dataset"), pd.DataFrame
        )

    def test_read_datashape_input(self, data_anomaly_plugin):
        data_anomaly_plugin.set_input_content("datashape", self._datashape())

        datashape = data_anomaly_plugin.get_input_datashape("datashape")
        assert datashape is not None
        assert [f.name for f in datashape.features] == ["age", "score", "category"]

    def test_target_and_date_roles_are_excluded_from_features(
        self, data_anomaly_plugin
    ):
        """target/date come from the datashape roles, not from config."""
        rng = np.random.default_rng(0)
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=60, freq="D"),
                "age": rng.integers(18, 65, 60),
                "label": rng.integers(0, 2, 60),
            }
        )
        data_anomaly_plugin.set_input_content("reference-dataset", frame)
        data_anomaly_plugin.set_input_content("evaluated-dataset", frame)
        data_anomaly_plugin.set_input_content(
            "datashape",
            make_datashape(
                [
                    date_feature("timestamp"),
                    numeric_feature("age", 18.0, 65.0),
                    numeric_feature("label", 0.0, 1.0, role="target"),
                ]
            ),
        )

        results = data_anomaly_plugin.evaluate({})

        descriptions = [
            m.get("description") or ""
            for m in results["Upper Constraint Violations"]
            + results["Distribution Outlier"]
        ]
        assert all("label" not in d for d in descriptions)
        assert all("timestamp" not in d for d in descriptions)
        assert any("age" in d for d in descriptions)

    def test_evaluate_requires_datashape(self, data_anomaly_plugin, reference_df):
        data_anomaly_plugin.set_input_content("reference-dataset", reference_df)
        data_anomaly_plugin.set_input_content("evaluated-dataset", reference_df)

        with pytest.raises(ValueError, match="datashape"):
            data_anomaly_plugin.evaluate({})

    def test_evaluate(self, data_anomaly_plugin, reference_df, anomalous_df):
        data_anomaly_plugin.set_input_content("reference-dataset", reference_df)
        data_anomaly_plugin.set_input_content("evaluated-dataset", anomalous_df)
        data_anomaly_plugin.set_input_content("datashape", self._datashape())

        results = data_anomaly_plugin.evaluate({})

        assert isinstance(results, dict)
        # Check all expected metrics are present
        for metric in data_anomaly_plugin.metric_names():
            assert metric in results
            assert "score" in results[metric][0]
            assert len(results[metric]) > 0
