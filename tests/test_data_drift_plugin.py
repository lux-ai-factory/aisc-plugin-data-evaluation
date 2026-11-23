"""Integration tests for data drift plugin using real datasets."""

from datetime import datetime
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from aisc_plugin_interface import ChartType, DataShape, Feature

from data_monitor import DataDriftPlugin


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
def data_drift_plugin():
    """Create a data drift plugin instance."""
    plugin = DataDriftPlugin()
    return plugin


class TestDataDriftPlugin:
    """Tests for DataDriftPlugin class."""

    def test_plugin_name(self, data_drift_plugin):
        assert data_drift_plugin.plugin_name == "Data Drift"

    def test_display_icon(self, data_drift_plugin):
        assert data_drift_plugin.display_icon == "alt_route"

    def test_metric_names(self, data_drift_plugin):
        metric_names = data_drift_plugin.metric_names()
        expected = [
            "drift_flag",
            "drift_score",
            "Drift Score",
            "Number of Drifted Features",
            "c2st",
            "mmd",
            "ensemble_fraction",
            "psi",
            "ks",
            "wasserstein",
            "jsd_num",
            "smd",
            "anderson_darling",
            "levene",
            "chi2",
            "jsd_cat",
            "tvd",
            "psi_cat",
        ]
        assert metric_names == expected

    def test_cannot_parse_config_from_dataset(self, data_drift_plugin):
        """The data shape is a project datashape, not derived from an upload."""
        assert data_drift_plugin.feature_flags.can_parse_config_from_dataset is False

    @pytest.fixture
    def reference_df(self):
        """Create reference DataFrame."""
        np.random.seed(42)
        return pd.DataFrame(
            {
                "age": np.random.randint(18, 65, 100),
                "income": np.random.uniform(30000, 150000, 100),
                "category": np.random.choice(["A", "B", "C"], 100),
            }
        )

    @pytest.fixture
    def similar_df(self, reference_df):
        """Create DataFrame similar to reference (low drift)."""
        np.random.seed(43)
        return pd.DataFrame(
            {
                "age": np.random.randint(18, 65, 100),
                "income": np.random.uniform(30000, 150000, 100),
                "category": np.random.choice(["A", "B", "C"], 100),
            }
        )

    @pytest.fixture
    def drifted_df(self):
        """Create DataFrame with significant drift."""
        np.random.seed(44)
        return pd.DataFrame(
            {
                "age": np.random.randint(50, 90, 100),  # Shifted age distribution
                "income": np.random.uniform(100000, 300000, 100),  # Shifted income
                "category": np.random.choice(
                    ["C", "D", "E"], 100
                ),  # Different categories
            }
        )

    def _datashape(self) -> dict:
        return make_datashape(
            [
                numeric_feature("age", 0.0, 100.0),
                numeric_feature("income", 0.0, 200000.0),
                categorical_feature("category"),
            ]
        )

    def test_set_input_content(self, data_drift_plugin, reference_df, similar_df):
        import pandas as pd

        data_drift_plugin.set_input_content("reference-dataset", reference_df)
        data_drift_plugin.set_input_content("evaluated-dataset", similar_df)

        assert isinstance(
            data_drift_plugin.get_input_data("reference-dataset"), pd.DataFrame
        )
        assert isinstance(
            data_drift_plugin.get_input_data("evaluated-dataset"), pd.DataFrame
        )

    def test_read_datashape_input(self, data_drift_plugin):
        data_drift_plugin.set_input_content("datashape", self._datashape())

        datashape = data_drift_plugin.get_input_datashape("datashape")
        assert datashape is not None
        assert [f.name for f in datashape.features] == ["age", "income", "category"]

    def test_metric_visualizations_uses_date_role(self, data_drift_plugin):
        data_drift_plugin.set_input_content(
            "datashape",
            make_datashape(
                [
                    numeric_feature("age", 0.0, 100.0),
                    date_feature("timestamp"),
                ]
            ),
        )
        viz = data_drift_plugin.get_metric_visualizations(
            {"frequency": "7D", "window_size": "30D"}
        )
        assert viz[0].chart_type == ChartType.LINE

    def test_metric_visualizations_without_date_role_is_bars(self, data_drift_plugin):
        data_drift_plugin.set_input_content("datashape", self._datashape())
        viz = data_drift_plugin.get_metric_visualizations(
            {"frequency": "7D", "window_size": "30D"}
        )
        assert viz[0].chart_type == ChartType.BARS

    def test_target_and_date_roles_are_excluded_from_features(self, data_drift_plugin):
        """target/date come from the datashape roles, not from config."""
        rng = np.random.default_rng(0)
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=120, freq="D"),
                "age": rng.integers(18, 65, 120),
                "label": rng.integers(0, 2, 120),
            }
        )
        data_drift_plugin.set_input_content("reference-dataset", frame)
        data_drift_plugin.set_input_content("evaluated-dataset", frame)
        data_drift_plugin.set_input_content(
            "datashape",
            make_datashape(
                [
                    date_feature("timestamp"),
                    numeric_feature("age", 0.0, 100.0),
                    numeric_feature("label", 0.0, 1.0, role="target"),
                ]
            ),
        )

        results = data_drift_plugin.evaluate({})

        descriptions = [m.get("description") or "" for m in results["smd"]]
        assert all("label" not in d for d in descriptions)
        assert all("timestamp" not in d for d in descriptions)
        assert any("age" in d for d in descriptions)

    def test_evaluate_requires_datashape(self, data_drift_plugin, reference_df):
        data_drift_plugin.set_input_content("reference-dataset", reference_df)
        data_drift_plugin.set_input_content("evaluated-dataset", reference_df)

        with pytest.raises(ValueError, match="datashape"):
            data_drift_plugin.evaluate({})

    def test_evaluate(self, data_drift_plugin, reference_df, drifted_df):
        data_drift_plugin.set_input_content("reference-dataset", reference_df)
        data_drift_plugin.set_input_content("evaluated-dataset", drifted_df)
        data_drift_plugin.set_input_content("datashape", self._datashape())

        results = data_drift_plugin.evaluate({})

        assert isinstance(results, dict)
        # Check all expected metrics are present
        for metric in data_drift_plugin.metric_names():
            assert metric in results
            assert "score" in results[metric][0]
            assert len(results[metric]) > 0
