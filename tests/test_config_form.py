"""Tests for ConfigForm."""

from data_monitor.config_form import ConfigForm


class TestConfigForm:
    """Tests for ConfigForm Pydantic model."""

    def test_default_values(self):
        config = ConfigForm()
        assert config.frequency == ""
        assert config.window_size == ""
        assert config.date_feature is None
        assert config.target_feature is None

    def test_model_dump(self):
        config = ConfigForm(
            frequency="1D",
            window_size="7D",
            date_feature="timestamp",
            target_feature="label",
        )
        dump = config.model_dump()
        assert dump["frequency"] == "1D"
        assert dump["window_size"] == "7D"
        assert dump["date_feature"] == "timestamp"
        assert dump["target_feature"] == "label"

    def test_validate_special_features_empty_string_to_none(self):
        """Empty string for target_feature should be normalized to None."""
        config = ConfigForm(target_feature="")
        assert config.target_feature is None

    def test_validate_date_feature_empty_string_to_none(self):
        """Empty string for date_feature should be normalized to None."""
        config = ConfigForm(date_feature="")
        assert config.date_feature is None

    def test_features_are_not_part_of_the_config(self):
        """The feature list is a project datashape (ADR 0009), not config.

        A caller submitting a stale ``features`` field must not be able to
        reintroduce a feature list through the config form.
        """
        assert "features" not in ConfigForm.model_fields
        config = ConfigForm(features=[])
        assert "features" not in config.model_dump()
