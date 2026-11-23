"""Tests for ConfigForm."""

from data_monitor.config_form import ConfigForm


class TestConfigForm:
    """Tests for ConfigForm Pydantic model."""

    def test_default_values(self):
        config = ConfigForm()
        assert config.frequency == ""
        assert config.window_size == ""

    def test_model_dump(self):
        config = ConfigForm(frequency="1D", window_size="7D")
        dump = config.model_dump()
        assert dump["frequency"] == "1D"
        assert dump["window_size"] == "7D"

    def test_target_and_date_are_not_part_of_the_config(self):
        """The target/date are datashape roles (ADR 0009), not config.

        A caller submitting stale ``target_feature``/``date_feature`` fields must
        not be able to reintroduce them through the config form.
        """
        assert "target_feature" not in ConfigForm.model_fields
        assert "date_feature" not in ConfigForm.model_fields

        config = ConfigForm(target_feature="label", date_feature="timestamp")
        assert "target_feature" not in config.model_dump()
        assert "date_feature" not in config.model_dump()

    def test_features_are_not_part_of_the_config(self):
        """The feature list is a project datashape (ADR 0009), not config."""
        assert "features" not in ConfigForm.model_fields
        config = ConfigForm(features=[])
        assert "features" not in config.model_dump()
