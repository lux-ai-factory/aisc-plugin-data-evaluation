import copy
from abc import abstractmethod
from typing import Any, TypeVar

from aisc_plugin_interface import (
    BaseEvaluationPlugin,
    DataShape,
    Feature,
    InputType,
    PluginFeatureFlags,
    evaluation_input,
)

from .config_form import ConfigForm

T = TypeVar("T")


@evaluation_input(
    name="datashape",
    label="Data shape",
    input_type=InputType.DATASHAPE,
    required=True,
)
@evaluation_input(
    name="evaluated-dataset",
    label="Evaluated Dataset",
    accepts=["table"],
    input_type=InputType.DATASET,
)
@evaluation_input(
    name="reference-dataset",
    label="Reference Dataset",
    accepts=["table"],
    input_type=InputType.DATASET,
)
class BaseDataPlugin(BaseEvaluationPlugin[ConfigForm]):
    """Base class for data evaluation plugins."""

    @property
    def feature_flags(self) -> PluginFeatureFlags:
        # The data shape is a project datashape component (ADR 0009): the plugin
        # no longer derives features from an uploaded dataset.
        return PluginFeatureFlags(can_parse_config_from_dataset=False)

    def on_config_change(
        self, form_data: ConfigForm | None
    ) -> tuple[ConfigForm | None, dict[str, Any], dict[str, Any]]:
        config_schema, ui_schema = self.get_full_schema()
        ui_schema = copy.deepcopy(ui_schema)

        if form_data is None:
            ui_schema["date_feature"] = {"ui:widget": "hidden"}
            ui_schema["target_feature"] = {"ui:widget": "hidden"}
            ui_schema["frequency"] = {"ui:widget": "hidden"}
            ui_schema["window_size"] = {"ui:widget": "hidden"}
            return None, config_schema, ui_schema

        # Features come from the project datashape component (ADR 0009), not the
        # plugin config: the slot is filled by the run/config runtime.
        datashape: DataShape | None = self.get_input_datashape("datashape")
        features: list[Feature] = datashape.features if datashape is not None else []

        if (
            "properties" in config_schema
            and "date_feature" in config_schema["properties"]
        ):
            possible_date_features = [
                f.name
                for f in features
                if f.semantic_type in ("datetime", "categorical")
            ]
            if possible_date_features:
                # NOTE: adding an empty string will force the user to make a choice
                possible_date_features.insert(0, "")
                config_schema["properties"]["date_feature"]["enum"] = (
                    possible_date_features
                )
                default_date = (
                    possible_date_features[0] if possible_date_features else None
                )
                config_schema["properties"]["date_feature"]["default"] = default_date
            else:
                ui_schema["date_feature"] = {"ui:widget": "hidden"}
                ui_schema["frequency"] = {"ui:widget": "hidden"}
                ui_schema["window_size"] = {"ui:widget": "hidden"}

        if (
            "properties" in config_schema
            and "target_feature" in config_schema["properties"]
        ):
            # A target is label-like: accept both continuous (numeric) and
            # discrete (categorical, e.g. a binary/low-cardinality label) features,
            # since the project datashape may classify the latter as categorical.
            possible_target_features = [
                f.name
                for f in features
                if f.semantic_type in ("numeric", "categorical")
            ]
            if possible_target_features:
                # NOTE: adding an empty string will force the user to make a choice
                possible_target_features.insert(0, "")
                config_schema["properties"]["target_feature"]["enum"] = (
                    possible_target_features
                )
                default_target = (
                    possible_target_features[-1] if possible_target_features else None
                )
                config_schema["properties"]["target_feature"]["default"] = (
                    default_target
                )
            else:
                ui_schema["target_feature"] = {"ui:widget": "hidden"}

        return form_data, config_schema, ui_schema

    @abstractmethod
    def evaluate(self, config_data: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
        raise NotImplementedError
