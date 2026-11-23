from abc import abstractmethod
from typing import Any

from aisc_plugin_interface import (
    BaseEvaluationPlugin,
    InputType,
    PluginFeatureFlags,
    evaluation_input,
)

from .config_form import ConfigForm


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
        # The data shape (features, target and date roles) is a project datashape
        # component (ADR 0009): the plugin no longer derives features from an
        # uploaded dataset.
        return PluginFeatureFlags(can_parse_config_from_dataset=False)

    @abstractmethod
    def evaluate(self, config_data: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
        raise NotImplementedError
