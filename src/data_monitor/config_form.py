from pydantic import BaseModel, Field, model_validator


class ConfigForm(BaseModel):
    target_feature: str | None = Field(default=None, title="Target Feature")
    date_feature: str | None = Field(default=None, title="Date Feature")

    frequency: str = Field(
        default="",
        title="Frequency",
        description="Data frequency of batch starts for time-series analysis (e.g., '30D', '1M')",
        examples=["30D", "1M", "7D"],
    )

    window_size: str = Field(
        default="",
        title="Window Size",
        description="Analysis window size (e.g., '90 days', '3 months')",
        examples=["90 days", "3 months"],
    )

    @model_validator(mode="after")
    def normalize_optional_features(self) -> "ConfigForm":
        # The feature list is no longer part of the config: it is a project
        # datashape component (ADR 0009), so empty select values only need
        # normalising to ``None`` here.
        self.target_feature = self.target_feature or None
        self.date_feature = self.date_feature or None
        return self
