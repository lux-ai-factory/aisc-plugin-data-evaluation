from pydantic import BaseModel, Field


class ConfigForm(BaseModel):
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
