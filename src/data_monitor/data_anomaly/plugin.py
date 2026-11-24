from typing import Any

from aisc_plugin_interface import ChartType, MetricVisualization

from ..base_data_plugin import BaseDataPlugin
from ..data_input_provider import dataframe_iter
from ..utils import add_metrics, group_metrics
from .anomaly_detector import TabularAnomalyDetector


@add_metrics
class DataAnomalyPlugin(BaseDataPlugin):
    plugin_name = "Data Anomaly"

    ui_icon = "flag"

    description = """
    Flags **data anomalies** in a more recent evaluated dataset relative to a
    baseline reference dataset. An anomaly detector is fitted on the reference
    features and applied per window, reporting new/missing categories, upper and
    lower constraint violations, distribution outliers, and an anomaly severity
    roll-up (pass / low / severe).

    ## What you need

    | Slot | Bind an AI component |
    | --- | --- |
    | `reference-dataset` | A **Dataset** component with the baseline data (table adapter, e.g. `csv`). |
    | `evaluated-dataset` | A **Dataset** component with the data to inspect (table adapter). |
    | `datashape` | The project's **Data Shape**, derived from a dataset; mark each feature's **Role** and **Type** in AI System settings. |

    ## Set up

    1. Under *Project settings → AI System*, add the **Dataset** components for the
       reference and evaluated data (format `csv`, which the built-in adapter
       produces as a table), plus a **Data Shape** derived from a dataset.
    2. In the Data Shape, set each feature's **Role** (`feature`, `target`, `date`,
       `ignore`) and **Type**. Mark a **target** role and, to window over time, a
       **date** role.
    3. No project settings or secrets are required under *Settings → Configuration
       data*.
    4. Start the evaluation and bind the two datasets to `reference-dataset` and
       `evaluated-dataset`, the Data Shape to `datashape`, choosing the data
       adapters disclosed per slot.

    ## Config

    - **Frequency** — cadence of the time-series windows (e.g. `30D`, `1M`).
    - **Window Size** — width of each analysis window (e.g. `90 days`, `3 months`).

    ## Notes

    - A `datashape` input is required.
    - Only features whose role is not `target`, `date` or `ignore` are evaluated;
      a `target` role is optional here.
    - **Frequency** and **Window Size** only apply when a feature has the `date`
      role — otherwise the evaluated dataset is treated as a single window.
    - Runs produce a `results.csv` artifact of the per-window metrics.
    """

    anomaly_metric_names = [
        "New Categories",
        "Missing Categories",
        "Upper Constraint Violations",
        "Lower Constraint Violations",
        "Distribution Outlier",
        "Anomaly Pass",
        "Anomaly Low",
        "Anomaly Severe",
    ]

    @classmethod
    def metric_names(cls):
        return cls.anomaly_metric_names

    def evaluate(self, config_data: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
        import pandas as pd

        config = self.validate_config_form_data(config_data)
        self.logger.info("Starting anomaly evaluation")

        frequency = config.frequency.strip()
        window_size = config.window_size.strip()

        # The feature list, target and date come from the project datashape
        # component (ADR 0009): the run runtime hands it to the plugin through the
        # "datashape" input slot, and the target/date are the features whose role
        # is "target"/"date".
        datashape = self.get_input_datashape("datashape")
        if datashape is None:
            raise ValueError(
                "A datashape input is required: bind a Data Shape component to the "
                "'datashape' input."
            )

        target_feature = datashape.get_target_feature()
        date_feature_obj = datashape.get_date_feature()
        date_feature = date_feature_obj.name if date_feature_obj is not None else None

        if target_feature is None:
            self.logger.info(
                "No feature has the 'target' role; evaluating every non-date feature."
            )
        if date_feature is None:
            self.logger.info(
                "No feature has the 'date' role; evaluating the dataset as a single "
                "window."
            )

        features = [
            f for f in datashape.features if f.role not in ("target", "date", "ignore")
        ]
        self.logger.info("Parsed %d features from datashape", len(features))

        if not features:
            self.logger.warning(
                "No input features found after excluding target and date"
            )

        self.logger.debug(
            "Evaluating %d features (excluding target and date)", len(features)
        )

        try:
            reference = self.get_input_data("reference-dataset")
        except Exception:
            self.logger.exception("Failed to load reference dataset")
            raise
        assert isinstance(reference, pd.DataFrame)

        try:
            evaluated = self.get_input_data("evaluated-dataset")
        except Exception:
            self.logger.exception("Failed to load evaluated dataset")
            raise
        assert isinstance(evaluated, pd.DataFrame)

        self.logger.debug(
            "Reference shape: %s, Evaluated shape: %s", reference.shape, evaluated.shape
        )

        detector = TabularAnomalyDetector()
        detector.fit(features, reference)

        dates_masks = list(
            dataframe_iter(evaluated, date_feature, frequency, window_size)
        )
        iterations = len(dates_masks)
        self.logger.info("Processing %d time windows", iterations)

        metrics = []
        for i, (date, mask) in self.progress_bar(
            dates_masks,
            total=iterations,
            start=1,
            with_index=True,
            desc="Data Anomaly metrics",
        ):
            if mask.sum() == 0:
                self.logger.warning(
                    "Window %d/%d (date=%s) has no samples, skipping",
                    i,
                    iterations,
                    date,
                )
                continue
            self.logger.debug(
                "Processing window %d/%d (date=%s, samples=%d)",
                i,
                iterations,
                date,
                mask.sum(),
            )

            try:
                metrics.extend(detector(evaluated.loc[mask], date))
            except Exception:
                self.logger.exception(
                    "Anomaly detection failed for window %d/%d (date=%s)",
                    i,
                    iterations,
                    date,
                )
                raise

        gr_metrics = group_metrics(metrics)

        # save artifact
        df_artifact = pd.DataFrame(
            [
                {"metric": metric, **value}
                for metric, values in gr_metrics.items()
                for value in values
            ]
        )
        self.upload_artifact(
            "results.csv", df_artifact.to_csv(index=False).encode("utf-8")
        )

        self.logger.info("Anomaly evaluation completed")
        return gr_metrics

    def get_metric_visualizations(self, config_data: dict) -> list[MetricVisualization]:
        # config = self.validate_config_form_data(config_data)

        # table = MetricVisualization(
        #     chart_type=ChartType.TABLE, metrics=self.get_metrics()
        # )

        pie_metrics = [
            metric_name
            for metric_name in self.metric_names()
            if "Anomaly" in metric_name
        ]

        piechart = MetricVisualization(
            chart_type=ChartType.PIE,
            metrics=pie_metrics,
        )

        # # NOTE: add this only if time series ...
        # bars = MetricVisualization(
        #     chart_type=ChartType.BARS,
        #     metrics=pie_metrics,
        # )

        return [piechart]
