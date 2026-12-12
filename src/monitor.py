import os
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
from scipy.stats import ks_2samp
from sklearn.datasets import load_iris

FEATURE_NAMES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
BASELINE_TABLE = "workspace.default.iris_training_baseline"
PREDICTIONS_TABLE = "workspace.default.iris_predictions"
DRIFT_AUDIT_TABLE = "workspace.default.iris_drift_metrics"


@dataclass
class FeatureDriftResult:
    feature: str
    ks_statistic: float
    p_value: float
    drifted: bool


def detect_data_drift(
    reference_data: np.ndarray,
    current_data: np.ndarray,
    p_value_threshold: float = 0.05,
) -> dict[str, object]:
    """Compare production feature distributions against training baseline using KS test."""
    feature_results: list[FeatureDriftResult] = []
    drifted_features: list[str] = []

    for idx, name in enumerate(FEATURE_NAMES):
        stat, p_val = ks_2samp(reference_data[:, idx], current_data[:, idx])
        is_drifted = bool(p_val < p_value_threshold)
        feature_results.append(
            FeatureDriftResult(
                feature=name,
                ks_statistic=round(float(stat), 4),
                p_value=round(float(p_val), 4),
                drifted=is_drifted,
            )
        )
        if is_drifted:
            drifted_features.append(name)

    return {
        "overall_drift_detected": len(drifted_features) > 0,
        "drifted_features": drifted_features,
        "details": feature_results,
    }


def run_production_monitor() -> None:
    """Compare latest scored batch in Unity Catalog against training baseline."""
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()
    baseline_pdf = spark.table(BASELINE_TABLE).select(*FEATURE_NAMES).toPandas()

    # Pick the most recently scored batch_id
    latest_row = spark.sql(
        f"SELECT batch_id FROM {PREDICTIONS_TABLE} ORDER BY scored_at DESC LIMIT 1"
    ).collect()
    if not latest_row:
        print("No scored batches available to monitor yet.")
        return

    latest_batch = latest_row[0]["batch_id"]
    current_pdf = (
        spark.table(PREDICTIONS_TABLE)
        .filter(f"batch_id = '{latest_batch}'")
        .select(*FEATURE_NAMES)
        .toPandas()
    )

    report = detect_data_drift(baseline_pdf.to_numpy(), current_pdf.to_numpy())
    checked_at = datetime.now(UTC).isoformat()

    audit_rows = [
        {
            "checked_at": checked_at,
            "batch_id": latest_batch,
            "sample_size": len(current_pdf),
            "feature": item.feature,
            "ks_statistic": item.ks_statistic,
            "p_value": item.p_value,
            "drifted": item.drifted,
        }
        for item in report["details"]
    ]
    spark.createDataFrame(audit_rows).write.mode("append").saveAsTable(
        DRIFT_AUDIT_TABLE
    )

    print(
        f"Batch '{latest_batch}' | Drift Detected: {report['overall_drift_detected']} | "
        f"Drifted Features: {report['drifted_features']}"
    )


if __name__ == "__main__":
    if "DATABRICKS_RUNTIME_VERSION" in os.environ:
        run_production_monitor()
    else:
        baseline_X = load_iris().data
        print("Local smoke check:", detect_data_drift(baseline_X, baseline_X[:40]))