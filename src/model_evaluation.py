from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_loader import load_csv_data


EXPECTED_MODELS = [
    "Logistic Regression",
    "Support Vector Machine",
    "K-Nearest Neighbor",
    "Naive Bayes",
    "Random Forest",
    "Decision Tree",
    "Neural Network",
    "PyTorch Deep Learning",
]

METRIC_COLUMNS = ["Accuracy", "Precision", "Recall", "F1-Score"]


def _standardize_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "model": "Model",
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1-Score",
        "f1_score": "F1-Score",
        "f1-score": "F1-Score",
    }
    result = df.rename(columns={col: rename_map.get(col.lower(), col) for col in df.columns})
    required = ["Model", *METRIC_COLUMNS]
    if not set(required).issubset(result.columns):
        return pd.DataFrame()
    result = result[required].copy()
    for column in METRIC_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result.dropna(subset=METRIC_COLUMNS, how="all")


def get_model_metrics(data_dir: Path) -> pd.DataFrame:
    candidates = [
        data_dir / "model_metrics.csv",
        data_dir / "hasil_evaluasi_model.csv",
        data_dir / "model_performance.csv",
    ]
    for path in candidates:
        df = load_csv_data(str(path))
        if not df.empty:
            standardized = _standardize_metric_columns(df)
            if not standardized.empty:
                return standardized
    return pd.DataFrame(columns=["Model", *METRIC_COLUMNS])


def get_best_model(metrics_df: pd.DataFrame) -> pd.Series | None:
    if metrics_df.empty:
        return None
    sort_column = "F1-Score" if "F1-Score" in metrics_df.columns else "Accuracy"
    return metrics_df.sort_values(sort_column, ascending=False).iloc[0]


def get_confusion_matrix(data_dir: Path) -> pd.DataFrame:
    candidates = [
        data_dir / "confusion_matrix_best_model.csv",
        data_dir / "confusion_matrix.csv",
    ]
    for path in candidates:
        df = load_csv_data(str(path))
        if not df.empty:
            if df.columns[0].lower() in {"actual", "label", "sentiment"}:
                df = df.set_index(df.columns[0])
            return df
    return pd.DataFrame()


def get_classification_report(data_dir: Path) -> pd.DataFrame:
    candidates = [
        data_dir / "classification_report_best_model.csv",
        data_dir / "classification_report.csv",
    ]
    for path in candidates:
        df = load_csv_data(str(path))
        if not df.empty:
            return df
    return pd.DataFrame()

