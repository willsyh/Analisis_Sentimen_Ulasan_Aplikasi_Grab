from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.model_pipeline import Word2VecVectorizer
from src.pytorch_model import PyTorchClassifier


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Hasil_Labelling_Data_Rating.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "sentiment_pipeline.joblib"
METRICS_PATH = BASE_DIR / "data" / "model_metrics.csv"
CONFUSION_PATH = BASE_DIR / "data" / "confusion_matrix_best_model.csv"
REPORT_PATH = BASE_DIR / "data" / "classification_report_best_model.csv"


CLASSIFIERS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Support Vector Machine": LinearSVC(class_weight="balanced", random_state=42),
    "K-Nearest Neighbor": KNeighborsClassifier(n_neighbors=7),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=1),
    "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=42),
    "Neural Network": MLPClassifier(hidden_layer_sizes=(128,), max_iter=500, early_stopping=True, random_state=42),
    "PyTorch Deep Learning": PyTorchClassifier(input_dim=100, hidden_dim=128, epochs=50, patience=10),
}


def readable_path(path: Path) -> str:
    absolute = str(path.resolve())
    if os.name == "nt" and not absolute.startswith("\\\\?\\"):
        return "\\\\?\\" + absolute
    return absolute


def load_training_data(path: Path) -> tuple[pd.Series, pd.Series]:
    df = pd.read_csv(readable_path(path))
    required = {"stopword removal", "Sentiment"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset tidak memiliki kolom wajib: {', '.join(sorted(missing))}")

    data = df[["stopword removal", "Sentiment"]].dropna()
    data = data[data["Sentiment"].astype(str).str.strip().ne("")]
    return data["stopword removal"], data["Sentiment"].astype(str)


def build_pipeline(classifier) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "word2vec",
                Word2VecVectorizer(
                    vector_size=100,
                    window=5,
                    min_count=1,
                    sg=1,
                    workers=1,
                    epochs=20,
                    seed=42,
                ),
            ),
            ("classifier", classifier),
        ]
    )


def evaluate_model(name: str, pipeline: Pipeline, x_train, x_test, y_train, y_test) -> dict[str, object]:
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "pipeline": pipeline,
        "predictions": predictions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Word2Vec sentiment models for Grab reviews.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Path dataset labelling sentimen.")
    parser.add_argument("--sample", type=int, default=None, help="Optional sample size untuk eksperimen cepat.")
    args = parser.parse_args()

    x, y = load_training_data(args.data)
    if args.sample:
        sample_size = min(args.sample, len(x))
        sampled = pd.DataFrame({"text": x, "label": y}).sample(sample_size, random_state=42)
        x = sampled["text"]
        y = sampled["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    results = []
    for name, classifier in CLASSIFIERS.items():
        result = evaluate_model(name, build_pipeline(classifier), x_train, x_test, y_train, y_test)
        results.append(result)
        print(f"{name}: accuracy={result['Accuracy']:.4f}, f1={result['F1-Score']:.4f}")

    metrics_df = pd.DataFrame(
        [
            {key: value for key, value in result.items() if key not in {"pipeline", "predictions"}}
            for result in results
        ]
    ).sort_values("F1-Score", ascending=False)

    best = max(results, key=lambda item: item["F1-Score"])
    best_pipeline = best["pipeline"]
    best_predictions = best["predictions"]
    labels = sorted(y.unique())

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model_name": best["Model"],
            "pipeline": best_pipeline,
            "labels": labels,
            "metrics": {key: best[key] for key in ["Accuracy", "Precision", "Recall", "F1-Score"]},
        },
        readable_path(MODEL_PATH),
    )

    metrics_df.to_csv(readable_path(METRICS_PATH), index=False)
    confusion_df = pd.DataFrame(
        confusion_matrix(y_test, best_predictions, labels=labels),
        index=labels,
        columns=labels,
    )
    confusion_df.index.name = "Actual"
    confusion_df.to_csv(readable_path(CONFUSION_PATH))

    report_df = pd.DataFrame(classification_report(y_test, best_predictions, output_dict=True, zero_division=0)).T
    report_df.to_csv(readable_path(REPORT_PATH), index_label="Label")

    print(f"Best model: {best['Model']}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
