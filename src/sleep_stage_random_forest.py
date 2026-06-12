from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split


FEATURE_COLUMNS = ["Time", "CBT"]
TARGET_COLUMN = "Sleep Depth"
CLASS_LABELS = [1, 2, 3, 4]


@dataclass(frozen=True)
class DatasetConfig:
    sex: str
    input_file: Path
    model_file: Path
    confusion_matrix_file: Path


DATASETS = {
    "male": DatasetConfig(
        sex="male",
        input_file=Path("data/processed/ALLMALE.xlsx"),
        model_file=Path("models/male_random_forest_model.joblib"),
        confusion_matrix_file=Path("figures/male_confusion_matrix.png"),
    ),
    "female": DatasetConfig(
        sex="female",
        input_file=Path("data/processed/AllFEMALE.xlsx"),
        model_file=Path("models/female_random_forest_model.joblib"),
        confusion_matrix_file=Path("figures/female_confusion_matrix.png"),
    ),
}


DEFAULT_PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 4, 8],
}


def load_dataset(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_excel(path)
    missing = [col for col in [*FEATURE_COLUMNS, TARGET_COLUMN] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing}. Available columns: {list(df.columns)}")

    data = df[[*FEATURE_COLUMNS, TARGET_COLUMN]].copy()
    for col in FEATURE_COLUMNS:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data[TARGET_COLUMN] = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    data = data.dropna(subset=[*FEATURE_COLUMNS, TARGET_COLUMN])

    features = data[FEATURE_COLUMNS]
    target = data[TARGET_COLUMN].astype(int)
    return features, target


def train_model(
    features: pd.DataFrame,
    target: pd.Series,
    *,
    test_size: float,
    random_state: int,
    cv: int,
    n_jobs: int | None,
) -> tuple[RandomForestClassifier, dict[str, object], pd.DataFrame, pd.Series, np.ndarray]:
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )

    search = GridSearchCV(
        RandomForestClassifier(random_state=random_state),
        DEFAULT_PARAM_GRID,
        cv=cv,
        scoring="accuracy",
        n_jobs=n_jobs,
    )
    search.fit(x_train, y_train)

    best_model = RandomForestClassifier(random_state=random_state, **search.best_params_)
    best_model.fit(x_train, y_train)
    y_pred = best_model.predict(x_test)
    return best_model, search.best_params_, x_test, y_test, y_pred


def plot_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray, output_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set(
        xticks=np.arange(len(CLASS_LABELS)),
        yticks=np.arange(len(CLASS_LABELS)),
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        xlabel="Predicted sleep stage",
        ylabel="True sleep stage",
    )

    threshold = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def evaluate(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, object]:
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    with np.errstate(divide="ignore", invalid="ignore"):
        class_accuracy = np.divide(cm.diagonal(), cm.sum(axis=1), where=cm.sum(axis=1) != 0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "classification_report": classification_report(y_true, y_pred, labels=CLASS_LABELS, zero_division=0),
        "confusion_matrix": cm,
        "class_accuracy": class_accuracy,
    }


def run_training(config: DatasetConfig, args: argparse.Namespace) -> None:
    features, target = load_dataset(config.input_file)
    model, best_params, _x_test, y_test, y_pred = train_model(
        features,
        target,
        test_size=args.test_size,
        random_state=args.random_state,
        cv=args.cv,
        n_jobs=args.n_jobs,
    )

    metrics = evaluate(y_test, y_pred)
    plot_confusion_matrix(y_test, y_pred, config.confusion_matrix_file)

    config.model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.model_file)

    print(f"===== {config.sex} model =====")
    print(f"Input file: {config.input_file}")
    print(f"Rows used: {len(features)}")
    print(f"Best parameters: {best_params}")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print("Classification report:")
    print(metrics["classification_report"])
    print("Confusion matrix:")
    print(metrics["confusion_matrix"])
    for label, acc in zip(CLASS_LABELS, metrics["class_accuracy"]):
        print(f"Class {label} accuracy: {acc:.3f}")
    print(f"Saved model: {config.model_file}")
    print(f"Saved confusion matrix: {config.confusion_matrix_file}")


def predict(model_path: Path, time: float, cbt: float) -> int:
    model = joblib.load(model_path)
    features = pd.DataFrame([[time, cbt]], columns=FEATURE_COLUMNS)
    return int(model.predict(features)[0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Random forest sleep staging from core body temperature rhythm.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train and evaluate sleep staging models.")
    train.add_argument("--sex", choices=["male", "female", "both"], default="both")
    train.add_argument("--test-size", type=float, default=0.2)
    train.add_argument("--random-state", type=int, default=42)
    train.add_argument("--cv", type=int, default=5)
    train.add_argument("--n-jobs", type=int, default=None)
    train.add_argument("--male-file", type=Path, default=DATASETS["male"].input_file)
    train.add_argument("--female-file", type=Path, default=DATASETS["female"].input_file)

    pred = subparsers.add_parser("predict", help="Predict sleep stage from a saved model.")
    pred.add_argument("--model", type=Path, required=True)
    pred.add_argument("--time", type=float, required=True)
    pred.add_argument("--cbt", type=float, required=True)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.command == "predict":
        stage = predict(args.model, args.time, args.cbt)
        print(stage)
        return

    datasets = {
        "male": DatasetConfig("male", args.male_file, DATASETS["male"].model_file, DATASETS["male"].confusion_matrix_file),
        "female": DatasetConfig("female", args.female_file, DATASETS["female"].model_file, DATASETS["female"].confusion_matrix_file),
    }

    selected = ["male", "female"] if args.sex == "both" else [args.sex]
    for sex in selected:
        run_training(datasets[sex], args)


if __name__ == "__main__":
    main()
