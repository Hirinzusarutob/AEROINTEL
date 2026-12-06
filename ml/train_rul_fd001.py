
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")

# ============================================================
# AEROINTEL - NASA C-MAPSS FD001 RUL MODEL
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(r"C:\Users\sudha\Downloads\archive (1)\CMaps")
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "aerointel_fd001_rul.joblib"

# Dataset structure: 26 columns
COLUMNS = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

FEATURES = (
    ["cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def load_data():
    print("\n[1/6] Loading FD001 dataset...")

    train_path = DATA_DIR / "train_FD001.txt"
    test_path = DATA_DIR / "test_FD001.txt"
    rul_path = DATA_DIR / "RUL_FD001.txt"

    for path in [train_path, test_path, rul_path]:
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset file: {path}")

    train = pd.read_csv(
        train_path,
        sep=r"\s+",
        header=None,
        names=COLUMNS
    )

    test = pd.read_csv(
        test_path,
        sep=r"\s+",
        header=None,
        names=COLUMNS
    )

    rul = pd.read_csv(
        rul_path,
        header=None,
        names=["RUL"]
    )

    if train.isnull().any().any() or test.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if test["engine_id"].nunique() != len(rul):
        raise ValueError(
            "Test engine count does not match the RUL target count."
        )

    print("Training records:", len(train))
    print("Testing records:", len(test))
    print("Training engines:", train["engine_id"].nunique())
    print("Testing engines:", test["engine_id"].nunique())

    return train, test, rul


def prepare_training_data(train):
    print("\n[2/6] Preparing RUL targets...")

    data = train.copy()

    # RUL = final engine cycle - current cycle
    final_cycles = data.groupby("engine_id")["cycle"].max()

    data["RUL"] = (
        data["engine_id"].map(final_cycles) - data["cycle"]
    )

    X = data[FEATURES]
    y = data["RUL"]
    groups = data["engine_id"]

    print("Training feature count:", len(FEATURES))
    print("Training samples:", len(X))
    print("RUL range:", int(y.min()), "to", int(y.max()))

    return X, y, groups


def evaluate_model(model, X, y, title):
    predictions = model.predict(X)
    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(y, predictions)
    rmse = np.sqrt(mean_squared_error(y, predictions))
    r2 = r2_score(y, predictions)

    print(f"\n{title}")
    print("-" * 55)
    print(f"MAE:  {mae:.3f} cycles")
    print(f"RMSE: {rmse:.3f} cycles")
    print(f"R2:   {r2:.4f}")

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2)
    }


def train_and_validate(X, y, groups):
    print("\n[3/6] Creating engine-wise validation split...")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, val_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]

    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]

    print("Training engines:", groups.iloc[train_idx].nunique())
    print("Validation engines:", groups.iloc[val_idx].nunique())

    print("\n[4/6] Training Random Forest...")

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=18,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features=0.8,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    metrics = evaluate_model(
        model,
        X_val,
        y_val,
        "ENGINE-WISE VALIDATION RESULTS"
    )

    return metrics


def train_final_model(X, y):
    print("\n[5/6] Training final model on all FD001 engines...")

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=18,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features=0.8,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X, y)

    return model


def evaluate_official_test(model, test, rul):
    print("\n[6/6] Evaluating official FD001 test engines...")

    # Use the last observed cycle for each test engine.
    latest = (
        test.sort_values(["engine_id", "cycle"])
        .groupby("engine_id")
        .tail(1)
        .sort_values("engine_id")
        .reset_index(drop=True)
    )

    X_test = latest[FEATURES]

    actual_rul = rul["RUL"].to_numpy()

    predicted_rul = np.maximum(
        model.predict(X_test),
        0
    )

    if len(actual_rul) != len(predicted_rul):
        raise ValueError("Test prediction and RUL counts do not match.")

    metrics = evaluate_model(
        model,
        X_test,
        pd.Series(actual_rul),
        "OFFICIAL FD001 TEST RESULTS"
    )

    # Recalculate metrics using the predictions already generated.
    metrics["MAE"] = float(
        mean_absolute_error(actual_rul, predicted_rul)
    )
    metrics["RMSE"] = float(
        np.sqrt(mean_squared_error(actual_rul, predicted_rul))
    )
    metrics["R2"] = float(
        r2_score(actual_rul, predicted_rul)
    )

    results = pd.DataFrame({
        "engine_id": latest["engine_id"],
        "last_observed_cycle": latest["cycle"],
        "actual_RUL": actual_rul,
        "predicted_RUL": np.round(predicted_rul, 2),
        "absolute_error": np.round(
            np.abs(actual_rul - predicted_rul), 2
        )
    })

    results.to_csv(
        REPORT_DIR / "fd001_test_predictions.csv",
        index=False
    )

    return metrics, results


def main():
    print("=" * 65)
    print("       AEROINTEL - ENGINE HEALTH INTELLIGENCE")
    print("       NASA C-MAPSS FD001 RUL PREDICTION")
    print("=" * 65)

    train, test, rul = load_data()

    X, y, groups = prepare_training_data(train)

    validation_metrics = train_and_validate(
        X, y, groups
    )

    final_model = train_final_model(X, y)

    test_metrics, results = evaluate_official_test(
        final_model, test, rul
    )

    artifact = {
        "model": final_model,
        "features": FEATURES,
        "dataset": "NASA C-MAPSS FD001",
        "target": "Remaining Useful Life (cycles)",
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics
    }

    joblib.dump(artifact, MODEL_PATH)

    report = {
        "dataset": "NASA C-MAPSS FD001",
        "model": "RandomForestRegressor",
        "target": "RUL in cycles",
        "validation": validation_metrics,
        "official_test": test_metrics,
        "training_records": int(len(train)),
        "training_engines": int(train["engine_id"].nunique()),
        "test_engines": int(test["engine_id"].nunique())
    }

    with open(
        REPORT_DIR / "fd001_model_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\nSAMPLE ENGINE PREDICTIONS")
    print("-" * 65)
    print(results.head(10).to_string(index=False))

    print("\nMODEL SAVED:", MODEL_PATH)
    print("PREDICTIONS SAVED:", REPORT_DIR / "fd001_test_predictions.csv")
    print("METRICS SAVED:", REPORT_DIR / "fd001_model_metrics.json")

    print("\n" + "=" * 65)
    print("AEROINTEL FD001 TRAINING COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
