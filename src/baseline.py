"""
Baseline models for fake review detection on yelpdata7.csv.

Run from project root:
    python src/baseline.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from train import FEATURE_COLS, LABEL_COL, MAIN_CSV, REVIEW_ID_COL, load_review_table


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_tabular_dataset(
    data_dir: str | Path,
    csv_name: str | None = None,
    max_rows: int | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Load and clean the same dataset used by the GNN pipeline.
    Returns X, y, and the cleaned dataframe for debugging.
    """
    df = load_review_table(Path(data_dir), csv_name=csv_name).reset_index(drop=True)

    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing feature columns {missing}.")
    if LABEL_COL not in df.columns:
        raise ValueError(f"CSV must contain '{LABEL_COL}'.")

    for c in FEATURE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors="coerce")
    df = df.dropna(subset=FEATURE_COLS + [LABEL_COL]).reset_index(drop=True)

    if max_rows is not None and len(df) > max_rows:
        df = df.iloc[:max_rows].reset_index(drop=True)

    if REVIEW_ID_COL in df.columns:
        df = df.sort_values(REVIEW_ID_COL).reset_index(drop=True)

    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df[LABEL_COL].values.astype(np.int64)

    # map to {0, 1} if needed
    uniq = np.unique(y)
    if len(uniq) != 2:
        raise ValueError(f"Expected 2 label values; got {uniq[:10]}...")
    if set(uniq.tolist()) != {0, 1}:
        m = {v: i for i, v in enumerate(sorted(uniq.tolist()))}
        y = np.array([m[v] for v in y], dtype=np.int64)

    return X, y, df


def _calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
    }


def run_baselines(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, dict[str, float]]:
    """
    Fit baseline models on the same split.
    """
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_idx])
    X_test = scaler.transform(X[test_idx])
    y_train = y[train_idx]
    y_test = y[test_idx]

    results: dict[str, dict[str, float]] = {}

    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    results["logistic_regression"] = _calc_metrics(y_test, lr_pred)

    rf = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    results["random_forest"] = _calc_metrics(y_test, rf_pred)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tabular baseline models")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--csv", type=str, default=None, help=f"Default: {MAIN_CSV}")
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    root = _project_root()
    data_dir = Path(args.data_dir) if args.data_dir else root / "data"

    X, y, _ = load_tabular_dataset(data_dir, csv_name=args.csv, max_rows=args.max_rows)
    n = len(y)
    indices = np.arange(n)
    try:
        train_idx, test_idx = train_test_split(
            indices,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=y,
        )
    except ValueError:
        train_idx, test_idx = train_test_split(
            indices,
            test_size=args.test_size,
            random_state=args.seed,
        )

    results = run_baselines(X, y, train_idx, test_idx)

    print(f"Rows: {n}  train: {len(train_idx)}  test: {len(test_idx)}")
    print("\n--- Baseline results (test set) ---")
    for name, m in results.items():
        print(f"[{name}]")
        print(f"  accuracy:  {m['accuracy']:.4f}")
        print(f"  precision: {m['precision']:.4f}")
        print(f"  recall:    {m['recall']:.4f}")
        print(f"  F1 score:  {m['f1']:.4f}")


if __name__ == "__main__":
    main()
