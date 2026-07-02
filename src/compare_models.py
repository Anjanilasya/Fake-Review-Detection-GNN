"""
Compare GNN vs baseline models on the same dataset split.

Run from project root:
    python src/compare_models.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from baseline import load_tabular_dataset, run_baselines
from train import MAIN_CSV, build_graph, evaluate, train_loop


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _print_row(name: str, m: dict[str, float]) -> None:
    print(
        f"{name:<22} "
        f"{m['accuracy']:.4f}    {m['precision']:.4f}    {m['recall']:.4f}    {m['f1']:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare GNN and baseline models")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--csv", type=str, default=None, help=f"Default: {MAIN_CSV}")
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--edge-mode", type=str, default="chain", choices=["chain", "clique_user", "knn"])
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()

    root = _project_root()
    data_dir = Path(args.data_dir) if args.data_dir else root / "data"

    # Build tabular matrix for baseline and split indices once.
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

    # Baselines on the shared split.
    baseline_results = run_baselines(X, y, train_idx, test_idx)

    # Build graph and run GNN on same split indices.
    data = build_graph(
        data_dir,
        csv_name=args.csv,
        max_rows=args.max_rows,
        use_knn_fallback=True,
        knn_k=args.knn_k,
        yelp_edge_mode=args.edge_mode,
    )
    if data.y.size(0) != n:
        raise RuntimeError(
            "Row mismatch between baseline and graph preprocessing. "
            "Please ensure same CSV and cleaning rules."
        )

    scaler = StandardScaler()
    scaler.fit(data.x[train_idx].numpy())
    data.x = torch.tensor(scaler.transform(data.x.numpy()), dtype=torch.float32)

    train_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)
    train_mask[train_idx] = True
    test_mask[test_idx] = True

    print(f"Rows: {n}  train: {len(train_idx)}  test: {len(test_idx)}")
    print("Training GNN...")
    losses, gnn_model = train_loop(
        data,
        train_mask,
        test_mask,
        epochs=args.epochs,
        lr=args.lr,
        hidden_channels=args.hidden,
        log_every=args.log_every,
    )
    _ = losses
    gnn_acc, gnn_prec, gnn_rec, gnn_f1 = evaluate(gnn_model, data, test_mask)
    gnn_metrics = {
        "accuracy": gnn_acc,
        "precision": gnn_prec,
        "recall": gnn_rec,
        "f1": gnn_f1,
    }

    print("\n=== Test Metrics Comparison ===")
    print("model                   accuracy    precision    recall    f1")
    print("-" * 66)
    _print_row("GNN (GCN)", gnn_metrics)
    _print_row("Baseline: LogisticReg", baseline_results["logistic_regression"])
    _print_row("Baseline: RandomForest", baseline_results["random_forest"])


if __name__ == "__main__":
    main()
