"""
Train fake-review GNN: load CSV from data/, build graph, train, report metrics.

Default dataset: data/yelpdata7.csv (Yelp-style columns).

Run from project root:
    python src/train.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from model import ReviewGCN


# =============================================================================
# yelpdata7.csv column mapping (first column in file is unnamed row/review index)
# =============================================================================
MAIN_CSV = "yelpdata7.csv"
# After load, the leading empty header becomes "Unnamed: 0" → renamed to:
REVIEW_ID_COL = "review_index"
USER_ID_COL = "user_id"
PRODUCT_ID_COL = "product_id"
TEXT_COL = "user_cotent"  # dropped after load to save RAM (not used as raw GNN features)
# Numeric node features (match yelpdata7.csv headers)
FEATURE_COLS = ["rating", "max_daily_count", "user_cotent_length"]
LABEL_COL = "label"  # 0 / 1 in yelpdata7

EDGE_SRC_COL = "src"
EDGE_DST_COL = "dst"


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_review_table(data_dir: Path, csv_name: str | None = None) -> pd.DataFrame:
    """
    Load yelpdata7.csv (or reviews.csv fallback).
    Drops TEXT_COL to avoid holding full review text in memory.
    """
    data_dir = Path(data_dir)
    name = csv_name or MAIN_CSV
    path = data_dir / name
    if not path.exists():
        fallback = data_dir / "reviews.csv"
        if fallback.exists():
            path = fallback
        else:
            raise FileNotFoundError(
                f"Missing {data_dir / name} (and no reviews.csv). "
                "Place yelpdata7.csv in data/."
            )

    read_kw = {"low_memory": False}
    try:
        df = pd.read_csv(path, on_bad_lines="skip", **read_kw)
    except TypeError:
        df = pd.read_csv(path, **read_kw)

    c0 = df.columns[0]
    if str(c0).startswith("Unnamed") or str(c0).strip() == "":
        df = df.rename(columns={c0: REVIEW_ID_COL})

    if TEXT_COL in df.columns:
        df = df.drop(columns=[TEXT_COL])

    return df


def load_edges_csv(data_dir: Path) -> pd.DataFrame | None:
    path = Path(data_dir) / "edges.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def load_users_csv(data_dir: Path) -> pd.DataFrame | None:
    path = Path(data_dir) / "users.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def _add_reverse_edges(edge_index: np.ndarray) -> np.ndarray:
    row = np.concatenate([edge_index[0], edge_index[1]])
    col = np.concatenate([edge_index[1], edge_index[0]])
    return np.stack([row, col], axis=0)


def _edges_chain_by_group(df: pd.DataFrame, group_col: str) -> np.ndarray:
    """
    For each group value, sort rows by index and link consecutive nodes.
    Scales as O(N); avoids cliques from all-pairs same-user/same-product edges.
    """
    if group_col not in df.columns:
        return np.zeros((2, 0), dtype=np.int64)
    rows, cols = [], []
    for _, g in df.groupby(group_col, sort=False):
        ix = np.sort(g.index.to_numpy(dtype=np.int64))
        for i in range(len(ix) - 1):
            rows.append(int(ix[i]))
            cols.append(int(ix[i + 1]))
    if not rows:
        return np.zeros((2, 0), dtype=np.int64)
    return np.array([rows, cols], dtype=np.int64)


def _edges_from_same_user_clique(df: pd.DataFrame) -> np.ndarray:
    """All-pairs within user — only for small datasets; avoid on Yelp-scale."""
    if USER_ID_COL not in df.columns:
        return np.zeros((2, 0), dtype=np.int64)
    groups = df.groupby(USER_ID_COL).indices
    rows, cols = [], []
    for _uid, idx_list in groups.items():
        idx = sorted(idx_list)
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                rows.append(idx[i])
                cols.append(idx[j])
    if not rows:
        return np.zeros((2, 0), dtype=np.int64)
    return np.array([rows, cols], dtype=np.int64)


def _edges_knn(features: np.ndarray, k: int = 5) -> np.ndarray:
    n = features.shape[0]
    if n <= 1:
        return np.zeros((2, 0), dtype=np.int64)
    k = min(k, n - 1)
    adj = kneighbors_graph(features, n_neighbors=k, mode="connectivity", include_self=False)
    adj = adj.maximum(adj.T)
    edge_index = np.array(adj.nonzero())
    return edge_index.astype(np.int64)


def _concat_edges(*parts: np.ndarray) -> np.ndarray:
    arrs = [p for p in parts if p.size > 0]
    if not arrs:
        return np.zeros((2, 0), dtype=np.int64)
    return np.concatenate(arrs, axis=1)


def build_graph(
    data_path: str | Path,
    csv_name: str | None = None,
    max_rows: int | None = None,
    use_knn_fallback: bool = False,
    knn_k: int = 5,
    yelp_edge_mode: str = "chain",
) -> Data:
    """
    Build PyG Data from yelpdata7-style CSV.

    yelp_edge_mode:
      - "chain" (default): user-chain + product-chain (scalable for large CSVs)
      - "clique_user": all-pairs per user (small data only)
      - "knn": kNN on features only (no user/product edges unless edges.csv)
    """
    data_path = Path(data_path)
    df = load_review_table(data_path, csv_name=csv_name)
    df = df.reset_index(drop=True)

    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing feature columns {missing}. Edit FEATURE_COLS in train.py.")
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

    review_id_to_idx: dict = {}
    if REVIEW_ID_COL in df.columns:
        for i, r in enumerate(df[REVIEW_ID_COL].values):
            review_id_to_idx[r] = i
            try:
                review_id_to_idx[int(r)] = i
            except (TypeError, ValueError):
                pass

    x_np = df[FEATURE_COLS].values.astype(np.float32)
    y_np = df[LABEL_COL].values.astype(np.int64)
    # map labels to contiguous class indices if needed
    uniq = np.unique(y_np)
    if len(uniq) != 2:
        raise ValueError(f"Expected 2 label values; got {uniq[:10]}...")
    if set(uniq.tolist()) != {0, 1}:
        m = {v: i for i, v in enumerate(sorted(uniq.tolist()))}
        y_np = np.array([m[v] for v in y_np], dtype=np.int64)

    x = torch.tensor(x_np, dtype=torch.float32)
    y = torch.tensor(y_np, dtype=torch.long)
    n = len(df)

    def _resolve_node_id(v):
        if v in review_id_to_idx:
            return review_id_to_idx[v]
        try:
            iv = int(v)
            if iv in review_id_to_idx:
                return review_id_to_idx[iv]
            if 0 <= iv < n:
                return iv
        except (TypeError, ValueError):
            pass
        raise ValueError(f"Unknown node {v!r} in edges.csv.")

    edge_df = load_edges_csv(data_path)
    if edge_df is not None:
        if EDGE_SRC_COL not in edge_df.columns or EDGE_DST_COL not in edge_df.columns:
            raise ValueError(f"edges.csv needs '{EDGE_SRC_COL}' and '{EDGE_DST_COL}'.")
        src = np.array([_resolve_node_id(s) for s in edge_df[EDGE_SRC_COL].values], dtype=np.int64)
        dst = np.array([_resolve_node_id(d) for d in edge_df[EDGE_DST_COL].values], dtype=np.int64)
        edge_index = np.stack([src, dst], axis=0)
    elif yelp_edge_mode == "knn":
        edge_index = _edges_knn(df[FEATURE_COLS].values.astype(np.float64), k=knn_k)
    elif yelp_edge_mode == "clique_user":
        edge_index = _edges_from_same_user_clique(df)
        if use_knn_fallback and edge_index.size == 0:
            edge_index = _edges_knn(df[FEATURE_COLS].values.astype(np.float64), k=knn_k)
    else:
        # default "chain": same-user and same-product sequential links
        eu = _edges_chain_by_group(df, USER_ID_COL)
        ep = _edges_chain_by_group(df, PRODUCT_ID_COL)
        edge_index = _concat_edges(eu, ep)
        if edge_index.size == 0 and use_knn_fallback:
            edge_index = _edges_knn(df[FEATURE_COLS].values.astype(np.float64), k=knn_k)

    if edge_index.size == 0:
        loops = np.arange(n, dtype=np.int64)
        edge_index = np.stack([loops, loops], axis=0)
    else:
        edge_index = _add_reverse_edges(edge_index)

    edge_index = torch.tensor(edge_index, dtype=torch.long)

    g = nx.Graph()
    g.add_nodes_from(range(n))
    ei = edge_index.numpy()
    for k in range(ei.shape[1]):
        g.add_edge(int(ei[0, k]), int(ei[1, k]))
    print(
        f"Graph: {n} nodes, {g.number_of_edges()} undirected edges, "
        f"{nx.number_connected_components(g)} connected component(s)"
    )

    users_df = load_users_csv(data_path)
    data = Data(x=x, edge_index=edge_index, y=y)
    data.num_nodes = n
    if users_df is not None:
        data.users_shape = torch.tensor([len(users_df)], dtype=torch.long)

    return data


def train_loop(
    data: Data,
    train_mask: torch.Tensor,
    test_mask: torch.Tensor,
    epochs: int = 100,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    hidden_channels: int = 64,
    device: str | None = None,
    log_every: int = 20,
) -> tuple[list[float], ReviewGCN]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = ReviewGCN(
        in_channels=data.x.size(1),
        hidden_channels=hidden_channels,
        num_classes=2,
        num_layers=3,
    ).to(device)
    data = data.to(device)
    train_mask = train_mask.to(device)
    test_mask = test_mask.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses: list[float] = []

    model.train()
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[train_mask], data.y[train_mask])
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        if log_every > 0 and (epoch % log_every == 0 or epoch == 1):
            print(f"  epoch {epoch:4d}  loss {loss.item():.4f}")

    return losses, model


@torch.no_grad()
def evaluate(
    model: ReviewGCN,
    data: Data,
    mask: torch.Tensor,
    device: str | None = None,
) -> tuple[float, float, float, float]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    data = data.to(device)
    mask = mask.to(device)
    out = model(data.x, data.edge_index)
    pred = out[mask].argmax(dim=1).cpu().numpy()
    true = data.y[mask].cpu().numpy()

    acc = accuracy_score(true, pred)
    prec = precision_score(true, pred, average="binary", pos_label=1, zero_division=0)
    rec = recall_score(true, pred, average="binary", pos_label=1, zero_division=0)
    f1 = f1_score(true, pred, average="binary", pos_label=1, zero_division=0)
    return acc, prec, rec, f1


def plot_loss(losses: list[float], out_path: Path) -> None:
    plt.figure(figsize=(6, 4))
    plt.plot(losses, label="train loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Training loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"Saved loss plot to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fake-review GNN (yelpdata7.csv)")
    parser.add_argument("--data-dir", type=str, default=None, help="Folder containing CSV (default: ./data)")
    parser.add_argument("--csv", type=str, default=None, help=f"CSV filename (default: {MAIN_CSV})")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row cap for quick tests")
    parser.add_argument(
        "--edge-mode",
        type=str,
        default="chain",
        choices=["chain", "clique_user", "knn"],
        help="chain=user+product chains (default, scalable); clique_user=all pairs per user; knn=feature kNN",
    )
    parser.add_argument("--knn-k", type=int, default=5, help="k for --edge-mode knn")
    parser.add_argument("--hidden", type=int, default=64, help="GCN hidden width")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--log-every", type=int, default=20, help="Print every N epochs (0 = never)")
    args = parser.parse_args()

    root = _project_root()
    data_dir = Path(args.data_dir) if args.data_dir else root / "data"

    print("Loading graph from", data_dir.resolve())
    data = build_graph(
        data_dir,
        csv_name=args.csv,
        max_rows=args.max_rows,
        use_knn_fallback=True,
        knn_k=args.knn_k,
        yelp_edge_mode=args.edge_mode,
    )

    n = data.y.size(0)
    indices = np.arange(n)
    labels = data.y.numpy()
    try:
        train_idx, test_idx = train_test_split(
            indices,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=labels,
        )
    except ValueError:
        train_idx, test_idx = train_test_split(
            indices,
            test_size=args.test_size,
            random_state=args.seed,
        )

    scaler = StandardScaler()
    scaler.fit(data.x[train_idx].numpy())
    data.x = torch.tensor(scaler.transform(data.x.numpy()), dtype=torch.float32)

    train_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)
    train_mask[train_idx] = True
    test_mask[test_idx] = True

    print(f"Nodes: {n}, directed edge entries: {data.edge_index.size(1)}")
    print("Training...")
    losses, model = train_loop(
        data,
        train_mask,
        test_mask,
        epochs=args.epochs,
        lr=args.lr,
        hidden_channels=args.hidden,
        log_every=args.log_every,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loss_final = losses[-1]
    acc, prec, rec, f1 = evaluate(model, data, test_mask, device=device)

    print("\n--- Results (test set) ---")
    print(f"final train loss: {train_loss_final:.4f}")
    print(f"accuracy:  {acc:.4f}")
    print(f"precision: {prec:.4f}")
    print(f"recall:    {rec:.4f}")
    print(f"F1 score:  {f1:.4f}")

    plot_loss(losses, root / "training_loss.png")


if __name__ == "__main__":
    main()
