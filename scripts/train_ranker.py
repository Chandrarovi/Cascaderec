"""
train_ranker.py — Stage 2 of CascadeRec: train a LightGBM ranker on top of
the Stage-1 (two-tower + FAISS) candidates.

Why a second stage at all? Stage 1's job is to be fast and not miss good
items — it doesn't need to get the *order* perfectly right. Stage 2 takes
the ~300 candidates Stage 1 already narrowed things down to, and re-scores
them precisely using richer signals (popularity, genre match, retrieval
rank) that would have been too expensive to compute for the entire catalog.

For each user in the validation set, we retrieve their Stage-1 candidates,
label the item they actually watched next as positive (1) and the rest as
negative (0), and train a LightGBM LambdaMART ranker (the standard
learning-to-rank objective — it directly optimizes ranking quality, not
just classification accuracy) on engineered features per (user, candidate)
pair.

Usage:
    python scripts/train_ranker.py --checkpoint models/two_tower_best.pt \
                                    --data_dir data/processed \
                                    --index_dir models --n_candidates 300
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import faiss
import lightgbm as lgb

from model import TwoTowerModel
from features import build_features, FEATURE_NAMES


def load_everything(checkpoint_path, data_dir, index_dir, device):
    data_dir = Path(data_dir)
    index_dir = Path(index_dir)

    with open(data_dir / "mappings.json") as f:
        mappings = json.load(f)
    genre_matrix = np.load(data_dir / "genre_matrix.npy")
    genre_matrix_t = torch.tensor(genre_matrix, dtype=torch.float32, device=device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt["config"]
    model = TwoTowerModel(
        num_users=mappings["num_users"], num_items=mappings["num_items"],
        num_genres=mappings["num_genres"], emb_dim=cfg["emb_dim"],
        hidden_dims=tuple(cfg["hidden_dims"]), output_dim=cfg["output_dim"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    index = faiss.read_index(str(index_dir / "item_index.faiss"))

    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")

    return model, mappings, genre_matrix_t, index, train_df, val_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/two_tower_best.pt")
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--index_dir", default="models")
    ap.add_argument("--n_candidates", type=int, default=300)
    ap.add_argument("--out_path", default="models/ranker_lightgbm.txt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, mappings, genre_matrix_t, index, train_df, val_df = load_everything(
        args.checkpoint, args.data_dir, args.index_dir, device
    )
    genre_matrix = genre_matrix_t.cpu().numpy()
    num_items = mappings["num_items"]

    # item popularity from train interactions (normalized 0-1)
    pop_counts = train_df["item_idx"].value_counts()
    item_popularity = np.zeros(num_items, dtype=np.float32)
    item_popularity[pop_counts.index.values] = pop_counts.values
    item_popularity = item_popularity / item_popularity.max()

    user_hist = train_df.groupby("user_idx")["item_idx"].apply(list).to_dict()
    exclude_items = {u: set(items) for u, items in user_hist.items()}
    val_lookup = dict(zip(val_df["user_idx"], val_df["item_idx"]))

    rows_X, rows_y, group_sizes = [], [], []

    with torch.no_grad():
        for user_idx, true_item in val_lookup.items():
            hist_items = user_hist.get(user_idx, [])
            if not hist_items:
                continue
            user_genre_pref = genre_matrix[hist_items].mean(axis=0)

            u_idx_t = torch.tensor([user_idx], dtype=torch.long, device=device)
            u_emb = model.user_forward(u_idx_t).cpu().numpy().astype("float32")

            sims, cand_idx = index.search(u_emb, args.n_candidates)
            sims, cand_idx = sims[0], cand_idx[0]

            seen = exclude_items.get(user_idx, set())
            mask = np.array([c not in seen for c in cand_idx])
            cand_idx, sims = cand_idx[mask], sims[mask]

            if true_item not in cand_idx:
                # keep the positive in the candidate set so the ranker has
                # something to learn from, even if Stage 1 ranked it low
                cand_idx = np.append(cand_idx, true_item)
                true_emb = np.load(Path(args.index_dir) / "item_embeddings.npy")[true_item]
                sims = np.append(sims, float(u_emb[0] @ true_emb))

            feats = build_features(user_idx, cand_idx, sims, item_popularity,
                                    user_genre_pref, genre_matrix)
            labels = (cand_idx == true_item).astype(np.float32)

            rows_X.append(feats)
            rows_y.append(labels)
            group_sizes.append(len(cand_idx))

    X = np.vstack(rows_X)
    y = np.concatenate(rows_y)

    print(f"Built {len(X)} (user, candidate) training rows from {len(group_sizes)} users.")

    train_data = lgb.Dataset(X, label=y, group=group_sizes, feature_name=FEATURE_NAMES)

    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [10],
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "verbose": -1,
    }

    booster = lgb.train(params, train_data, num_boost_round=200)
    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(args.out_path)
    print(f"Saved LightGBM ranker to {args.out_path}")

    importance = dict(zip(FEATURE_NAMES, booster.feature_importance()))
    print("Feature importance:", importance)
    print("\nNext step: python scripts/evaluate.py   (compares Stage 1 alone vs Stage 1+2)")


if __name__ == "__main__":
    main()
