"""
recommend.py — End-to-end CascadeRec inference for a single user: runs all
three stages in sequence (FAISS retrieval -> LightGBM ranking -> MMR
re-ranking) and prints the final recommended movie titles.

Usage:
    python scripts/recommend.py --user_id 123 --top_k 10
    python scripts/recommend.py --user_id 123 --skip_ranker   # Stage 1 only, for comparison
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import faiss

from model import TwoTowerModel
from features import build_features
from rerank import mmr_rerank

try:
    import lightgbm as lgb
except ImportError:
    lgb = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user_id", type=int, required=True,
                     help="Raw MovieLens user_id (not the internal index)")
    ap.add_argument("--checkpoint", default="models/two_tower_best.pt")
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--index_dir", default="models")
    ap.add_argument("--ranker_path", default="models/ranker_lightgbm.txt")
    ap.add_argument("--n_candidates", type=int, default=300)
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--mmr_lambda", type=float, default=0.7)
    ap.add_argument("--skip_ranker", action="store_true",
                     help="Show raw Stage-1 retrieval only, skip Stage 2/3")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    index_dir = Path(args.index_dir)

    with open(data_dir / "mappings.json") as f:
        mappings = json.load(f)
    user_key = str(args.user_id)
    if user_key not in mappings["user2idx"]:
        raise SystemExit(f"user_id {args.user_id} not found in training data mappings.")
    user_idx = mappings["user2idx"][user_key]

    genre_matrix = np.load(data_dir / "genre_matrix.npy")
    item_lookup = pd.read_csv(data_dir / "item_lookup.csv")
    train_df = pd.read_csv(data_dir / "train.csv")

    ckpt = torch.load(args.checkpoint, map_location=device)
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
    item_embeddings = np.load(index_dir / "item_embeddings.npy")

    seen = set(train_df[train_df["user_idx"] == user_idx]["item_idx"].tolist())

    with torch.no_grad():
        u_idx_t = torch.tensor([user_idx], dtype=torch.long, device=device)
        u_emb = model.user_forward(u_idx_t).cpu().numpy().astype("float32")

    # ---- Stage 1: candidate retrieval ----
    sims, cand_idx = index.search(u_emb, args.n_candidates)
    sims, cand_idx = sims[0], cand_idx[0]
    mask = np.array([c not in seen for c in cand_idx])
    cand_idx, sims = cand_idx[mask], sims[mask]

    if args.skip_ranker or lgb is None or not Path(args.ranker_path).exists():
        final_idx = cand_idx[: args.top_k]
        stage_used = "Stage 1 only (retrieval similarity)"
    else:
        # ---- Stage 2: precise ranking ----
        pop_counts = train_df["item_idx"].value_counts()
        item_popularity = np.zeros(mappings["num_items"], dtype=np.float32)
        item_popularity[pop_counts.index.values] = pop_counts.values
        item_popularity = item_popularity / item_popularity.max()

        hist_items = train_df[train_df["user_idx"] == user_idx]["item_idx"].tolist()
        user_genre_pref = (genre_matrix[hist_items].mean(axis=0)
                            if hist_items else np.zeros(genre_matrix.shape[1]))

        feats = build_features(user_idx, cand_idx, sims, item_popularity,
                                user_genre_pref, genre_matrix)
        booster = lgb.Booster(model_file=args.ranker_path)
        rank_scores = booster.predict(feats)

        order = np.argsort(-rank_scores)
        cand_idx, rank_scores = cand_idx[order], rank_scores[order]

        # ---- Stage 3: diversity re-ranking ----
        final_idx = mmr_rerank(cand_idx[:100], rank_scores[:100], item_embeddings,
                                top_k=args.top_k, lambda_param=args.mmr_lambda)
        stage_used = "Stage 1 + 2 + 3 (retrieval -> ranking -> MMR re-ranking)"

    print(f"\nTop {args.top_k} recommendations for user_id={args.user_id}  [{stage_used}]\n")
    for rank, item_idx in enumerate(final_idx, 1):
        row = item_lookup[item_lookup["item_idx"] == item_idx].iloc[0]
        print(f"  {rank:2d}. {row['title']:<45} [{row['genres']}]")


if __name__ == "__main__":
    main()
