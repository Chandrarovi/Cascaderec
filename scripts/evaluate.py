"""
evaluate.py — Final evaluation on the held-out TEST set (not validation,
which was only used for early stopping / ranker training).

Reports two things:
  1. Stage-1 only (two-tower + FAISS retrieval) Recall@K / NDCG@K
  2. Stage-1 + Stage-2 (+ LightGBM ranker) NDCG@10, if a trained ranker exists

The gap between (1) and (2) is your "ranker uplift" ablation — concrete
evidence for whether the ranking stage is actually earning its complexity.
This is exactly the kind of number worth putting in a README or saying out
loud in an interview.

Usage:
    python scripts/evaluate.py --checkpoint models/two_tower_best.pt \
                                --data_dir data/processed --index_dir models
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import faiss

from model import TwoTowerModel
from metrics import evaluate_retrieval
from features import build_features

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/two_tower_best.pt")
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--index_dir", default="models")
    ap.add_argument("--ranker_path", default="models/ranker_lightgbm.txt")
    ap.add_argument("--n_candidates", type=int, default=300)
    ap.add_argument("--k_list", type=int, nargs="+", default=[10, 20])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)

    with open(data_dir / "mappings.json") as f:
        mappings = json.load(f)
    genre_matrix = np.load(data_dir / "genre_matrix.npy")
    genre_matrix_t = torch.tensor(genre_matrix, dtype=torch.float32, device=device)

    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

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

    exclude_items = train_df.groupby("user_idx")["item_idx"].apply(set).to_dict()
    eval_pairs = list(zip(test_df["user_idx"], test_df["item_idx"]))

    with torch.no_grad():
        all_item_idx = torch.arange(mappings["num_items"], device=device)
        all_item_emb = model.item_forward(all_item_idx, genre_matrix_t)

    print("=" * 60)
    print("STAGE 1 ONLY — Two-Tower Retrieval (test set)")
    print("=" * 60)
    stage1_metrics = evaluate_retrieval(model, device, all_item_emb, eval_pairs,
                                         exclude_items, k_list=tuple(args.k_list))
    for k, v in stage1_metrics.items():
        print(f"  {k}: {v:.4f}")

    ranker_path = Path(args.ranker_path)
    if not (HAS_LGB and ranker_path.exists()):
        print("\n(No trained ranker found — skipping Stage 1+2 comparison. "
              "Run train_ranker.py first.)")
        return

    print("\n" + "=" * 60)
    print("STAGE 1 + STAGE 2 — With LightGBM Ranker (test set)")
    print("=" * 60)

    booster = lgb.Booster(model_file=str(ranker_path))
    index = faiss.read_index(str(Path(args.index_dir) / "item_index.faiss"))

    pop_counts = train_df["item_idx"].value_counts()
    item_popularity = np.zeros(mappings["num_items"], dtype=np.float32)
    item_popularity[pop_counts.index.values] = pop_counts.values
    item_popularity = item_popularity / item_popularity.max()

    genre_matrix_np = genre_matrix
    user_hist = train_df.groupby("user_idx")["item_idx"].apply(list).to_dict()

    ndcgs_at_10 = []
    n_missed_by_stage1 = 0
    with torch.no_grad():
        for user_idx, true_item in eval_pairs:
            hist_items = user_hist.get(user_idx, [])
            if not hist_items:
                continue
            user_genre_pref = genre_matrix_np[hist_items].mean(axis=0)

            u_idx_t = torch.tensor([user_idx], dtype=torch.long, device=device)
            u_emb = model.user_forward(u_idx_t).cpu().numpy().astype("float32")

            sims, cand_idx = index.search(u_emb, args.n_candidates)
            sims, cand_idx = sims[0], cand_idx[0]
            seen = exclude_items.get(user_idx, set())
            mask = np.array([c not in seen for c in cand_idx])
            cand_idx, sims = cand_idx[mask], sims[mask]

            if true_item not in cand_idx:
                n_missed_by_stage1 += 1
                continue  # not a fair Stage-2 comparison point if Stage 1 never retrieved it

            feats = build_features(user_idx, cand_idx, sims, item_popularity,
                                    user_genre_pref, genre_matrix_np)
            rank_scores = booster.predict(feats)
            order = np.argsort(-rank_scores)
            reranked = cand_idx[order]

            pos = int(np.where(reranked == true_item)[0][0])
            ndcgs_at_10.append(1.0 / np.log2(pos + 2) if pos < 10 else 0.0)

    stage12_ndcg10 = float(np.mean(ndcgs_at_10)) if ndcgs_at_10 else float("nan")
    print(f"  NDCG@10: {stage12_ndcg10:.4f}  "
          f"(n={len(ndcgs_at_10)} users where Stage 1 retrieved the true item; "
          f"{n_missed_by_stage1} users excluded because Stage 1 missed entirely)")

    print(f"\n  Stage 1 only NDCG@10: {stage1_metrics.get('NDCG@10', float('nan')):.4f}")
    print(f"  Stage 1+2 NDCG@10:    {stage12_ndcg10:.4f}")
    lift = stage12_ndcg10 - stage1_metrics.get("NDCG@10", 0)
    print(f"  Ranker lift:          {lift:+.4f}")
    print("\n  Note: this comparison is restricted to users Stage 1 already retrieved "
          "correctly, so it isolates the RANKING improvement specifically — it does not "
          "credit Stage 2 for retrieval recall, which is Stage 1's job.")


if __name__ == "__main__":
    main()
