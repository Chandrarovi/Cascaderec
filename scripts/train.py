"""
train.py — Train the CascadeRec two-tower retrieval model (Stage 1).

Training method: IN-BATCH NEGATIVE SAMPLING
    For a batch of B (user, positive_item) pairs, we compute a full B x B
    similarity matrix between every user and every item in the batch. The
    diagonal is each user's true positive; every off-diagonal cell is a
    "free" negative. This is how large-scale production two-tower models
    are actually trained (it's far cheaper than explicit negative sampling
    and scales with batch size instead of a separate sampling step).

    We also apply the "logQ correction" from Google's two-tower retrieval
    paper (Yi et al., 2019): popular items appear as in-batch negatives far
    more often than rare items simply because they're popular, not because
    they're truly irrelevant. Without correction the model over-penalizes
    popular items. We subtract each item's log-sampling-probability from its
    logit to counteract this.

Usage:
    python scripts/train.py --data_dir data/processed --epochs 20 \
                             --batch_size 512 --emb_dim 64 --output_dim 32 \
                             --lr 1e-3 --out_dir models
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import TwoTowerModel
from dataset import InteractionDataset
from metrics import evaluate_retrieval


def in_batch_softmax_loss(user_emb, item_emb, item_freq_logq=None, temperature=0.07):
    """user_emb, item_emb: [B, d], L2-normalized. Diagonal = positive pairs."""
    logits = user_emb @ item_emb.T / temperature   # [B, B]
    if item_freq_logq is not None:
        logits = logits - item_freq_logq.unsqueeze(0)  # per-column (per-item) correction
    labels = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, labels)


def load_data(data_dir: Path):
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    genre_matrix = np.load(data_dir / "genre_matrix.npy")
    with open(data_dir / "mappings.json") as f:
        mappings = json.load(f)
    return train_df, val_df, genre_matrix, mappings


def build_exclude_and_pairs(train_df, val_df):
    exclude_items = train_df.groupby("user_idx")["item_idx"].apply(set).to_dict()
    eval_pairs = list(zip(val_df["user_idx"], val_df["item_idx"]))
    return exclude_items, eval_pairs


def compute_item_frequency_logq(train_df, num_items):
    """Empirical item frequency (Laplace-smoothed), used for logQ correction."""
    counts = train_df["item_idx"].value_counts()
    freq = np.ones(num_items, dtype=np.float32)
    freq[counts.index.values] += counts.values
    freq = freq / freq.sum()
    return np.log(freq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--out_dir", default="models")
    ap.add_argument("--emb_dim", type=int, default=64)
    ap.add_argument("--hidden_dims", type=int, nargs="+", default=[128, 64])
    ap.add_argument("--output_dim", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--no_logq_correction", action="store_true",
                     help="Disable the popularity (logQ) correction — for an ablation comparison")
    ap.add_argument("--eval_every", type=int, default=1)
    ap.add_argument("--patience", type=int, default=5,
                     help="Early stop if val Recall@10 doesn't improve for this many evals")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, genre_matrix, mappings = load_data(data_dir)
    num_users = mappings["num_users"]
    num_items = mappings["num_items"]
    num_genres = mappings["num_genres"]
    print(f"Users: {num_users} | Items: {num_items} | Genres: {num_genres} | "
          f"Train interactions: {len(train_df)}")

    genre_matrix_t = torch.tensor(genre_matrix, dtype=torch.float32, device=device)

    train_ds = InteractionDataset(train_df["user_idx"].values, train_df["item_idx"].values)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               drop_last=True, num_workers=2)

    exclude_items, eval_pairs = build_exclude_and_pairs(train_df, val_df)

    use_logq = not args.no_logq_correction
    logq_full = None
    if use_logq:
        logq_np = compute_item_frequency_logq(train_df, num_items)
        logq_full = torch.tensor(logq_np, dtype=torch.float32, device=device)

    model = TwoTowerModel(
        num_users=num_users, num_items=num_items, num_genres=num_genres,
        emb_dim=args.emb_dim, hidden_dims=tuple(args.hidden_dims),
        output_dim=args.output_dim, dropout=args.dropout,
    ).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_recall10 = -1.0
    best_epoch = -1
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for user_idx, item_idx in pbar:
            user_idx = user_idx.to(device)
            item_idx = item_idx.to(device)
            genre_feat = genre_matrix_t[item_idx]

            user_emb, item_emb = model(user_idx, item_idx, genre_feat)

            batch_logq = logq_full[item_idx] if use_logq else None
            loss = in_batch_softmax_loss(user_emb, item_emb, batch_logq, args.temperature)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * user_idx.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / len(train_ds)
        print(f"Epoch {epoch:3d}/{args.epochs} | train loss: {avg_loss:.4f} | "
              f"lr: {scheduler.get_last_lr()[0]:.2e}")

        if epoch % args.eval_every == 0:
            model.eval()
            with torch.no_grad():
                all_item_idx = torch.arange(num_items, device=device)
                all_item_emb = model.item_forward(all_item_idx, genre_matrix_t)
            metrics = evaluate_retrieval(model, device, all_item_emb, eval_pairs,
                                          exclude_items, k_list=(10, 20))
            print(f"          val: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

            if metrics["Recall@10"] > best_recall10:
                best_recall10 = metrics["Recall@10"]
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "config": vars(args),
                    "val_metrics": metrics,
                }, out_dir / "two_tower_best.pt")
                print(f"          ↑ new best (Recall@10={best_recall10:.4f}), checkpoint saved")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= args.patience:
                    print(f"No improvement for {args.patience} evals — "
                          f"early stopping at epoch {epoch}.")
                    break

    print(f"\nTraining complete. Best Recall@10={best_recall10:.4f} at epoch {best_epoch}.")
    print(f"Best checkpoint: {out_dir / 'two_tower_best.pt'}")
    print("\nNext steps:")
    print(f"  python scripts/build_faiss_index.py --checkpoint {out_dir}/two_tower_best.pt")
    print(f"  python scripts/train_ranker.py --checkpoint {out_dir}/two_tower_best.pt")


if __name__ == "__main__":
    main()
