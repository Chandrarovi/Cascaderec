"""
build_faiss_index.py — Stage 1 (part 2): compute embeddings for every item
using the trained item tower, and build a FAISS index for fast approximate
nearest-neighbor retrieval.

This is what lets Stage 1 go from "millions of items" to "a few hundred
candidates" in milliseconds — instead of scoring every item against every
user at request time, we precompute all item embeddings once, offline, and
only compute the user embedding (one forward pass) at request time.

Usage:
    python scripts/build_faiss_index.py --checkpoint models/two_tower_best.pt \
                                         --data_dir data/processed \
                                         --out_dir models
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import faiss

from model import TwoTowerModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/two_tower_best.pt")
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--out_dir", default="models")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "mappings.json") as f:
        mappings = json.load(f)
    genre_matrix = np.load(data_dir / "genre_matrix.npy")
    genre_matrix_t = torch.tensor(genre_matrix, dtype=torch.float32, device=device)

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
    print(f"Loaded checkpoint (val Recall@10={ckpt['val_metrics'].get('Recall@10', 'n/a')})")

    with torch.no_grad():
        all_item_idx = torch.arange(mappings["num_items"], device=device)
        item_embeddings = model.item_forward(all_item_idx, genre_matrix_t).cpu().numpy().astype("float32")

    dim = item_embeddings.shape[1]
    # IndexFlatIP = exact inner-product search. Since embeddings are
    # L2-normalized, inner product == cosine similarity. For a catalog this
    # size (a few thousand items) exact search is fast enough — swap in
    # IndexIVFFlat or IndexHNSWFlat if you scale to millions of items.
    index = faiss.IndexFlatIP(dim)
    index.add(item_embeddings)

    faiss.write_index(index, str(out_dir / "item_index.faiss"))
    np.save(out_dir / "item_embeddings.npy", item_embeddings)

    print(f"Indexed {index.ntotal} items (embedding dim={dim}).")
    print(f"Saved FAISS index to {out_dir / 'item_index.faiss'}")
    print(f"Saved raw item embeddings to {out_dir / 'item_embeddings.npy'}")


if __name__ == "__main__":
    main()
