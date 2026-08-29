"""
data_prep.py — Download MovieLens-1M, convert ratings into implicit feedback,
and build a leave-one-out train/val/test split for two-tower training.

Split logic (standard for recsys eval): for each user, sort their positive
interactions by timestamp. The most recent one becomes the TEST item, the
second-most-recent becomes the VAL item, everything else is TRAIN. This
tests whether the model can predict what a user does *next*, which is a
much more realistic evaluation than a random split.

Usage:
    python scripts/data_prep.py --out_dir data --min_rating 4.0
"""
import argparse
import json
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def download_and_extract(out_dir: Path) -> Path:
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "ml-1m.zip"
    ml1m_dir = raw_dir / "ml-1m"

    if not (ml1m_dir / "ratings.dat").exists():
        print(f"Downloading MovieLens-1M from {ML1M_URL} ...")
        try:
            urlretrieve(ML1M_URL, zip_path)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(raw_dir)
        except Exception as e:
            raise SystemExit(
                f"Download failed ({e}).\n"
                f"Manually download {ML1M_URL} and unzip it so that "
                f"{ml1m_dir}/ratings.dat exists, then re-run this script."
            )
    return ml1m_dir


def load_raw(ml1m_dir: Path):
    ratings = pd.read_csv(
        ml1m_dir / "ratings.dat", sep="::", engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"], encoding="latin-1",
    )
    movies = pd.read_csv(
        ml1m_dir / "movies.dat", sep="::", engine="python",
        names=["movie_id", "title", "genres"], encoding="latin-1",
    )
    return ratings, movies


def build_splits(ratings: pd.DataFrame, min_rating: float, min_interactions: int = 5):
    # implicit feedback: a rating >= min_rating counts as a positive signal
    df = ratings[ratings["rating"] >= min_rating].copy()

    counts = df.groupby("user_id").size()
    keep_users = counts[counts >= min_interactions].index
    df = df[df["user_id"].isin(keep_users)]

    user_ids = sorted(df["user_id"].unique())
    item_ids = sorted(df["movie_id"].unique())
    user2idx = {int(u): i for i, u in enumerate(user_ids)}
    item2idx = {int(m): i for i, m in enumerate(item_ids)}
    df["user_idx"] = df["user_id"].map(user2idx)
    df["item_idx"] = df["movie_id"].map(item2idx)

    df = df.sort_values(["user_idx", "timestamp"])
    train_rows, val_rows, test_rows = [], [], []
    for _, g in df.groupby("user_idx"):
        g = g.reset_index(drop=True)
        n = len(g)
        test_rows.append(g.iloc[n - 1])
        val_rows.append(g.iloc[n - 2])
        train_rows.extend(g.iloc[: n - 2].to_dict("records"))

    train_df = pd.DataFrame(train_rows)
    val_df = pd.DataFrame(val_rows)
    test_df = pd.DataFrame(test_rows)
    return train_df, val_df, test_df, user2idx, item2idx


def build_genre_matrix(movies: pd.DataFrame, item2idx: dict):
    all_genres = sorted({g for genres in movies["genres"] for g in genres.split("|")})
    genre2idx = {g: i for i, g in enumerate(all_genres)}
    n_items = len(item2idx)
    matrix = np.zeros((n_items, len(all_genres)), dtype=np.float32)
    for _, row in movies.iterrows():
        if row["movie_id"] not in item2idx:
            continue
        idx = item2idx[row["movie_id"]]
        for g in row["genres"].split("|"):
            matrix[idx, genre2idx[g]] = 1.0
    return matrix, genre2idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--min_rating", type=float, default=4.0,
                     help="Ratings >= this count as positive implicit feedback")
    ap.add_argument("--min_interactions", type=int, default=5,
                     help="Drop users with fewer positive interactions than this")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ml1m_dir = download_and_extract(out_dir)
    ratings, movies = load_raw(ml1m_dir)

    train_df, val_df, test_df, user2idx, item2idx = build_splits(
        ratings, args.min_rating, args.min_interactions
    )
    genre_matrix, genre2idx = build_genre_matrix(movies, item2idx)

    processed_dir = out_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_df[["user_idx", "item_idx", "timestamp"]].to_csv(processed_dir / "train.csv", index=False)
    val_df[["user_idx", "item_idx", "timestamp"]].to_csv(processed_dir / "val.csv", index=False)
    test_df[["user_idx", "item_idx", "timestamp"]].to_csv(processed_dir / "test.csv", index=False)
    np.save(processed_dir / "genre_matrix.npy", genre_matrix)

    item_lookup = movies[movies["movie_id"].isin(item2idx.keys())].copy()
    item_lookup["item_idx"] = item_lookup["movie_id"].map(item2idx)
    item_lookup = item_lookup.sort_values("item_idx")[["item_idx", "movie_id", "title", "genres"]]
    item_lookup.to_csv(processed_dir / "item_lookup.csv", index=False)

    with open(processed_dir / "mappings.json", "w") as f:
        json.dump({
            "user2idx": {str(k): v for k, v in user2idx.items()},
            "item2idx": {str(k): v for k, v in item2idx.items()},
            "genre2idx": genre2idx,
            "num_users": len(user2idx),
            "num_items": len(item2idx),
            "num_genres": len(genre2idx),
        }, f)

    print(f"Users: {len(user2idx)}, Items: {len(item2idx)}, Genres: {len(genre2idx)}")
    print(f"Train interactions: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    print(f"Saved processed data to {processed_dir}")


if __name__ == "__main__":
    main()
