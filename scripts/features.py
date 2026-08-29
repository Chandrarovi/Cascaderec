"""features.py — shared feature engineering for the Stage-2 LightGBM ranker.

Used by both train_ranker.py (to build training data) and recommend.py /
evaluate.py (to score candidates at inference time), so the features seen at
train time and inference time can never silently drift apart.
"""
import numpy as np


def build_features(user_idx, candidate_idx, sim_scores, item_popularity,
                    user_genre_pref, genre_matrix):
    """
    One feature row per (user, candidate) pair:
      0: Stage-1 retrieval similarity (cosine sim from the two-tower model)
      1: item popularity (normalized interaction count in training data)
      2: genre overlap between the user's historical genre preference vector
         and the candidate's genre vector
      3: original retrieval rank (position in the Stage-1 candidate list —
         a mild position-bias signal)
    """
    n = len(candidate_idx)
    feats = np.zeros((n, 4), dtype=np.float32)
    feats[:, 0] = sim_scores
    feats[:, 1] = item_popularity[candidate_idx]
    cand_genres = genre_matrix[candidate_idx]
    feats[:, 2] = (cand_genres * user_genre_pref).sum(axis=1)
    feats[:, 3] = np.arange(n)
    return feats


FEATURE_NAMES = ["sim_score", "popularity", "genre_overlap", "retrieval_rank"]
