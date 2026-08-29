"""
rerank.py — Stage 3 of CascadeRec: Maximal Marginal Relevance (MMR) re-ranking.

Stage 2 gives you a precisely-ranked list, but ranking purely by relevance
often surfaces near-duplicates back to back (five Marvel sequels in a row).
MMR re-orders the list to balance relevance against diversity:

    MMR(item) = lambda * relevance(item) - (1 - lambda) * max_similarity(item, already_selected)

lambda close to 1  -> almost pure relevance ranking (little diversity push)
lambda close to 0  -> heavily prioritizes diversity over relevance

We greedily build the final list one slot at a time: at each step, pick
whichever remaining candidate has the best MMR score against what's already
been selected.
"""
import numpy as np


def mmr_rerank(candidate_idx, relevance_scores, item_embeddings, top_k=10, lambda_param=0.7):
    """
    candidate_idx: array-like of item indices, any order (typically already
                   sorted by relevance descending from Stage 2)
    relevance_scores: array-like aligned with candidate_idx
    item_embeddings: [n_items, d] L2-normalized item embeddings, used to
                      measure how similar two candidates are to each other
    Returns: list of selected item indices, length top_k (or fewer if the
             candidate pool is smaller than top_k).
    """
    candidate_idx = list(candidate_idx)
    relevance_scores = list(relevance_scores)
    if not candidate_idx:
        return []

    selected, selected_embs = [], []

    first = int(np.argmax(relevance_scores))
    selected.append(candidate_idx.pop(first))
    selected_embs.append(item_embeddings[selected[-1]])
    relevance_scores.pop(first)

    while len(selected) < top_k and candidate_idx:
        best_score, best_i = -1e9, None
        for i, (item, rel) in enumerate(zip(candidate_idx, relevance_scores)):
            sim_to_selected = max(float(item_embeddings[item] @ emb) for emb in selected_embs)
            mmr_score = lambda_param * rel - (1 - lambda_param) * sim_to_selected
            if mmr_score > best_score:
                best_score, best_i = mmr_score, i

        selected.append(candidate_idx.pop(best_i))
        selected_embs.append(item_embeddings[selected[-1]])
        relevance_scores.pop(best_i)

    return selected
