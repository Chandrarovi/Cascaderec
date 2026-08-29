"""metrics.py — shared retrieval evaluation utilities (Recall@K, NDCG@K)."""
import numpy as np
import torch


def evaluate_retrieval(model, device, item_embeddings, eval_pairs, exclude_items,
                        k_list=(10, 20), batch_users=256):
    """
    item_embeddings: precomputed [n_items, dim] tensor (already on device),
                      the output of model.item_forward() for every item.
    eval_pairs: list of (user_idx, true_item_idx) — the held-out interaction
                we're checking whether the model would have surfaced.
    exclude_items: dict user_idx -> set(item_idx) already seen in training,
                    masked out so we don't "recommend" something already shown.
    """
    model.eval()
    users = np.array([u for u, _ in eval_pairs])
    true_items = np.array([i for _, i in eval_pairs])

    recalls = {k: [] for k in k_list}
    ndcgs = {k: [] for k in k_list}
    max_k = max(k_list)

    with torch.no_grad():
        for start in range(0, len(users), batch_users):
            batch_u = users[start:start + batch_users]
            batch_true = true_items[start:start + batch_users]

            u_idx_t = torch.tensor(batch_u, dtype=torch.long, device=device)
            u_emb = model.user_forward(u_idx_t)          # [B, d]
            scores = u_emb @ item_embeddings.T            # [B, n_items]

            for bi, u in enumerate(batch_u):
                seen = exclude_items.get(int(u))
                if seen:
                    scores[bi, list(seen)] = -1e9

            top_items = torch.topk(scores, max_k, dim=1).indices.cpu().numpy()

            for bi in range(len(batch_u)):
                ranked = top_items[bi].tolist()
                true_item = int(batch_true[bi])
                for k in k_list:
                    topk = ranked[:k]
                    if true_item in topk:
                        recalls[k].append(1.0)
                        rank_pos = topk.index(true_item)
                        ndcgs[k].append(1.0 / np.log2(rank_pos + 2))
                    else:
                        recalls[k].append(0.0)
                        ndcgs[k].append(0.0)

    results = {}
    for k in k_list:
        results[f"Recall@{k}"] = float(np.mean(recalls[k]))
        results[f"NDCG@{k}"] = float(np.mean(ndcgs[k]))
    return results
