"""
model.py — The two-tower retrieval model at the heart of CascadeRec's Stage 1.

User tower: user_id embedding -> MLP -> user vector
Item tower:  item_id embedding + genre multi-hot features -> MLP -> item vector

Both towers output L2-normalized vectors, so a plain dot product between them
equals cosine similarity. This is what lets Stage 1 use a fast FAISS
inner-product index for retrieval instead of a slow learned scoring function.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPTower(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim, dropout=0.1):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TwoTowerModel(nn.Module):
    def __init__(self, num_users, num_items, num_genres, emb_dim=64,
                 hidden_dims=(128, 64), output_dim=32, dropout=0.1):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, emb_dim)
        self.item_embedding = nn.Embedding(num_items, emb_dim)

        self.user_tower = MLPTower(emb_dim, list(hidden_dims), output_dim, dropout)
        self.item_tower = MLPTower(emb_dim + num_genres, list(hidden_dims), output_dim, dropout)

        nn.init.normal_(self.user_embedding.weight, std=0.05)
        nn.init.normal_(self.item_embedding.weight, std=0.05)

    def user_forward(self, user_idx):
        u = self.user_embedding(user_idx)
        u = self.user_tower(u)
        return F.normalize(u, dim=-1)

    def item_forward(self, item_idx, genre_features):
        """genre_features must already be indexed/aligned to item_idx, i.e.
        genre_features[i] is the genre vector for item item_idx[i]."""
        i = self.item_embedding(item_idx)
        i = torch.cat([i, genre_features], dim=-1)
        i = self.item_tower(i)
        return F.normalize(i, dim=-1)

    def forward(self, user_idx, item_idx, genre_features):
        u = self.user_forward(user_idx)
        i = self.item_forward(item_idx, genre_features)
        return u, i
