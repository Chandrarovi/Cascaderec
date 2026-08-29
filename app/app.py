"""
app.py — CascadeRec demo. Pick a user and watch the recommendation funnel
narrow, stage by stage: hundreds of retrieved candidates -> precisely ranked
-> diversified final list. This is the visual that actually sells the
"multi-stage" architecture in a demo — a single ranked list doesn't show it,
seeing the funnel narrow does.

Run with:
    streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import faiss

sys.path.append(str(Path(__file__).resolve().parent.parent / "scripts"))
from model import TwoTowerModel
from features import build_features
from rerank import mmr_rerank

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

st.set_page_config(page_title="CascadeRec", page_icon="🎬", layout="wide")
st.title("🎬 CascadeRec — Hybrid Multi-Stage Recommender")
st.caption("Watch the funnel narrow: hundreds of candidates → precisely ranked → diversified final list")


def ordered_lookup(item_lookup_df, ordered_ids):
    """Return title/genres rows in the exact order of ordered_ids (Stage output
    order carries meaning — item_lookup's natural row order does not)."""
    indexed = item_lookup_df.set_index("item_idx")
    rows = [indexed.loc[int(i)] for i in ordered_ids]
    df = pd.DataFrame(rows)[["title", "genres"]].reset_index(drop=True)
    df.index = df.index + 1
    return df


@st.cache_resource
def load_everything():
    if not (MODEL_DIR / "two_tower_best.pt").exists():
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(DATA_DIR / "mappings.json") as f:
        mappings = json.load(f)
    genre_matrix = np.load(DATA_DIR / "genre_matrix.npy")
    item_lookup = pd.read_csv(DATA_DIR / "item_lookup.csv")
    train_df = pd.read_csv(DATA_DIR / "train.csv")

    ckpt = torch.load(MODEL_DIR / "two_tower_best.pt", map_location=device)
    cfg = ckpt["config"]
    model = TwoTowerModel(
        num_users=mappings["num_users"], num_items=mappings["num_items"],
        num_genres=mappings["num_genres"], emb_dim=cfg["emb_dim"],
        hidden_dims=tuple(cfg["hidden_dims"]), output_dim=cfg["output_dim"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    index = faiss.read_index(str(MODEL_DIR / "item_index.faiss"))
    item_embeddings = np.load(MODEL_DIR / "item_embeddings.npy")

    booster = None
    ranker_path = MODEL_DIR / "ranker_lightgbm.txt"
    if lgb is not None and ranker_path.exists():
        booster = lgb.Booster(model_file=str(ranker_path))

    pop_counts = train_df["item_idx"].value_counts()
    item_popularity = np.zeros(mappings["num_items"], dtype=np.float32)
    item_popularity[pop_counts.index.values] = pop_counts.values
    item_popularity = item_popularity / item_popularity.max()

    return {
        "device": device, "mappings": mappings, "genre_matrix": genre_matrix,
        "item_lookup": item_lookup, "train_df": train_df, "model": model,
        "index": index, "item_embeddings": item_embeddings, "booster": booster,
        "item_popularity": item_popularity, "val_metrics": ckpt.get("val_metrics", {}),
    }


ctx = load_everything()

if ctx is None:
    st.error(
        "No trained model found under `models/`. Run the training pipeline first:\n\n"
        "```\npython scripts/data_prep.py --out_dir data\n"
        "python scripts/train.py --data_dir data/processed\n"
        "python scripts/build_faiss_index.py --checkpoint models/two_tower_best.pt\n"
        "python scripts/train_ranker.py --checkpoint models/two_tower_best.pt\n```\n\n"
        "Then re-launch this app."
    )
    st.stop()

with st.sidebar:
    st.header("Settings")
    n_candidates = st.slider("Stage 1 candidates retrieved", 20, 500, 300, 20)
    top_k = st.slider("Final list size", 5, 20, 10)
    mmr_lambda = st.slider("MMR relevance vs. diversity (λ)", 0.0, 1.0, 0.7, 0.05,
                            help="1.0 = pure relevance, 0.0 = pure diversity")
    st.markdown("---")
    if ctx["val_metrics"]:
        st.markdown("**Model validation metrics**")
        for k, v in ctx["val_metrics"].items():
            st.metric(k, f"{v:.3f}")
    if ctx["booster"] is None:
        st.markdown("---")
        st.warning("No trained ranker found — Stage 2/3 will be skipped. "
                    "Run `train_ranker.py` to enable the full pipeline.")
    st.markdown("---")
    st.markdown(
        "**Roadmap (not yet implemented):**\n"
        "- Transformer sequence-based user tower\n"
        "- DCN-V2 neural ranker\n"
        "- Full-scale dataset"
    )

raw_user_ids = sorted(ctx["mappings"]["user2idx"].keys(), key=int)
selected_user = st.selectbox("Pick a user to generate recommendations for", raw_user_ids)
user_idx = ctx["mappings"]["user2idx"][selected_user]

seen_items = ctx["train_df"][ctx["train_df"]["user_idx"] == user_idx]["item_idx"].tolist()
with st.expander(f"📺 What user {selected_user} has already watched ({len(seen_items)} items)"):
    hist_df = ctx["item_lookup"][ctx["item_lookup"]["item_idx"].isin(seen_items)][["title", "genres"]]
    st.dataframe(hist_df, use_container_width=True, hide_index=True)

if st.button("Generate recommendations", type="primary"):
    device = ctx["device"]
    model = ctx["model"]
    genre_matrix = ctx["genre_matrix"]

    with torch.no_grad():
        u_idx_t = torch.tensor([user_idx], dtype=torch.long, device=device)
        u_emb = model.user_forward(u_idx_t).cpu().numpy().astype("float32")

    # ---- Stage 1: retrieval ----
    sims, cand_idx = ctx["index"].search(u_emb, n_candidates)
    sims, cand_idx = sims[0], cand_idx[0]
    seen_set = set(seen_items)
    mask = np.array([c not in seen_set for c in cand_idx])
    cand_idx, sims = cand_idx[mask], sims[mask]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Stage 1: Retrieval")
        st.caption(f"FAISS narrowed the full catalog to {len(cand_idx)} candidates "
                    f"in milliseconds. Top 10 shown by similarity:")
        st.dataframe(ordered_lookup(ctx["item_lookup"], cand_idx[:10]), use_container_width=True)

    if ctx["booster"] is not None:
        user_genre_pref = (genre_matrix[seen_items].mean(axis=0)
                            if seen_items else np.zeros(genre_matrix.shape[1]))
        feats = build_features(user_idx, cand_idx, sims, ctx["item_popularity"],
                                user_genre_pref, genre_matrix)
        rank_scores = ctx["booster"].predict(feats)
        order = np.argsort(-rank_scores)
        ranked_idx, ranked_scores = cand_idx[order], rank_scores[order]

        with col2:
            st.subheader("Stage 2: Ranking")
            st.caption("LightGBM re-scored candidates using similarity + "
                        "popularity + genre match:")
            st.dataframe(ordered_lookup(ctx["item_lookup"], ranked_idx[:10]), use_container_width=True)

        # ---- Stage 3: diversity re-ranking ----
        final_idx = mmr_rerank(ranked_idx[:100], ranked_scores[:100], ctx["item_embeddings"],
                                top_k=top_k, lambda_param=mmr_lambda)
    else:
        with col2:
            st.subheader("Stage 2: Ranking")
            st.info("No trained ranker found — run train_ranker.py to enable this stage.")
        final_idx = cand_idx[:top_k].tolist()

    with col3:
        st.subheader("Stage 3: Final list")
        st.caption(f"MMR re-ranked for diversity (λ={mmr_lambda}) — "
                    f"this is what the user actually sees:")
        st.dataframe(ordered_lookup(ctx["item_lookup"], final_idx), use_container_width=True)

    st.success(f"Pipeline: {len(cand_idx)} candidates → ranked → "
               f"{len(final_idx)} diversified recommendations")
else:
    st.info("Select a user and click **Generate recommendations** to see the funnel in action.")
