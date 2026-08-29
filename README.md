# CascadeRec — Hybrid Multi-Stage Recommendation System

Mimics how production recommenders (Netflix, YouTube, Amazon) actually work:
a fast retrieval stage narrows a full catalog down to a few hundred
candidates, a precise ranking model scores those candidates, and a final
re-ranking step ensures the results shown aren't repetitive.

**Pipeline: All items → [Stage 1: Two-Tower + FAISS retrieval] → [Stage 2: LightGBM ranking] → [Stage 3: MMR re-ranking] → Top-K shown to user**

---

## Project structure

```
cascadrec/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                  # downloaded MovieLens-1M lands here
│   └── processed/             # created by data_prep.py
│       ├── train.csv / val.csv / test.csv
│       ├── genre_matrix.npy
│       ├── item_lookup.csv
│       └── mappings.json
├── scripts/
│   ├── model.py                # TwoTowerModel architecture
│   ├── dataset.py              # PyTorch Dataset wrapper
│   ├── metrics.py              # Recall@K / NDCG@K (shared)
│   ├── features.py             # Stage-2 feature engineering (shared)
│   ├── data_prep.py            # download + process MovieLens-1M
│   ├── train.py                # ★ train the two-tower model (Stage 1)
│   ├── build_faiss_index.py    # build the FAISS retrieval index
│   ├── train_ranker.py         # train the LightGBM ranker (Stage 2)
│   ├── rerank.py                # MMR diversity re-ranking (Stage 3)
│   ├── recommend.py             # end-to-end inference for one user
│   └── evaluate.py              # final test-set evaluation + ranker ablation
├── app/
│   └── app.py                   # Streamlit demo: watch the funnel narrow, stage by stage
└── models/                     # trained artifacts land here
```

---

## Step 0 — Environment setup

```bash
python -m venv venv
source venv/bin/activate        # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

---

## Step 1 — Prepare the data

```bash
python scripts/data_prep.py --out_dir data --min_rating 4.0
```

This downloads **MovieLens-1M** (1 million ratings, ~6,000 users, ~3,700
movies), converts ratings ≥ 4.0 into implicit positive feedback, and builds
a **leave-one-out split**: each user's most recent interaction becomes the
test target, second-most-recent becomes validation, the rest is training.
This tests "can the model predict what the user does next" — a much more
realistic eval than a random split.

If the automatic download fails (network/firewall), the script prints the
manual download URL and expected file path.

---

## Step 2 — Train the two-tower model (Stage 1)

```bash
python scripts/train.py --data_dir data/processed --epochs 20 --batch_size 512
```

**How training works:** every batch of 512 (user, item) positive pairs is
turned into a 512×512 similarity matrix — the diagonal is each user's true
item, every other cell is a free negative. This is called **in-batch
negative sampling**, and it's how real large-scale two-tower models are
trained (explicit negative sampling doesn't scale). We also apply the
**logQ correction** (from Google's 2019 two-tower retrieval paper) so
popular items aren't unfairly punished just for appearing as a negative
more often than rare items.

On an A100, this trains in well under an hour for MovieLens-1M — the
dataset is small enough that iteration speed comes from experimenting with
several configurations, not from any single run being slow.

Watch the printed `val: Recall@10=..., NDCG@10=...` after each epoch — the
best checkpoint (by Recall@10) is saved automatically to
`models/two_tower_best.pt`.

---

## Step 3 — Build the retrieval index

```bash
python scripts/build_faiss_index.py --checkpoint models/two_tower_best.pt
```

Pre-computes an embedding for every movie and indexes it with FAISS, so at
inference time you only need to compute one user embedding and search — not
score the whole catalog.

---

## Step 4 — Train the ranker (Stage 2)

```bash
python scripts/train_ranker.py --checkpoint models/two_tower_best.pt
```

For each validation user, retrieves their top-300 Stage-1 candidates,
labels the item they actually watched as positive, engineers 4 features per
candidate (retrieval similarity, popularity, genre overlap, retrieval rank),
and trains a LightGBM **LambdaMART** ranker — the standard learning-to-rank
objective, not plain classification.

---

## Step 5 — Evaluate end-to-end (with ablation)

```bash
python scripts/evaluate.py --checkpoint models/two_tower_best.pt
```

Reports Stage-1-only Recall@K/NDCG@K on the **test** set, and — if a ranker
is trained — Stage-1+2 NDCG@10 alongside it, so you get a concrete
**"ranker lift"** number. This is genuinely useful to have on hand: it's the
first thing an interviewer asks when you say you built a multi-stage
system ("what did the second stage actually buy you?").

---

## Step 6 — Get recommendations for a real user

```bash
python scripts/recommend.py --user_id 245 --top_k 10
python scripts/recommend.py --user_id 245 --top_k 10 --skip_ranker   # compare Stage 1 alone
```

Prints the final ranked, diversified list of movie titles.

---

## Step 7 — Run the visual demo

```bash
streamlit run app/app.py
```

Pick a user from the dropdown and click **Generate recommendations** — this
shows all three stages side by side, so you can literally watch the funnel
narrow: ~300 Stage-1 candidates → precisely re-ranked by Stage 2 → the final
diversified list from Stage 3. This is the file to actually demo to your
guide or record for a portfolio video — a single ranked list doesn't
communicate "multi-stage," but seeing the order visibly change between
columns does.

---

## What's implemented vs. roadmap

**Implemented (MVP):**
- Two-tower retrieval model with MLP towers, in-batch negative sampling, logQ popularity correction
- FAISS-based candidate retrieval (Stage 1)
- LightGBM LambdaMART ranker on engineered features (Stage 2)
- MMR-based diversity re-ranking (Stage 3)
- Leave-one-out evaluation with Recall@K / NDCG@K, plus a ranker-lift ablation

**Roadmap (mention explicitly — shows you know what "done" looks like):**
- Transformer-based user tower over interaction sequences (SASRec-style) instead of a static user embedding — meaningfully stronger signal, feasible at A100 scale
- DCN-V2 / DLRM neural ranker as an alternative to LightGBM, benchmarked side by side
- Scale to the full MovieLens-25M or a real e-commerce dataset
- Address in-batch false negatives (an item that's popular can appear as a "negative" for a user who might have liked it, purely because it showed up in the same batch as someone else's positive)
- Serve as a FastAPI endpoint instead of a CLI script
# Cascaderec
