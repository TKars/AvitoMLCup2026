# AvitoMLCup

**AvitoTech ML CUP 2026** — recommendation systems competition.  
Predict which 160 items each of 94,408 eval users will contact (message/call).  
Metric: **Recall@160** (primary) and **NDCG@160**.

## Data

| File | Size | Description |
|---|---|---|
| `train_data/part_000..099.parquet` | ~40 GB | Clickstream of non-eval users: `timestamp, eid, user_id, item_id` |
| `data/eval_user_events.pq` | ~700 MB | History of 94,408 eval users (train period only) |
| `data/item_features.parquet` | 1.85 GB | Item catalog: `item_id`, `vertical_id` (0-7), `sid_0_y..sid_3_y` (semantic codebooks), geography, category |
| `data/contact_eids.csv` | 37 B | 11 event IDs considered "contact" (the prediction target) |
| `data/eval_users.csv` | 1.2 MB | 94,408 user IDs to predict for |

Data source: `s3://datafest2026/` (public Yandex Object Storage).

## Project Structure

```
├── models/                     # Recommendation model implementations
│   ├── Base.py                 # Abstract base class (fit + recommend)
│   ├── TopPopular.py           # Global most-frequent items (baseline)
│   ├── BucketedTopPopular.py   # Per-vertical top-popular + eid filtering
│   ├── SemanticCodebookTopPopular.py        # Top-popular reranked by sid proximity
│   ├── BucketedSemanticCodebookTopPopular.py # Bucketed + semantic reranking
│   ├── ALS.py                  # Implicit ALS matrix factorization
│   ├── KNN.py                  # Item-based collaborative filtering
│   └── SASRec.py               # Transformer-based sequential model
├── data/                       # Raw & processed data
│   └── processed/              # Prepared train/eval splits
├── submissions/                # Prediction outputs
├── train_data/                 # Raw train partitions
├── prepare_data.py             # Data splitting & local eval generation
├── train_and_eval.py           # End-to-end pipeline
├── evaluate.py                 # Model evaluation with metrics
├── metrics.py                  # RecallAtK, NDCGAtK
├── main.ipynb                  # Exploratory analysis
└── download.sh                 # Data download script
```

## Models

All models implement `BaseModel` with `fit(train_data)` and `recommend(user_ids, k, user_history)`.

| Model | Strategy |
|---|---|
| **TopPopular** | Global item frequency, cross-join to all users |
| **BucketedTopPopular** | Users bucketed by dominant vertical, per-bucket popular items |
| **SemanticCodebookTopPopular** | Codebook-based (`sid_0..sid_3`) candidate reranking from user history |
| **BucketedSemanticCodebookTopPopular** | Vertical bucketing + semantic reranking inside each bucket |
| **ItemKNN** | Cosine item similarity from co-occurrence counts |
| **ALS** | Implicit feedback matrix factorization (hand-written) |
| **SASRec** | PyTorch Transformer with positional embeddings |

### Memory optimizations (applied to bucketed models)
- **eid filtering**: `fit()` filters train data to contact events only (`contact_eids.csv`)
- **Implode/Explode cross-join**: replaces `N×k` intermediate materialization with `N` rows (k× memory savings)
- **Batched processing**: users processed in batches of 500, intermediate results flushed to Polars DataFrames

## Quick Start

```bash
# Prepare data (split train/eval, build user buckets)
python prepare_data.py \
    --train-src-dir train_data \
    --item-features data/item_features.parquet \
    --contact-eids data/contact_eids.csv \
    --out-dir data/processed

# Train & evaluate a model
python train_and_eval.py --model bucketed_top_popular --prepare-data

# Evaluate an existing model directly
python evaluate.py \
    --model bucketed_semantic_codebook_top_popular \
    --train data/processed/train_interactions.parquet \
    --history data/processed/eval_history.parquet \
    --targets data/processed/eval_targets.parquet
```

## Configuration

Models accept a `config` dict with model-specific parameters:

```python
model = BucketedSemanticCodebookTopPopularModel({
    "item_features_path": "data/item_features.parquet",
    "contact_eids_path": "data/contact_eids.csv",
    "codebook_cols": ["sid_0_y", "sid_1_y", "sid_2_y", "sid_3_y"],
    "codebook_weights": [1.0, 0.7, 0.5, 0.3],
    "pool_size_per_bucket": 30_000,
    "popularity_weight": 0.2,
})
```
