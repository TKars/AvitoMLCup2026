from __future__ import annotations

import argparse
from pathlib import Path
import json

import polars as pl

from metrics import NDCGAtK, RecallAtK
from models import (
    ALSModel,
    BaseModel,
    BucketedSemanticCodebookTopPopularModel,
    BucketedTopPopularModel,
    ItemKNNModel,
    SASRecModel,
    SemanticCodebookTopPopularModel,
    TopPopularModel,
)


MODEL_REGISTRY = {
    "top_popular": TopPopularModel,
    "bucketed_top_popular": BucketedTopPopularModel,
    "bucketed_semantic_codebook_top_popular": BucketedSemanticCodebookTopPopularModel,
    "semantic_codebook_top_popular": SemanticCodebookTopPopularModel,
    "sasrec": SASRecModel,
    "knn": ItemKNNModel,
    "als": ALSModel,
}


def evaluate_model(
    model: BaseModel,
    train_data: pl.DataFrame,
    user_history: pl.DataFrame,
    targets: pl.DataFrame,
    k: int = 160,
    user_buckets: pl.DataFrame | None = None,
) -> dict[str, float]:
    model.fit(train_data)
    users = targets.get_column("user_id").unique().cast(pl.UInt32)
    predictions = model.recommend(users, k=k, user_history=user_history, exclude_seen=True)

    recall = RecallAtK(k=k).compute(predictions, targets)
    ndcg = NDCGAtK(k=k).compute(predictions, targets)
    result: dict[str, float | dict[str, dict[str, float]]] = {
        "recall@k": recall,
        "ndcg@k": ndcg,
    }
    if user_buckets is None:
        return result  # type: ignore[return-value]

    bucket_df = user_buckets.select(["user_id", "bucket"]).with_columns(
        pl.col("user_id").cast(pl.UInt32),
        pl.col("bucket").cast(pl.Utf8),
    )
    pred_b = predictions.join(bucket_df, on="user_id", how="inner")
    tgt_b = targets.join(bucket_df, on="user_id", how="inner")
    bucket_values = (
        bucket_df.select("bucket").unique().sort("bucket").get_column("bucket").to_list()
    )

    by_bucket: dict[str, dict[str, float]] = {}
    for bucket in bucket_values:
        bucket_name = str(bucket)
        pred_part = pred_b.filter(pl.col("bucket") == bucket_name).drop("bucket")
        tgt_part = tgt_b.filter(pl.col("bucket") == bucket_name).drop("bucket")
        users_in_bucket = (
            tgt_b.filter(pl.col("bucket") == bucket_name)
            .select("user_id")
            .unique()
            .height
        )
        if users_in_bucket == 0:
            continue
        by_bucket[bucket_name] = {
            "recall@k": RecallAtK(k=k).compute(pred_part, tgt_part),
            "ndcg@k": NDCGAtK(k=k).compute(pred_part, tgt_part),
            "users": float(users_in_bucket),
        }
    result["by_bucket"] = by_bucket
    return result  # type: ignore[return-value]


def _load_model(model_name: str, config: dict | None = None) -> BaseModel:
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Available: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[model_name](config=config)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified model evaluation for recommendation baselines.")
    parser.add_argument("--model", type=str, default="top_popular", choices=list(MODEL_REGISTRY))
    parser.add_argument("--train", type=str, required=True, help="Path to train interactions parquet/csv.")
    parser.add_argument("--history", type=str, required=True, help="Path to user history parquet/csv.")
    parser.add_argument("--targets", type=str, required=True, help="Path to ground-truth targets parquet/csv.")
    parser.add_argument(
        "--user-buckets",
        type=str,
        default=None,
        help=(
            "Path to user->bucket parquet/csv (columns: user_id, bucket). "
            "If not set, defaults to '<targets_dir>/eval_users_buckets.parquet' when present."
        ),
    )
    parser.add_argument("--k", type=int, default=160)
    parser.add_argument("--config", type=str, default=None, help="Optional JSON model config path.")
    args = parser.parse_args()

    def read_any(path: str) -> pl.DataFrame:
        return pl.read_parquet(path) if path.endswith(".parquet") else pl.read_csv(path)

    train_df = read_any(args.train)
    history_df = read_any(args.history)
    targets_df = read_any(args.targets)
    default_buckets_path = Path(args.targets).parent / "eval_users_buckets.parquet"
    user_buckets_path = Path(args.user_buckets) if args.user_buckets is not None else default_buckets_path
    user_buckets_df = read_any(str(user_buckets_path)) if user_buckets_path.exists() else None

    config = None
    if args.config is not None:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    model = _load_model(args.model, config=config)
    metrics = evaluate_model(
        model,
        train_df,
        history_df,
        targets_df,
        k=args.k,
        user_buckets=user_buckets_df,
    )

    print(f"model={args.model}")
    print(f"recall@{args.k}={metrics['recall@k']:.6f}")
    print(f"ndcg@{args.k}={metrics['ndcg@k']:.6f}")
    by_bucket = metrics.get("by_bucket", {})
    if isinstance(by_bucket, dict):
        for bucket_name in sorted(by_bucket):
            bucket_metrics = by_bucket[bucket_name]
            print(
                f"bucket={bucket_name} "
                f"users={int(bucket_metrics['users'])} "
                f"recall@{args.k}={bucket_metrics['recall@k']:.6f} "
                f"ndcg@{args.k}={bucket_metrics['ndcg@k']:.6f}"
            )


if __name__ == "__main__":
    main()
