from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import polars as pl
import logging
from evaluate import MODEL_REGISTRY, evaluate_model
from prepare_data import _prepare_local_eval, _prepare_test


logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s | %(levelname)s | %(message)s', 
                    datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)


def _read_df(path: str) -> pl.DataFrame:
    return pl.read_parquet(path) if path.endswith(".parquet") else pl.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end pipeline: prepare data, train model, evaluate metrics, save predictions."
    )
    parser.add_argument("--model", type=str, default="top_popular", choices=list(MODEL_REGISTRY))
    parser.add_argument("--k", type=int, default=160)
    parser.add_argument("--prepare-data", action="store_true", help="Run data preparation before training/eval.")

    parser.add_argument("--train-dir", type=str, default="train_data")
    parser.add_argument("--contact-eids", type=str, default="data/contact_eids.csv")
    parser.add_argument("--eval-user-events", type=str, default="data/eval_user_events.pq")
    parser.add_argument("--eval-users", type=str, default="data/eval_users.csv")
    parser.add_argument("--synth-threshold", type=str, default="2026-04-08T00:00:00")
    parser.add_argument("--max-eval-users", type=int, default=100_000)
    parser.add_argument("--processed-dir", type=str, default="data/processed")

    parser.add_argument(
        "--train-path",
        type=str,
        default=None,
        help="Optional explicit path to train interactions. If not set, uses processed-dir/train_interactions.parquet.",
    )
    parser.add_argument(
        "--history-path",
        type=str,
        default=None,
        help="Optional explicit path to eval history. If not set, uses processed-dir/eval_history.parquet.",
    )
    parser.add_argument(
        "--targets-path",
        type=str,
        default=None,
        help="Optional explicit path to eval targets. If not set, uses processed-dir/eval_targets.parquet.",
    )
    parser.add_argument(
        "--user-buckets-path",
        type=str,
        default=None,
        help="Optional explicit path to eval user buckets. If not set, uses processed-dir/eval_users_buckets.parquet.",
    )
    parser.add_argument(
        "--predictions-out",
        type=str,
        default="submissions/local_eval_predictions.parquet",
        help="Where to save local-eval predictions.",
    )
    parser.add_argument(
        "--metrics-dir",
        type=str,
        default="metrics",
        help="Where to save metrics JSON reports.",
    )
    args = parser.parse_args()

    logger.info('Setting up data directory...')
    processed_dir = Path(args.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    if args.prepare_data:
        train_path, history_path, targets_path = _prepare_local_eval(
            train_dir=args.train_dir,
            contact_eids_path=args.contact_eids,
            out_dir=args.processed_dir,
            synth_threshold=args.synth_threshold,
            max_eval_users=args.max_eval_users,
        )
        _prepare_test(
            eval_user_events_path=args.eval_user_events,
            eval_users_path=args.eval_users,
            out_dir=args.processed_dir,
        )
    else:
        logger.info('All data already set up.')
        train_path = args.train_path or str(processed_dir / "train_interactions.parquet")
        history_path = args.history_path or str(processed_dir / "eval_history.parquet")
        targets_path = args.targets_path or str(processed_dir / "eval_targets.parquet")
    user_buckets_path = args.user_buckets_path or str(processed_dir / "eval_users_buckets.parquet")

    logger.info('Reading dataframes...')
    train_df = _read_df(train_path)
    history_df = _read_df(history_path)
    targets_df = _read_df(targets_path)
    user_buckets_df = _read_df(user_buckets_path) if Path(user_buckets_path).exists() else None
    logger.info('Read successfully.')

    model = MODEL_REGISTRY[args.model]()
    logger.info('Starting model evaluation')
    scores = evaluate_model(
        model,
        train_df,
        history_df,
        targets_df,
        k=args.k,
        user_buckets=user_buckets_df,
    )
    logger.info('Got model scores.')

    logger.info('Predicting items...')
    eval_users = targets_df.get_column("user_id").unique().cast(pl.UInt32)
    predictions = model.recommend(eval_users, k=args.k, user_history=history_df, exclude_seen=True)
    logger.info('Predicted successfully.')

    predictions_out = Path(args.predictions_out)
    predictions_out.parent.mkdir(parents=True, exist_ok=True)
    if predictions_out.suffix == ".csv":
        predictions.write_csv(str(predictions_out))
    else:
        predictions.write_parquet(str(predictions_out))

    metrics_dir = Path(args.metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    metrics_report = {
        "model": args.model,
        "k": args.k,
        "timestamp": timestamp,
        "recall@k": scores["recall@k"],
        "ndcg@k": scores["ndcg@k"],
    }
    by_bucket = scores.get("by_bucket", {})
    if isinstance(by_bucket, dict):
        metrics_report["by_bucket"] = {
            bn: {
                "recall@k": bm["recall@k"],
                "ndcg@k": bm["ndcg@k"],
                "users": int(bm["users"]),
            }
            for bn, bm in sorted(by_bucket.items())
        }
    metrics_path = metrics_dir / f"metrics_{args.model}_k{args.k}_{timestamp}.json"
    metrics_path.write_text(json.dumps(metrics_report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Metrics saved to {metrics_path}")

    print(f"model={args.model}")
    print(f"recall@{args.k}={scores['recall@k']:.6f}")
    print(f"ndcg@{args.k}={scores['ndcg@k']:.6f}")
    if isinstance(by_bucket, dict):
        for bucket_name in sorted(by_bucket):
            bucket_metrics = by_bucket[bucket_name]
            print(
                f"bucket={bucket_name} "
                f"users={int(bucket_metrics['users'])} "
                f"recall@{args.k}={bucket_metrics['recall@k']:.6f} "
                f"ndcg@{args.k}={bucket_metrics['ndcg@k']:.6f}"
            )
    print(f"predictions_saved={predictions_out}")


if __name__ == "__main__":
    main()
