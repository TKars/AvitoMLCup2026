from __future__ import annotations

import logging
import argparse
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s | %(levelname)s | %(message)s', 
                    datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)

DEFAULT_SYNTH_THRESHOLD = "2026-04-01T00:00:00" 
GAP_HOURS = 12
K = 160
MIN_USERS_PER_ITEM = 2
QUOTA_PER_VERTICAL = 10_000
HOLDOUT_QUOTA = 10_000
N_HOLDOUT_BUCKETS = 5
VERTICAL_THRESHOLD = 0.9
BUCKET_SPECS: tuple[tuple[str, frozenset[int]], ...] = (
    ("v0", frozenset({0})),
    ("v2", frozenset({2})),
    ("v3", frozenset({3})),
    ("v4", frozenset({4})),
    ("v57", frozenset({5, 7})),
)


def _print_progress(prefix: str, current: int, total: int) -> None:
    total = max(total, 1)
    current = min(current, total)
    width = 28
    filled = int(width * current / total)
    bar = f"[{'#' * filled}{'.' * (width - filled)}]"
    pct = int(current / total * 100)
    print(
        f"\r{prefix} {bar} {pct:>3}% ({current}/{total})",
        end="",
        flush=True,
    )
    if current == total:
        print()


def _split_train_parts(
    train_src_dir: str,
    threshold_ms: int,
    eval_start_ms: int,
    contact_eids: pl.Series,
    out_dir: str,
) -> tuple[str, str]:
    
    '''
    train_src_dir    : directory where initial train files are located
    threshold_ms : time for train/eval split. any user-item interaction happened BEFORE threshold_ms appears in train
    eval_start_ms: time for train/eval split. any user-item interaction happened AFTER eval_start_ms appears in eval
    contact_eids : registry of useful interaction types. Used for filtering of insignificant interactions
    out_dir      : directort where spiltted train/eval parquet files will be stored
    '''


    train_dir = Path(out_dir) / "train_hist_parts"
    eval_dir  = Path(out_dir) / "eval_contact_parts"

    train_src_parts = sorted(Path(train_src_dir).glob("part_*.parquet"))
    train_parts = list(train_dir.glob("*.parquet"))
    eval_parts  = list(eval_dir.glob("*.parquet"))
    
    logging.info('Checking if train parts are already split and preset in output dir')
    # Check if train parts are already present in the output directory
    if (train_parts and eval_parts) and (len(train_parts) == len(eval_parts)):
        logging.info(f'Found {len(train_parts)} partitions. Using them in further processing.')
        return str(train_parts[0].parent), str(eval_parts[0].parent)

    logging.info('No partitions found. Starting from scratch.')
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    total = len(train_src_parts)
    for idx, part_path in enumerate(train_src_parts, start=1):
        part_scan = pl.scan_parquet(str(part_path))
        part_scan.filter(pl.col("timestamp") < threshold_ms).sink_parquet(
            str(train_dir / part_path.name)
        )
        part_scan.filter(
            (pl.col("timestamp") >= eval_start_ms) & pl.col("eid").is_in(contact_eids)
        ).sink_parquet(str(eval_dir / part_path.name))
        _print_progress("Splitting train parts", idx, total)
        if idx == 20: 
            return str(train_dir), str(eval_dir)

    return str(train_dir), str(eval_dir)


def _build_user_sample(
    train_hist: pl.LazyFrame,
    item_features_path: str,
    eligible_users: pl.DataFrame,
) -> pl.DataFrame:
    items_v = pl.scan_parquet(item_features_path).select(["item_id", "vertical_id"])
    logging.info('Collecting user-vertical statistics...')

    # User-vertical: counter of interactions
    user_vertical = (
        train_hist.select(["user_id", "item_id"])
        .unique()
        .join(items_v, on="item_id", how="inner")
        .group_by(["user_id", "vertical_id"])
        .agg(pl.len().alias("n_in_v"))
        .join(eligible_users.lazy(), on="user_id", how="inner")
        .collect()
    )
    logging.info(f'user_vertical collected: {user_vertical.height} rows')

    #  n_in_v: total number of user's interactions in train period.
    user_total = user_vertical.group_by("user_id").agg(
        pl.col("n_in_v").sum().alias("n_total")
    )
    logging.info(f'user_total computed: {user_total.height} users')

    parts: list[pl.DataFrame] = []
    logging.info('Assigning users to vertical-specific buckets...')
    for bucket_name, vertical_ids in BUCKET_SPECS:
        
        # user: interactions counter for specific vertical
        bucket_n = (
            user_vertical.filter(pl.col("vertical_id").is_in(list(vertical_ids)))
            .group_by("user_id")
            .agg(pl.col("n_in_v").sum().alias("n_in_bucket"))
        )
        logging.info(f'focused for {bucket_name}')

        # Consider user 'vertical-focused' only if (interactions with vertical[i] / interactions) > VERTICAL_THRESHOLD
        focused = (
            bucket_n.join(user_total, on="user_id")
            .with_columns((pl.col("n_in_bucket") / pl.col("n_total")).alias("frac"))
            .filter(pl.col("frac") >= VERTICAL_THRESHOLD)
            .select("user_id")
            .unique()
            .sort("user_id")
        )
        height = focused.height
        logging.info(f'Created focused for {bucket_name}')
        n = min(QUOTA_PER_VERTICAL, height)
        seed = 42 + sum(int(v) for v in vertical_ids)
        sample = focused.sample(n=n, seed=seed)
        logger.info(
            f"bucket {bucket_name} (verticals={sorted(vertical_ids)}): "
            f"{n}/{focused.height} eligible focused users"
        )
        parts.append(sample.with_columns(pl.lit(bucket_name).alias("bucket")))
    logging.info('Assigned.')
    bucketed = pl.concat([p.select("user_id") for p in parts]).unique()
    # Holdout: total / vertical buckets
    holdout_pool = eligible_users.join(bucketed.lazy(), on="user_id", how="anti").sort("user_id").collect()
    logger.info(f"Holdout pool: {holdout_pool.height}")
    for i in range(N_HOLDOUT_BUCKETS):
        if holdout_pool.height == 0:
            break
        n = min(HOLDOUT_QUOTA, holdout_pool.height)
        sample = holdout_pool.sample(n=n, seed=100 + i)
        logger.info(f"bucket h{i}: {n}/{holdout_pool.height}")
        parts.append(sample.with_columns(pl.lit(f"h{i}").alias("bucket")))
        holdout_pool = holdout_pool.join(sample, on="user_id", how="anti").sort("user_id")

    combined = pl.concat(parts) if parts else eligible_users.with_columns(
        pl.lit("h0").alias("bucket")
    )
    logger.info(f"Total sampled users: {combined['user_id'].n_unique()}")
    return combined


def _prepare_local_eval(
    train_src_dir: str,
    item_features_path: str,
    contact_eids_path: str,
    out_dir: str,
    synth_threshold: str,
    max_eval_users: int | None = 100_000,
) -> tuple[str, str, str]:

    logger.info(f'Setting up dttm variables...')
    threshold_dt = datetime.fromisoformat(synth_threshold)
    eval_start_dt = threshold_dt + timedelta(hours=GAP_HOURS)
    threshold_ms = int(threshold_dt.timestamp() * 1000)
    eval_start_ms = int(eval_start_dt.timestamp() * 1000)

    logger.info(f'Reading contact_eids...')
    contact_eids = pl.read_csv(contact_eids_path).get_column("mapped_eid").cast(pl.UInt32)

    logger.info(f'Starting _split_train_parts')
    train_hist_dir, eval_contact_dir = _split_train_parts(
        train_src_dir=train_src_dir,
        threshold_ms=threshold_ms,
        eval_start_ms=eval_start_ms,
        contact_eids=contact_eids,
        out_dir=out_dir)
    logger.info(f'Finished _split_train_parts')

    logger.info('Creating full TRAIN dataset from partitions...')
    train_hist = pl.scan_parquet(str(Path(train_hist_dir) / "*.parquet"))
    logger.info('Successfully created.')

    logger.info('Creating full EVAL dataset from partitions...')
    train_items_2u = (
        train_hist.group_by("item_id")
        .agg(pl.col("user_id").n_unique().alias("n_users"))
        .filter(pl.col("n_users") >= MIN_USERS_PER_ITEM)
        .select("item_id")
    )
    seen_pairs = train_hist.select("user_id", "item_id").unique()

    logger.info('Excluding seen items from eval...')

    # Candidates for evaluation targets: not in seen pairs, more than MIN_USERS_PER_ITEM interactions in train
    candidates = (
        pl.scan_parquet(str(Path(eval_contact_dir) / "*.parquet"))
        .join(train_items_2u, on="item_id", how="inner")
        .join(seen_pairs, on=["user_id", "item_id"], how="anti")
        .select("user_id", "item_id", "timestamp")
    )
    logger.info('Successfully excluded.')

    logger.info('Setting up eligible users...')
    eligible_users = candidates.select("user_id").unique().sort("user_id")
    # logger.info(f'Setted up. {len(eligible_users)} users are eligible.')
    logger.info('Building user sample')
    sampled = _build_user_sample(
        train_hist=train_hist,
        item_features_path=item_features_path,
        eligible_users=eligible_users,
    )
    logger.info('Succesfully built.')
    eval_users = sampled.lazy().select("user_id").unique().sort("user_id")
    if max_eval_users is not None:
        eval_users = eval_users.head(max_eval_users)

    sampled_users = eval_users.join(sampled.lazy(), on="user_id", how="inner")
    targets = (
        candidates.join(eval_users, on="user_id", how="inner")
        .sort(["user_id", "timestamp"])
        .group_by("user_id", maintain_order=True)
        .agg(pl.col("item_id").unique(maintain_order=True).head(K))
        .explode("item_id")
    )

    logger.info('Setting up pathes...')
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_path = str(out / "train_interactions.parquet")
    eval_hist_path = str(out / "eval_history.parquet")
    eval_target_path = str(out / "eval_targets.parquet")
    eval_users_path = out / "eval_users.parquet"
    eval_users_buckets_path = str(out / "eval_users_buckets.parquet")

    logger.info('Sinking dataframes to parquet...')
    eval_users.sink_parquet(eval_users_path)
    eval_users_scan = pl.scan_parquet(eval_users_path)
    sampled_users.sink_parquet(eval_users_buckets_path)

    train_hist.sink_parquet(train_path)
    logger.info('Heavy joins processing, may take several minutes...')
    train_hist.join(eval_users_scan, on="user_id", how="inner").sink_parquet(eval_hist_path)
    targets.join(eval_users_scan, on="user_id", how="inner").sink_parquet(eval_target_path)
    logger.info('Success')

    return train_path, eval_hist_path, eval_target_path


def _prepare_test(
    eval_user_events_path: str,
    eval_users_path: str,
    out_dir: str,
) -> tuple[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    test_history = pl.read_parquet(eval_user_events_path)
    test_users = pl.read_csv(eval_users_path).select("user_id").unique()

    history_path = str(out / "test_history.parquet")
    users_path = str(out / "test_users.parquet")
    test_history.write_parquet(history_path)
    test_users.write_parquet(users_path)
    return history_path, users_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train/eval/test datasets for unified recommendation API.")
    parser.add_argument("--train-src-dir", type=str, default="train_data")
    parser.add_argument("--item-features", type=str, default="data/item_features.parquet")
    parser.add_argument("--contact-eids", type=str, default="data/contact_eids.csv")
    parser.add_argument("--eval-user-events", type=str, default="data/eval_user_events.pq")
    parser.add_argument("--eval-users", type=str, default="data/eval_users.csv")
    parser.add_argument("--out-dir", type=str, default="data/processed")
    parser.add_argument("--synth-threshold", type=str, default=DEFAULT_SYNTH_THRESHOLD)
    parser.add_argument("--max-eval-users", type=int, default=100_000)
    parser.add_argument(
        "--polars-verbose",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Polars native progress/verbose output for lazy query execution.",
    )
    args = parser.parse_args()

    pl.Config.set_verbose(args.polars_verbose)

    logger.info(f'Starting _preparing_local_eval')
    train_path, eval_hist_path, eval_target_path = _prepare_local_eval(
        train_src_dir=args.train_src_dir,
        item_features_path=args.item_features,
        contact_eids_path=args.contact_eids,
        out_dir=args.out_dir,
        synth_threshold=args.synth_threshold,
        max_eval_users=args.max_eval_users,
    )
    logger.info(f'Finished _preparing_local_eval')

    test_hist_path, test_users_path = _prepare_test(
        eval_user_events_path=args.eval_user_events,
        eval_users_path=args.eval_users,
        out_dir=args.out_dir,
    )

    print("Prepared datasets:")
    print(f"  train: {train_path}")
    print(f"  eval history: {eval_hist_path}")
    print(f"  eval targets: {eval_target_path}")
    print(f"  test history: {test_hist_path}")
    print(f"  test users: {test_users_path}")


if __name__ == "__main__":
    main()
