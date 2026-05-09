from __future__ import annotations

import logging

import polars as pl

from .Base import BaseModel

logger = logging.getLogger(__name__)

VERTICAL_THRESHOLD = 0.9
BUCKET_SPECS: tuple[tuple[str, frozenset[int]], ...] = (
    ("v0", frozenset({0})),
    ("v2", frozenset({2})),
    ("v3", frozenset({3})),
    ("v4", frozenset({4})),
    ("v57", frozenset({5, 7})),
)


class BucketedTopPopularModel(BaseModel):
    def __init__(self, config: dict | None = None):
        super().__init__(config)
        self.item_features_path = self.config.get("item_features_path", "data/item_features.parquet")
        self.contact_eids_path = self.config.get("contact_eids_path", "data/contact_eids.csv")
        # Global top for holdout buckets
        self._global_top = pl.DataFrame({"item_id": [], "score": []})
        # Vertical-specific top for each bucket
        self._bucket_tops: dict[str, pl.DataFrame] = {}
        self._item_vertical = pl.DataFrame({"item_id": [], "vertical_id": []})

    def _read_item_verticals(self) -> pl.DataFrame:
        logger.info(f"Reading item features from {self.item_features_path}")
        item_features = pl.read_parquet(self.item_features_path)
        if "vertical_id" in item_features.columns:
            vertical_col = "vertical_id"
        elif "mapped_vertical_id" in item_features.columns:
            vertical_col = "mapped_vertical_id"
        else:
            raise ValueError(
                "item_features must contain either 'vertical_id' or 'mapped_vertical_id'"
            )
        return (
            item_features.select(["item_id", vertical_col])
            .rename({vertical_col: "vertical_id"})
            .with_columns(
                pl.col("item_id").cast(pl.UInt32),
                pl.col("vertical_id").cast(pl.Int32),
            )
        )

    @staticmethod
    def _top_pop(df: pl.DataFrame) -> pl.DataFrame:
        return (
            df.group_by("item_id")
            .agg(pl.len().alias("score"))
            .sort("score", descending=True)
            .with_columns(
                pl.col("item_id").cast(pl.UInt32),
                pl.col("score").cast(pl.Float64),
            )
        )

    @staticmethod
    def _cross_join_efficient(left: pl.DataFrame, right: pl.DataFrame) -> pl.DataFrame:
        right_lists = right.select(pl.all().implode())
        return left.join(right_lists, how="cross").explode(right.columns)

    def fit(self, train_data: pl.DataFrame) -> None:
        logger.info(f"fit: train_data rows={train_data.height}, cols={train_data.columns}")
        self._item_vertical = self._read_item_verticals()
        logger.info("fit: filtering contact eids")
        contact_eids = pl.read_csv(self.contact_eids_path)
        train_data = train_data.filter(pl.col("eid").is_in(contact_eids['mapped_eid']))
        logger.info(f"fit: after eid filter rows={train_data.height}")
        logger.info("fit: joining with item_vertical")
        train_with_vertical = train_data.join(self._item_vertical, on="item_id", how="left")
        logger.info(f"fit: joined rows={train_with_vertical.height}")

        logger.info("fit: computing global top_pop")
        self._global_top = self._top_pop(train_with_vertical.select(["item_id"]))
        logger.info(f"fit: global_top items={self._global_top.height}")
        self._bucket_tops = {}
        for bucket_name, vertical_ids in BUCKET_SPECS:
            logger.info(f"fit: computing top_pop for bucket {bucket_name}")
            bucket_df = train_with_vertical.filter(pl.col("vertical_id").is_in(list(vertical_ids)))
            self._bucket_tops[bucket_name] = self._top_pop(bucket_df.select(["item_id"]))

    def _assign_user_buckets(self, user_ids: pl.Series, user_history: pl.DataFrame) -> pl.DataFrame:
        logger.info(f"assign_user_buckets: {len(user_ids)} users, history rows={user_history.height}")
        users = pl.DataFrame({"user_id": user_ids.cast(pl.UInt32)}).unique().sort("user_id")
        logger.info("assign_user_buckets: joining history with verticals")
        history_with_vertical = user_history.join(self._item_vertical, on="item_id", how="left")
        user_vertical = (
            history_with_vertical.select(["user_id", "item_id", "vertical_id"])
            .drop_nulls("vertical_id")
            .unique(subset=["user_id", "item_id"])
            .group_by(["user_id", "vertical_id"])
            .agg(pl.len().alias("n_in_v"))
        )
        user_total = user_vertical.group_by("user_id").agg(pl.col("n_in_v").sum().alias("n_total"))

        focused_parts: list[pl.DataFrame] = []
        for bucket_name, vertical_ids in BUCKET_SPECS:
            focused = (
                user_vertical.filter(pl.col("vertical_id").is_in(list(vertical_ids)))
                .group_by("user_id")
                .agg(pl.col("n_in_v").sum().alias("n_in_bucket"))
                .join(user_total, on="user_id", how="inner")
                .with_columns((pl.col("n_in_bucket") / pl.col("n_total")).alias("frac"))
                .filter(pl.col("frac") >= VERTICAL_THRESHOLD)
                .select("user_id")
                .with_columns(pl.lit(bucket_name).alias("bucket"))
            )
            focused_parts.append(focused)

        focused_users = pl.concat(focused_parts) if focused_parts else pl.DataFrame({"user_id": [], "bucket": []})
        focused_users = focused_users.unique(subset=["user_id"], keep="first")

        return users.join(focused_users, on="user_id", how="left").with_columns(
            pl.col("bucket").fill_null("holdout")
        )

    def recommend(
        self,
        user_ids: pl.Series,
        k: int = 160,
        user_history: pl.DataFrame | None = None,
        exclude_seen: bool = True,
    ) -> pl.DataFrame:
        BATCH = 500
        users = pl.DataFrame({"user_id": user_ids.cast(pl.UInt32)}).unique()
        logger.info(f"recommend: {users.height} users, k={k}, has_history={user_history is not None}")

        def _batch_cross(left: pl.DataFrame, right: pl.DataFrame, tag: str = "") -> pl.DataFrame:
            n_batches = (left.height + BATCH - 1) // BATCH
            logger.info(f"  batch_cross {tag}: {left.height} users, right={right.height} items, {n_batches} batches")
            parts = []
            for i in range(0, left.height, BATCH):
                parts.append(
                    self._cross_join_efficient(left.slice(i, BATCH), right).select(
                        pl.col("user_id"),
                        pl.col("item_id"),
                        pl.col("score"),
                        pl.col("rank").cast(pl.UInt16),
                    )
                )
            result = pl.concat(parts)
            logger.info(f"  batch_cross {tag}: done, {result.height} rows")
            return result

        if user_history is None or user_history.is_empty():
            top_k = self._global_top.head(k).with_row_index(name="rank", offset=1)
            return _batch_cross(users, top_k, "no-history").sort(["user_id", "rank"])

        logger.info("recommend: assigning user buckets")
        user_buckets = self._assign_user_buckets(users.get_column("user_id"), user_history)
        rec_parts: list[pl.DataFrame] = []
        for bucket_name, _vertical_ids in BUCKET_SPECS:
            bucket_users = user_buckets.filter(pl.col("bucket") == bucket_name).select("user_id")
            if bucket_users.is_empty():
                continue
            logger.info(f"recommend: bucket {bucket_name}, {bucket_users.height} users")
            top_source = self._bucket_tops.get(bucket_name, self._global_top)
            top_k = top_source.head(k).with_row_index(name="rank", offset=1)
            rec_parts.append(_batch_cross(bucket_users, top_k, bucket_name))

        holdout_users = user_buckets.filter(pl.col("bucket") == "holdout").select("user_id")
        if not holdout_users.is_empty():
            logger.info(f"recommend: holdout bucket, {holdout_users.height} users")
            global_k = self._global_top.head(k).with_row_index(name="rank", offset=1)
            rec_parts.append(_batch_cross(holdout_users, global_k, "holdout"))

        if not rec_parts:
            logger.warning("recommend: no recommendations produced")
            return pl.DataFrame(
                schema={
                    "user_id": pl.UInt32,
                    "item_id": pl.UInt32,
                    "score": pl.Float64,
                    "rank": pl.UInt16,
                }
            )

        logger.info("recommend: concatenating results")
        return pl.concat(rec_parts).sort(["user_id", "rank"])
