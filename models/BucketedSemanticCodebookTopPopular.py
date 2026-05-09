from __future__ import annotations

import logging
from collections import defaultdict

import polars as pl

from .Base import BaseModel
from .BucketedTopPopular import BUCKET_SPECS, VERTICAL_THRESHOLD

logger = logging.getLogger(__name__)


class BucketedSemanticCodebookTopPopularModel(BaseModel):
    """
    1) Assign user to vertical bucket (same logic as bucketed model).
    2) Build bucket-specific popular pools.
    3) Re-rank candidates inside the user's bucket by semantic codebook proximity.
    """

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        self.item_features_path = self.config.get("item_features_path", "data/item_features.parquet")
        self.codebook_cols: list[str] = list(
            self.config.get("codebook_cols", ["sid_0_y", "sid_1_y", "sid_2_y", "sid_3_y"])
        )
        self.codebook_weights: list[float] = list(
            self.config.get("codebook_weights", [1.0, 0.7, 0.5, 0.3])
        )
        self.pool_size_per_bucket = int(self.config.get("pool_size_per_bucket", 30_000))
        self.max_items_per_code = int(self.config.get("max_items_per_code", 2_000))
        self.popularity_weight = float(self.config.get("popularity_weight", 0.2))
        self.contact_eids_path = self.config.get("contact_eids_path", "data/contact_eids.csv")

        self._item_vertical = pl.DataFrame({"item_id": [], "vertical_id": []})
        self._item_codes: dict[int, tuple[int, ...]] = {}
        self._global_top = pl.DataFrame({"item_id": [], "score": []})
        self._bucket_tops: dict[str, pl.DataFrame] = {}
        self._bucket_posting: dict[str, list[dict[int, list[int]]]] = {}
        self._bucket_pop_prior: dict[str, dict[int, float]] = {}

    def _read_item_features(self) -> pl.DataFrame:
        logger.info(f"Reading item features from {self.item_features_path}")
        item_features = pl.read_parquet(self.item_features_path)
        if "vertical_id" in item_features.columns:
            vertical_col = "vertical_id"
        elif "mapped_vertical_id" in item_features.columns:
            vertical_col = "mapped_vertical_id"
        else:
            raise ValueError("item_features must contain 'vertical_id' or 'mapped_vertical_id'")

        missing = [c for c in self.codebook_cols if c not in item_features.columns]
        if missing:
            raise ValueError(f"Missing codebook columns in item_features: {missing}")

        return (
            item_features.select(["item_id", vertical_col, *self.codebook_cols])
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
        logger.info("fit: filtering contact eids")
        contact_eids = pl.read_csv(self.contact_eids_path).get_column("mapped_eid").cast(pl.UInt32)
        train_data = train_data.filter(pl.col("eid").is_in(contact_eids))
        logger.info(f"fit: after eid filter rows={train_data.height}")
        item_features = self._read_item_features()
        logger.info(f"fit: item_features rows={item_features.height}, cols={item_features.columns}")

        self._item_vertical = item_features.select(["item_id", "vertical_id"])
        logger.info("fit: building item codebook map")
        self._item_codes = {
            int(r["item_id"]): tuple(int(r[c]) for c in self.codebook_cols)
            for r in item_features.select(["item_id", *self.codebook_cols]).iter_rows(named=True)
        }
        logger.info(f"fit: item_codes map size={len(self._item_codes)}")

        logger.info("fit: joining train with item_vertical")
        train_with_meta = train_data.join(self._item_vertical, on="item_id", how="left")
        logger.info(f"fit: joined rows={train_with_meta.height}")

        logger.info("fit: computing global top_pop")
        self._global_top = self._top_pop(train_with_meta.select(["item_id"]))
        logger.info(f"fit: global_top items={self._global_top.height}")

        self._bucket_tops = {}
        self._bucket_posting = {}
        self._bucket_pop_prior = {}
        for bucket_name, vertical_ids in BUCKET_SPECS:
            logger.info(f"fit: processing bucket {bucket_name}")
            bucket_df = train_with_meta.filter(pl.col("vertical_id").is_in(list(vertical_ids)))
            top_df = self._top_pop(bucket_df.select(["item_id"])).head(self.pool_size_per_bucket)
            self._bucket_tops[bucket_name] = top_df
            logger.info(f"fit: bucket {bucket_name} top items={top_df.height}")

            pop_prior = {int(r["item_id"]): float(r["score"]) for r in top_df.iter_rows(named=True)}
            self._bucket_pop_prior[bucket_name] = pop_prior

            posting: list[dict[int, list[int]]] = [defaultdict(list) for _ in self.codebook_cols]
            for item_id in top_df.get_column("item_id").to_list():
                codes = self._item_codes.get(int(item_id))
                if codes is None:
                    continue
                for i, code in enumerate(codes):
                    bucket = posting[i][int(code)]
                    if len(bucket) < self.max_items_per_code:
                        bucket.append(int(item_id))
            self._bucket_posting[bucket_name] = posting
            logger.info(f"fit: bucket {bucket_name} posting built")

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

        parts: list[pl.DataFrame] = []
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
            parts.append(focused)

        focused_users = pl.concat(parts) if parts else pl.DataFrame({"user_id": [], "bucket": []})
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
        users = user_ids.cast(pl.UInt32).to_list()
        logger.info(f"recommend: {len(users)} users, k={k}, has_history={user_history is not None}")

        if user_history is None or user_history.is_empty():
            top_k = self._global_top.head(k).with_row_index(name="rank", offset=1)
            parts = []
            batch = 500
            n_batches = (len(users) + batch - 1) // batch
            logger.info(f"recommend (no-history): {n_batches} batches of {batch}")
            for start in range(0, len(users), batch):
                end = min(start + batch, len(users))
                parts.append(
                    self._cross_join_efficient(
                        pl.DataFrame({"user_id": users[start:end]}), top_k
                    ).select(
                        pl.col("user_id").cast(pl.UInt32),
                        pl.col("item_id").cast(pl.UInt32),
                        pl.col("score").cast(pl.Float64),
                        pl.col("rank").cast(pl.UInt16),
                    )
                )
            result = pl.concat(parts).sort(["user_id", "rank"])
            logger.info(f"recommend (no-history): done, {result.height} rows")
            return result

        logger.info("recommend: building history_map")
        history_map: dict[int, set[int]] = {}
        for row in (
            user_history.select("user_id", "item_id")
            .group_by("user_id")
            .agg(pl.col("item_id"))
            .iter_rows(named=True)
        ):
            history_map[int(row["user_id"])] = {int(x) for x in row["item_id"]}
        logger.info(f"recommend: history_map has {len(history_map)} users")

        logger.info("recommend: assigning user buckets")
        user_bucket_map = {
            int(r["user_id"]): str(r["bucket"])
            for r in self._assign_user_buckets(
                pl.Series("user_id", users, dtype=pl.UInt32),
                user_history,
            ).iter_rows(named=True)
        }
        logger.info(f"recommend: user_bucket_map has {len(user_bucket_map)} entries")

        logger.info("recommend: building global_fallback list")
        global_fallback = [int(x) for x in self._global_top.get_column("item_id").head(max(k, 500)).to_list()]
        USER_BATCH = 500
        parts: list[pl.DataFrame] = []
        batch_rows: list[dict] = []
        total_rows = 0
        for user_idx, user_id in enumerate(users):
            if (user_idx + 1) % 10000 == 0:
                logger.info(f"recommend: processed {user_idx + 1}/{len(users)} users, {total_rows} rows so far")
            seen = history_map.get(int(user_id), set())
            bucket_name = user_bucket_map.get(int(user_id), "holdout")
            if bucket_name == "holdout":
                pop_df = self._global_top.head(self.pool_size_per_bucket)
                pop_prior = {int(r["item_id"]): float(r["score"]) for r in pop_df.iter_rows(named=True)}
                posting = None
            else:
                pop_prior = self._bucket_pop_prior.get(bucket_name, {})
                posting = self._bucket_posting.get(bucket_name)

            max_pop = max(pop_prior.values()) if pop_prior else 1.0
            candidate_scores: defaultdict[int, float] = defaultdict(float)

            if posting is not None:
                code_freq: list[defaultdict[int, int]] = [defaultdict(int) for _ in self.codebook_cols]
                for item_id in seen:
                    codes = self._item_codes.get(item_id)
                    if codes is None:
                        continue
                    for i, code in enumerate(codes):
                        code_freq[i][code] += 1

                for i, freq_map in enumerate(code_freq):
                    if i >= len(self.codebook_weights):
                        break
                    w = float(self.codebook_weights[i])
                    total = sum(freq_map.values())
                    if total == 0:
                        continue
                    for code, cnt in freq_map.items():
                        for cand_item in posting[i].get(int(code), []):
                            candidate_scores[cand_item] += w * (cnt / total)

            scored: list[tuple[int, float]] = []
            for item_id, sim in candidate_scores.items():
                if exclude_seen and item_id in seen:
                    continue
                pop = pop_prior.get(item_id, 0.0) / max_pop
                scored.append((item_id, float(sim + self.popularity_weight * pop)))
            scored.sort(key=lambda x: x[1], reverse=True)

            chosen = scored[:k]
            if len(chosen) < k:
                used = {it for it, _ in chosen}
                bucket_fallback = list(pop_prior.keys()) if pop_prior else global_fallback
                for item_id in bucket_fallback:
                    if item_id in used:
                        continue
                    if exclude_seen and item_id in seen:
                        continue
                    pop = pop_prior.get(item_id, 0.0) / max_pop if pop_prior else 0.0
                    chosen.append((item_id, self.popularity_weight * pop))
                    if len(chosen) >= k:
                        break
                if len(chosen) < k:
                    used = {it for it, _ in chosen}
                    for item_id in global_fallback:
                        if item_id in used:
                            continue
                        if exclude_seen and item_id in seen:
                            continue
                        chosen.append((item_id, 0.0))
                        if len(chosen) >= k:
                            break

            batch_rows.extend(
                {
                    "user_id": int(user_id),
                    "item_id": int(item_id),
                    "score": float(score),
                    "rank": rank,
                }
                for rank, (item_id, score) in enumerate(chosen[:k], start=1)
            )

            total_rows += len(chosen)
            if (user_idx + 1) % USER_BATCH == 0 or user_idx == len(users) - 1:
                parts.append(pl.DataFrame(batch_rows))
                batch_rows = []

        logger.info(f"recommend: all users done, {total_rows} rows total, concatenating...")
        result = pl.concat(parts).with_columns(
            pl.col("user_id").cast(pl.UInt32),
            pl.col("item_id").cast(pl.UInt32),
            pl.col("score").cast(pl.Float64),
            pl.col("rank").cast(pl.UInt16),
        )
        logger.info(f"recommend: done, {result.height} rows")
        return result
