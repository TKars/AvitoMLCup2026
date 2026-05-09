from __future__ import annotations

from collections import defaultdict

import polars as pl

from .Base import BaseModel


class SemanticCodebookTopPopularModel(BaseModel):
    """
    TopPopular with semantic-codebook reranking.
    Uses sid_0_y..sid_3_y proximity between user history and candidate items.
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
        self.pool_size = int(self.config.get("pool_size", 30_000))
        self.max_items_per_code = int(self.config.get("max_items_per_code", 2_000))
        self.popularity_weight = float(self.config.get("popularity_weight", 0.2))

        self._top_items = pl.DataFrame({"item_id": [], "score": []})
        self._item_codes: dict[int, tuple[int, ...]] = {}
        self._posting: list[dict[int, list[int]]] = []

    def fit(self, train_data: pl.DataFrame) -> None:
        top_items = (
            train_data.group_by("item_id")
            .agg(pl.len().alias("score"))
            .sort("score", descending=True)
            .with_columns(
                pl.col("item_id").cast(pl.UInt32),
                pl.col("score").cast(pl.Float64),
            )
        )
        self._top_items = top_items
        top_pool = top_items.head(self.pool_size).select("item_id")

        item_features = pl.read_parquet(self.item_features_path)
        missing = [c for c in self.codebook_cols if c not in item_features.columns]
        if missing:
            raise ValueError(f"Missing codebook columns in item_features: {missing}")

        feature_df = (
            item_features.select(["item_id", *self.codebook_cols])
            .join(top_pool, on="item_id", how="inner")
            .with_columns(pl.col("item_id").cast(pl.UInt32))
        )

        self._item_codes = {}
        for row in feature_df.iter_rows(named=True):
            item_id = int(row["item_id"])
            self._item_codes[item_id] = tuple(int(row[col]) for col in self.codebook_cols)

        posting: list[dict[int, list[int]]] = [defaultdict(list) for _ in self.codebook_cols]
        for item_id, codes in self._item_codes.items():
            for i, code in enumerate(codes):
                bucket = posting[i][int(code)]
                if len(bucket) < self.max_items_per_code:
                    bucket.append(item_id)
        self._posting = posting

    def recommend(
        self,
        user_ids: pl.Series,
        k: int = 160,
        user_history: pl.DataFrame | None = None,
        exclude_seen: bool = True,
    ) -> pl.DataFrame:
        users = user_ids.cast(pl.UInt32).to_list()
        if user_history is None or user_history.is_empty():
            top_k = self._top_items.head(k).with_row_index(name="rank", offset=1)
            return (
                pl.DataFrame({"user_id": users})
                .join(top_k, how="cross")
                .select(
                    pl.col("user_id").cast(pl.UInt32),
                    pl.col("item_id").cast(pl.UInt32),
                    pl.col("score").cast(pl.Float64),
                    pl.col("rank").cast(pl.UInt16),
                )
                .sort(["user_id", "rank"])
            )

        history_map: dict[int, set[int]] = {}
        for row in (
            user_history.select("user_id", "item_id")
            .group_by("user_id")
            .agg(pl.col("item_id"))
            .iter_rows(named=True)
        ):
            history_map[int(row["user_id"])] = {int(x) for x in row["item_id"]}

        pop_prior = {
            int(row["item_id"]): float(row["score"])
            for row in self._top_items.head(self.pool_size).iter_rows(named=True)
        }
        max_pop = max(pop_prior.values()) if pop_prior else 1.0

        rows: list[dict] = []
        fallback_items = [int(x) for x in self._top_items.get_column("item_id").head(max(k, 500)).to_list()]
        for user_id in users:
            seen = history_map.get(int(user_id), set())
            code_freq: list[defaultdict[int, int]] = [defaultdict(int) for _ in self.codebook_cols]
            for item_id in seen:
                codes = self._item_codes.get(item_id)
                if codes is None:
                    continue
                for i, code in enumerate(codes):
                    code_freq[i][code] += 1

            candidate_scores: defaultdict[int, float] = defaultdict(float)
            for i, freq_map in enumerate(code_freq):
                if i >= len(self.codebook_weights):
                    break
                w = float(self.codebook_weights[i])
                total = sum(freq_map.values())
                if total == 0:
                    continue
                for code, cnt in freq_map.items():
                    for cand_item in self._posting[i].get(int(code), []):
                        candidate_scores[cand_item] += w * (cnt / total)

            scored_items: list[tuple[int, float]] = []
            for item_id, sim_score in candidate_scores.items():
                if exclude_seen and item_id in seen:
                    continue
                pop = pop_prior.get(item_id, 0.0) / max_pop
                score = sim_score + self.popularity_weight * pop
                scored_items.append((item_id, float(score)))
            scored_items.sort(key=lambda x: x[1], reverse=True)

            chosen = scored_items[:k]
            if len(chosen) < k:
                used = {it for it, _ in chosen}
                for item_id in fallback_items:
                    if item_id in used:
                        continue
                    if exclude_seen and item_id in seen:
                        continue
                    pop = pop_prior.get(item_id, 0.0) / max_pop
                    chosen.append((item_id, self.popularity_weight * pop))
                    if len(chosen) >= k:
                        break

            for rank, (item_id, score) in enumerate(chosen[:k], start=1):
                rows.append(
                    {
                        "user_id": int(user_id),
                        "item_id": int(item_id),
                        "score": float(score),
                        "rank": rank,
                    }
                )

        return pl.DataFrame(rows).with_columns(
            pl.col("user_id").cast(pl.UInt32),
            pl.col("item_id").cast(pl.UInt32),
            pl.col("score").cast(pl.Float64),
            pl.col("rank").cast(pl.UInt16),
        )
