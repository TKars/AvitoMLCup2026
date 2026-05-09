from __future__ import annotations

from collections import Counter, defaultdict

import polars as pl

from .Base import BaseModel


class ItemKNNModel(BaseModel):
    def __init__(self, config: dict | None = None):
        super().__init__(config)
        self.max_items_per_user = int(self.config.get("max_items_per_user", 100))
        self.max_neighbors = int(self.config.get("max_neighbors", 200))
        self.fallback_k = int(self.config.get("fallback_k", 200))
        self.item_neighbors: dict[int, list[tuple[int, float]]] = {}
        self.popular_items: list[int] = []

    def fit(self, train_data: pl.DataFrame) -> None:
        interactions = (
            train_data.select("user_id", "item_id")
            .unique()
            .group_by("user_id")
            .agg(pl.col("item_id").head(self.max_items_per_user))
            .to_dicts()
        )

        co_counts: defaultdict[int, Counter[int]] = defaultdict(Counter)
        item_counts: Counter[int] = Counter()

        for row in interactions:
            items = [int(x) for x in row["item_id"]]
            unique_items = list(dict.fromkeys(items))
            for item in unique_items:
                item_counts[item] += 1
            for i, item_i in enumerate(unique_items):
                for item_j in unique_items[i + 1 :]:
                    co_counts[item_i][item_j] += 1
                    co_counts[item_j][item_i] += 1

        self.item_neighbors = {}
        for item_i, neighbors in co_counts.items():
            base = max(item_counts[item_i], 1)
            scored = [
                (item_j, float(c_ij / (base**0.5 * max(item_counts[item_j], 1) ** 0.5)))
                for item_j, c_ij in neighbors.items()
            ]
            scored.sort(key=lambda x: x[1], reverse=True)
            self.item_neighbors[item_i] = scored[: self.max_neighbors]

        self.popular_items = [item for item, _ in item_counts.most_common(self.fallback_k)]

    def recommend(
        self,
        user_ids: pl.Series,
        k: int = 160,
        user_history: pl.DataFrame | None = None,
        exclude_seen: bool = True,
    ) -> pl.DataFrame:
        if user_history is None:
            raise ValueError("ItemKNNModel requires user_history with user_id/item_id columns.")

        history_map: dict[int, list[int]] = {}
        for row in (
            user_history.select("user_id", "item_id")
            .group_by("user_id")
            .agg(pl.col("item_id"))
            .to_dicts()
        ):
            history_map[int(row["user_id"])] = [int(x) for x in row["item_id"]]

        rows: list[dict] = []
        for user_id in user_ids.cast(pl.UInt32).to_list():
            seen_items = set(history_map.get(int(user_id), []))
            scores: Counter[int] = Counter()

            for item in seen_items:
                for neigh, score in self.item_neighbors.get(item, []):
                    scores[neigh] += score

            if exclude_seen:
                for item in seen_items:
                    scores.pop(item, None)

            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
            if len(ranked) < k:
                for item in self.popular_items:
                    if exclude_seen and item in seen_items:
                        continue
                    if item not in dict(ranked):
                        ranked.append((item, 0.0))
                    if len(ranked) >= k:
                        break

            for rank, (item_id, score) in enumerate(ranked[:k], start=1):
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
