from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import polars as pl

from .Base import BaseModel


class ALSModel(BaseModel):
    """
    Lightweight implicit ALS implementation for baseline experiments.
    It is intentionally simple and trains on deduplicated user-item pairs.
    """

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        self.factors = int(self.config.get("factors", 32))
        self.reg = float(self.config.get("reg", 0.05))
        self.alpha = float(self.config.get("alpha", 20.0))
        self.iterations = int(self.config.get("iterations", 8))
        self.seed = int(self.config.get("seed", 42))
        self.max_users = int(self.config.get("max_users", 120_000))
        self.max_items = int(self.config.get("max_items", 120_000))
        self.fallback_k = int(self.config.get("fallback_k", 200))

        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None
        self.user2idx: dict[int, int] = {}
        self.item2idx: dict[int, int] = {}
        self.idx2item: list[int] = []
        self.user_items: dict[int, list[tuple[int, float]]] = {}
        self.popular_items: list[int] = []

    def fit(self, train_data: pl.DataFrame) -> None:
        interactions = train_data.select("user_id", "item_id").unique()

        top_users = (
            interactions.group_by("user_id")
            .agg(pl.len().alias("cnt"))
            .sort("cnt", descending=True)
            .head(self.max_users)
            .select("user_id")
        )
        top_items = (
            interactions.group_by("item_id")
            .agg(pl.len().alias("cnt"))
            .sort("cnt", descending=True)
            .head(self.max_items)
            .select("item_id")
        )
        filtered = interactions.join(top_users, on="user_id").join(top_items, on="item_id")

        users = filtered.get_column("user_id").unique().to_list()
        items = filtered.get_column("item_id").unique().to_list()
        self.user2idx = {int(u): i for i, u in enumerate(users)}
        self.item2idx = {int(it): j for j, it in enumerate(items)}
        self.idx2item = [int(it) for it in items]

        user_items_idx: defaultdict[int, list[int]] = defaultdict(list)
        item_users_idx: defaultdict[int, list[int]] = defaultdict(list)
        for row in filtered.iter_rows(named=True):
            u = self.user2idx[int(row["user_id"])]
            i = self.item2idx[int(row["item_id"])]
            user_items_idx[u].append(i)
            item_users_idx[i].append(u)

        self.user_items = {
            u: [(i, 1.0) for i in item_ids] for u, item_ids in user_items_idx.items()
        }

        self.popular_items = [
            int(row["item_id"])
            for row in (
                filtered.group_by("item_id")
                .agg(pl.len().alias("cnt"))
                .sort("cnt", descending=True)
                .head(self.fallback_k)
                .iter_rows(named=True)
            )
        ]

        rng = np.random.default_rng(self.seed)
        n_users = len(users)
        n_items = len(items)
        self.user_factors = rng.normal(0, 0.01, size=(n_users, self.factors))
        self.item_factors = rng.normal(0, 0.01, size=(n_items, self.factors))

        eye = np.eye(self.factors)
        for _ in range(self.iterations):
            yty = self.item_factors.T @ self.item_factors
            for u in range(n_users):
                item_ids = user_items_idx.get(u, [])
                if not item_ids:
                    continue
                A = yty + self.reg * eye
                b = np.zeros(self.factors)
                for i in item_ids:
                    y_i = self.item_factors[i]
                    c_ui = 1.0 + self.alpha
                    A += (c_ui - 1.0) * np.outer(y_i, y_i)
                    b += c_ui * y_i
                self.user_factors[u] = np.linalg.solve(A, b)

            xtx = self.user_factors.T @ self.user_factors
            for i in range(n_items):
                user_ids = item_users_idx.get(i, [])
                if not user_ids:
                    continue
                A = xtx + self.reg * eye
                b = np.zeros(self.factors)
                for u in user_ids:
                    x_u = self.user_factors[u]
                    c_ui = 1.0 + self.alpha
                    A += (c_ui - 1.0) * np.outer(x_u, x_u)
                    b += c_ui * x_u
                self.item_factors[i] = np.linalg.solve(A, b)

    def recommend(
        self,
        user_ids: pl.Series,
        k: int = 160,
        user_history: pl.DataFrame | None = None,
        exclude_seen: bool = True,
    ) -> pl.DataFrame:
        if self.user_factors is None or self.item_factors is None:
            raise ValueError("Model is not fitted.")

        history_map: dict[int, set[int]] = {}
        if user_history is not None:
            for row in (
                user_history.select("user_id", "item_id")
                .group_by("user_id")
                .agg(pl.col("item_id"))
                .to_dicts()
            ):
                history_map[int(row["user_id"])] = {int(x) for x in row["item_id"]}

        rows: list[dict] = []
        for user_id in user_ids.cast(pl.UInt32).to_list():
            seen = history_map.get(int(user_id), set())
            u_idx = self.user2idx.get(int(user_id))

            if u_idx is not None:
                scores = self.item_factors @ self.user_factors[u_idx]
                ranking = np.argsort(-scores)
                chosen: list[tuple[int, float]] = []
                for idx in ranking:
                    item_id = self.idx2item[int(idx)]
                    if exclude_seen and item_id in seen:
                        continue
                    chosen.append((item_id, float(scores[idx])))
                    if len(chosen) >= k:
                        break
            else:
                chosen = []

            if len(chosen) < k:
                used = {item for item, _ in chosen}
                for item in self.popular_items:
                    if exclude_seen and item in seen:
                        continue
                    if item in used:
                        continue
                    chosen.append((item, 0.0))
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
