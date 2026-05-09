from __future__ import annotations

from abc import ABC, abstractmethod

import polars as pl


class BaseModel(ABC):
    def __init__(self, config: dict | None = None):
        self.config = config or {}

    @abstractmethod
    def fit(self, train_data: pl.DataFrame) -> None:
        """Fit model on interactions with columns user_id/item_id (and optional extras)."""

    @abstractmethod
    def recommend(
        self,
        user_ids: pl.Series,
        k: int = 160,
        user_history: pl.DataFrame | None = None,
        exclude_seen: bool = True,
    ) -> pl.DataFrame:
        """
        Return recommendations with schema:
        user_id (UInt32), item_id (UInt32), score (Float64), rank (UInt16).
        """