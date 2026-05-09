from __future__ import annotations

import polars as pl

from .Base import BaseModel


class TopPopularModel(BaseModel):
    def __init__(self, config: dict | None = None):
        super().__init__(config)
        self._top_items = pl.DataFrame({"item_id": [], "score": []})

    def fit(self, train_data: pl.DataFrame) -> None:

        # contact_eids = pl.read_csv('data/contact_eids.csv')['mapped_eid'].to_list()

        # print('starting agg')
        # hyp_df = train_data.with_columns(
        #     *[(pl.col("eid") == i).cast(pl.Int8).alias(f"eid{i}_flg") for i in range(17)]
        # ).group_by(["user_id", "item_id"]).agg(
        #     *[pl.max(f"eid{i}_flg") for i in range(17)]
        # )
        # print('agg done.')
        # hyp_df = hyp_df.with_columns(pl.max_horizontal([f"eid{i}_flg" for i in contact_eids if i in contact_eids]).alias("tgt"))
        # counter_df = hyp_df.group_by(['item_id']).agg(pl.col('tgt').sum().alias('score'), pl.col('eid7_flg').sum().alias('impr_cnt'))
        counter_df = pl.read_parquet('data/top_stats.parquet')
        self._top_items = (
            counter_df
            .sort("score", descending=True)
            .with_columns(
                pl.col("item_id").cast(pl.UInt32),
                pl.col("score").cast(pl.Float64),
            )
        )

    def recommend(
        self,
        user_ids: pl.Series,
        k: int = 160,
        user_history: pl.DataFrame | None = None,
        exclude_seen: bool = True,
    ) -> pl.DataFrame:
        users = pl.DataFrame({"user_id": user_ids.cast(pl.UInt32)})
        top_k = self._top_items.head(k).with_row_index(name="rank", offset=1)
        return (
            users.join(top_k, how="cross")
            .select(
                pl.col("user_id"),
                pl.col("item_id"),
                pl.col("score"),
                pl.col("rank").cast(pl.UInt16),
            )
            .sort(["user_id", "rank"])
        )
