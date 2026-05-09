from __future__ import annotations

import math

import polars as pl


class RecallAtK:
    def __init__(self, k: int = 160):
        self.k = k

    def compute(self, predictions: pl.DataFrame, targets: pl.DataFrame) -> float:
        pred_k = (
            predictions.sort(["user_id", "rank"])
            .group_by("user_id", maintain_order=True)
            .agg(pl.col("item_id").head(self.k).alias("pred_items"))
        )
        gt = targets.group_by("user_id").agg(pl.col("item_id").unique().alias("gt_items"))

        joined = pred_k.join(gt, on="user_id", how="inner")
        if joined.height == 0:
            return 0.0

        per_user = []
        for row in joined.iter_rows(named=True):
            pred_set = set(int(x) for x in row["pred_items"])
            gt_set = set(int(x) for x in row["gt_items"])
            if not gt_set:
                continue
            per_user.append(len(pred_set & gt_set) / len(gt_set))

        if not per_user:
            return 0.0
        return float(sum(per_user) / len(per_user))


class NDCGAtK:
    def __init__(self, k: int = 160):
        self.k = k

    def compute(self, predictions: pl.DataFrame, targets: pl.DataFrame) -> float:
        pred_k = (
            predictions.sort(["user_id", "rank"])
            .group_by("user_id", maintain_order=True)
            .agg(pl.col("item_id").head(self.k).alias("pred_items"))
        )
        gt = targets.group_by("user_id").agg(pl.col("item_id").unique().alias("gt_items"))

        joined = pred_k.join(gt, on="user_id", how="inner")
        if joined.height == 0:
            return 0.0

        def _dcg(pred_items: list[int], gt_set: set[int]) -> float:
            value = 0.0
            for idx, item in enumerate(pred_items, start=1):
                if int(item) in gt_set:
                    value += 1.0 / math.log2(idx + 1)
            return value

        per_user = []
        for row in joined.iter_rows(named=True):
            pred_items = [int(x) for x in row["pred_items"]][: self.k]
            gt_set = {int(x) for x in row["gt_items"]}
            if not gt_set:
                continue
            dcg = _dcg(pred_items, gt_set)
            ideal_len = min(len(gt_set), self.k)
            idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_len + 1))
            per_user.append(dcg / idcg if idcg > 0 else 0.0)

        if not per_user:
            return 0.0
        return float(sum(per_user) / len(per_user))
