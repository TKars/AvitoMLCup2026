from __future__ import annotations

from collections import Counter, defaultdict
import random

import polars as pl
import torch
from torch import nn
import torch.nn.functional as F

from .Base import BaseModel


class _SASRecBackbone(nn.Module):
    def __init__(
        self,
        num_items: int,
        max_len: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        dropout: float,
    ):
        super().__init__()
        self.item_embedding = nn.Embedding(num_items + 1, d_model, padding_idx=0)
        self.pos_embedding = nn.Embedding(max_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.dropout = nn.Dropout(dropout)
        self.max_len = max_len

    def encode(self, seq_idx: torch.Tensor) -> torch.Tensor:
        # seq_idx: [B, L] with 0 as PAD
        device = seq_idx.device
        bsz, seqlen = seq_idx.shape
        pos = torch.arange(seqlen, device=device).unsqueeze(0).expand(bsz, seqlen)

        x = self.item_embedding(seq_idx) + self.pos_embedding(pos)
        x = self.dropout(x)
        key_padding_mask = seq_idx.eq(0)
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        return x


class SASRecModel(BaseModel):
    def __init__(self, config: dict | None = None):
        super().__init__(config)
        self.max_len = int(self.config.get("max_len", 100))
        self.hidden_dim = int(self.config.get("hidden_dim", 128))
        self.n_heads = int(self.config.get("n_heads", 4))
        self.n_layers = int(self.config.get("n_layers", 2))
        self.dropout = float(self.config.get("dropout", 0.2))
        self.epochs = int(self.config.get("epochs", 4))
        self.batch_size = int(self.config.get("batch_size", 256))
        self.lr = float(self.config.get("lr", 1e-3))
        self.weight_decay = float(self.config.get("weight_decay", 1e-5))
        self.negatives = int(self.config.get("negatives", 4))
        self.max_train_samples = int(self.config.get("max_train_samples", 1_500_000))
        self.max_samples_per_user = int(self.config.get("max_samples_per_user", 30))
        self.seed = int(self.config.get("seed", 42))
        self.infer_batch_size = int(self.config.get("infer_batch_size", 128))
        self.use_cuda = bool(self.config.get("use_cuda", True))

        if self.use_cuda and torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.model: _SASRecBackbone | None = None
        self.item2idx: dict[int, int] = {}
        self.idx2item: list[int] = []
        self.user_seq_idx: dict[int, list[int]] = {}
        self.popular_items: list[int] = []

    def _build_sequences(self, train_data: pl.DataFrame) -> dict[int, list[int]]:
        cols = ["user_id", "item_id"]
        if "timestamp" in train_data.columns:
            df = train_data.select(["user_id", "item_id", "timestamp"]).sort(["user_id", "timestamp"])
            grouped = df.group_by("user_id").agg(pl.col("item_id"))
        else:
            grouped = train_data.select(cols).group_by("user_id").agg(pl.col("item_id"))

        user_seq: dict[int, list[int]] = {}
        for row in grouped.iter_rows(named=True):
            uid = int(row["user_id"])
            seq = [int(x) for x in row["item_id"]]
            if len(seq) >= 2:
                user_seq[uid] = seq
        return user_seq

    def _prepare_training_samples(self) -> list[tuple[list[int], int]]:
        rng = random.Random(self.seed)
        samples: list[tuple[list[int], int]] = []
        for seq in self.user_seq_idx.values():
            start_pos = max(1, len(seq) - self.max_samples_per_user - 1)
            for pos in range(start_pos, len(seq)):
                hist = seq[max(0, pos - self.max_len) : pos]
                if not hist:
                    continue
                target = seq[pos]
                samples.append((hist, target))
        if len(samples) > self.max_train_samples:
            samples = rng.sample(samples, self.max_train_samples)
        return samples

    def fit(self, train_data: pl.DataFrame) -> None:
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)

        user_seq_raw = self._build_sequences(train_data)
        item_counts = Counter()
        for seq in user_seq_raw.values():
            item_counts.update(seq)
        self.popular_items = [item for item, _ in item_counts.most_common(2000)]

        unique_items = sorted(item_counts.keys())
        self.item2idx = {item: i + 1 for i, item in enumerate(unique_items)}
        self.idx2item = [0] + unique_items
        self.user_seq_idx = {
            uid: [self.item2idx[it] for it in seq if it in self.item2idx]
            for uid, seq in user_seq_raw.items()
        }

        self.model = _SASRecBackbone(
            num_items=len(unique_items),
            max_len=self.max_len,
            d_model=self.hidden_dim,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            dropout=self.dropout,
        ).to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        samples = self._prepare_training_samples()
        if not samples:
            return
        all_item_idx = list(range(1, len(unique_items) + 1))
        rng = random.Random(self.seed)

        self.model.train()
        for _ in range(self.epochs):
            rng.shuffle(samples)
            for start in range(0, len(samples), self.batch_size):
                batch = samples[start : start + self.batch_size]
                bsz = len(batch)
                seq_tensor = torch.zeros((bsz, self.max_len), dtype=torch.long, device=self.device)
                pos_idx = torch.zeros((bsz,), dtype=torch.long, device=self.device)
                pos_target = torch.zeros((bsz,), dtype=torch.long, device=self.device)
                neg_target = torch.zeros((bsz, self.negatives), dtype=torch.long, device=self.device)

                for i, (hist, tgt) in enumerate(batch):
                    hist_cut = hist[-self.max_len :]
                    seq_tensor[i, -len(hist_cut) :] = torch.tensor(hist_cut, dtype=torch.long, device=self.device)
                    pos_idx[i] = self.max_len - 1
                    pos_target[i] = tgt
                    for j in range(self.negatives):
                        neg = all_item_idx[rng.randrange(len(all_item_idx))]
                        while neg == tgt:
                            neg = all_item_idx[rng.randrange(len(all_item_idx))]
                        neg_target[i, j] = neg

                encoded = self.model.encode(seq_tensor)
                user_vec = encoded[torch.arange(bsz, device=self.device), pos_idx]  # [B, D]
                pos_emb = self.model.item_embedding(pos_target)  # [B, D]
                neg_emb = self.model.item_embedding(neg_target)  # [B, N, D]

                pos_logits = (user_vec * pos_emb).sum(dim=-1)  # [B]
                neg_logits = (neg_emb * user_vec.unsqueeze(1)).sum(dim=-1)  # [B, N]

                loss = F.softplus(-pos_logits).mean() + F.softplus(neg_logits).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    def recommend(
        self,
        user_ids: pl.Series,
        k: int = 160,
        user_history: pl.DataFrame | None = None,
        exclude_seen: bool = True,
    ) -> pl.DataFrame:
        if self.model is None:
            raise ValueError("Model is not fitted.")

        history_map: dict[int, list[int]] = defaultdict(list)
        if user_history is not None:
            if "timestamp" in user_history.columns:
                hdf = user_history.select(["user_id", "item_id", "timestamp"]).sort(["user_id", "timestamp"])
                grouped = hdf.group_by("user_id").agg(pl.col("item_id"))
            else:
                grouped = user_history.select(["user_id", "item_id"]).group_by("user_id").agg(pl.col("item_id"))
            for row in grouped.iter_rows(named=True):
                history_map[int(row["user_id"])] = [int(x) for x in row["item_id"]]

        self.model.eval()
        item_matrix = self.model.item_embedding.weight[1:]  # [I, D]
        rows: list[dict] = []
        all_user_ids = [int(u) for u in user_ids.cast(pl.UInt32).to_list()]

        with torch.no_grad():
            for start in range(0, len(all_user_ids), self.infer_batch_size):
                batch_users = all_user_ids[start : start + self.infer_batch_size]
                bsz = len(batch_users)
                seq_tensor = torch.zeros((bsz, self.max_len), dtype=torch.long, device=self.device)
                seen_sets: list[set[int]] = []
                for i, uid in enumerate(batch_users):
                    hist_items = history_map.get(uid, [])
                    hist_idx = [self.item2idx[it] for it in hist_items if it in self.item2idx]
                    hist_idx = hist_idx[-self.max_len :]
                    if hist_idx:
                        seq_tensor[i, -len(hist_idx) :] = torch.tensor(hist_idx, dtype=torch.long, device=self.device)
                    seen_sets.append(set(hist_items))

                encoded = self.model.encode(seq_tensor)
                user_vec = encoded[:, -1, :]  # [B, D]
                scores = user_vec @ item_matrix.T  # [B, I]

                for i, uid in enumerate(batch_users):
                    seen = seen_sets[i]
                    if exclude_seen and seen:
                        seen_idx = [self.item2idx[it] - 1 for it in seen if it in self.item2idx]
                        if seen_idx:
                            scores[i, torch.tensor(seen_idx, device=self.device)] = -1e9

                    topk_vals, topk_idx = torch.topk(scores[i], k=min(k, scores.shape[1]))
                    chosen: list[tuple[int, float]] = []
                    for idx, val in zip(topk_idx.tolist(), topk_vals.tolist()):
                        item_id = self.idx2item[idx + 1]
                        if exclude_seen and item_id in seen:
                            continue
                        chosen.append((int(item_id), float(val)))
                        if len(chosen) >= k:
                            break

                    if len(chosen) < k:
                        used = {it for it, _ in chosen}
                        for item_id in self.popular_items:
                            if exclude_seen and item_id in seen:
                                continue
                            if item_id in used:
                                continue
                            chosen.append((item_id, 0.0))
                            if len(chosen) >= k:
                                break

                    for rank, (item_id, score) in enumerate(chosen[:k], start=1):
                        rows.append(
                            {
                                "user_id": uid,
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
