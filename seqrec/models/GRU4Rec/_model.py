import torch
import torch.nn.functional as F
from torch import nn

from seqrec.base import AbstractModel
from seqrec.modules import GRUEncoder
from seqrec.models.Embedding2 import Embedding2, GeometryAwareLinearAdapter


class GRU4Rec(AbstractModel):
    def __init__(self, config, pretrained_item_embeddings=None):
        super().__init__(config)
        self.item_num = config["item_num"]
        self.hidden_size = config["hidden_size"]
        self.lambda_geo = config.get("lambda_geo", 0.0)
        self.freeze_pretrained_embedding = config.get("freeze_pretrained_embedding", True)
        self.geometry_reg_sample_size = config.get("geometry_reg_sample_size", 0)

        self.item_embedding = self._build_item_embedding(pretrained_item_embeddings)
        self.encoder = GRUEncoder(config)
        self.loss_fct = nn.CrossEntropyLoss()
        self.dropout = nn.Dropout(config["dropout"])
        self._reset_non_pretrained_parameters(pretrained_item_embeddings)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _reset_non_pretrained_parameters(self, pretrained_item_embeddings):
        if pretrained_item_embeddings is None:
            self._init_weights(self.item_embedding)
        elif isinstance(self.item_embedding, Embedding2):
            self.item_embedding.adapter.reset_parameters()

    def _prepare_pretrained_table(self, pretrained_item_embeddings):
        if isinstance(pretrained_item_embeddings, list):
            pretrained_item_embeddings = pretrained_item_embeddings[0]

        if pretrained_item_embeddings is None:
            return None

        table = pretrained_item_embeddings.detach().clone().to(torch.float32)
        if table.size(0) == self.item_num:
            padding = torch.zeros(1, table.size(1), dtype=table.dtype, device=table.device)
            table = torch.cat([padding, table], dim=0)
        elif table.size(0) != self.item_num + 1:
            raise ValueError(
                f"Pretrained embedding rows {table.size(0)} do not match item_num={self.item_num}."
            )

        table[0].zero_()
        return table

    def _build_item_embedding(self, pretrained_item_embeddings):
        table = self._prepare_pretrained_table(pretrained_item_embeddings)
        if table is None:
            return nn.Embedding(self.item_num + 1, self.hidden_size, padding_idx=0)

        base_embedding = nn.Embedding.from_pretrained(
            table,
            freeze=self.freeze_pretrained_embedding,
            padding_idx=0,
        )
        adapter = GeometryAwareLinearAdapter(
            input_dim=table.size(1),
            output_dim=self.hidden_size,
            bias=self.config.get("adapter_bias", True),
        )
        return Embedding2(adapter, base_embedding)

    def _item_embeddings(self, item_ids):
        return self.item_embedding(item_ids)

    def get_all_embeddings(self):
        return self.item_embedding.weight.data

    def get_current_embeddings(self):
        return self.get_all_embeddings()

    def get_embeddings(self, items):
        return self._item_embeddings(items)

    def _gather_geometry_items(self, item_seq, labels):
        geo_items = torch.cat([item_seq.reshape(-1), labels.reshape(-1)], dim=0)
        geo_items = geo_items[geo_items > 0]
        if geo_items.numel() == 0:
            return geo_items

        geo_items = torch.unique(geo_items)
        if self.geometry_reg_sample_size and geo_items.numel() > self.geometry_reg_sample_size:
            perm = torch.randperm(geo_items.numel(), device=geo_items.device)[: self.geometry_reg_sample_size]
            geo_items = geo_items[perm]
        return geo_items

    def calculate_geo_loss(self, item_seq, labels):
        if self.lambda_geo <= 0 or not isinstance(self.item_embedding, Embedding2):
            return item_seq.new_tensor(0.0, dtype=torch.float32)

        geo_items = self._gather_geometry_items(item_seq, labels)
        if geo_items.numel() <= 1:
            return item_seq.new_tensor(0.0, dtype=torch.float32)

        adapted = self._item_embeddings(geo_items)
        return self.item_embedding.adapter.geometry_loss(adapted)

    def forward_encoder(self, item_seq):
        seq_emb = self.dropout(self._item_embeddings(item_seq))
        seq_mask = (item_seq > 0).unsqueeze(-1).to(seq_emb.dtype)
        output = self.encoder(seq_emb, seq_mask)
        seq_lengths = (item_seq > 0).sum(dim=-1) - 1
        seq_lengths = seq_lengths.clamp_min(0)
        batch_idx = torch.arange(item_seq.size(0), device=item_seq.device)
        return output[batch_idx, seq_lengths]

    def calculate_loss(self, batch):
        item_seq = batch["item_seqs"]
        labels = batch["labels"].view(-1)

        seq_output = self.forward_encoder(item_seq)
        item_matrix = self.get_all_embeddings()
        logits = torch.matmul(seq_output, item_matrix.transpose(0, 1))
        logits[:, 0] = -1e9

        rec_loss = self.loss_fct(logits, labels)
        geo_loss = self.calculate_geo_loss(item_seq, labels)
        total_loss = rec_loss + self.lambda_geo * geo_loss

        return {
            "loss": total_loss,
            "rec_loss": rec_loss.detach(),
            "geo_loss": geo_loss.detach(),
        }

    def forward(self, batch):
        return self.calculate_loss(batch)

    @torch.no_grad()
    def predict(self, batch, n_return_sequences=1):
        item_seq = batch["item_seqs"]
        seq_output = self.forward_encoder(item_seq)
        item_matrix = self.get_all_embeddings()
        scores = torch.matmul(seq_output, item_matrix.transpose(0, 1))
        scores[:, 0] = -1e9
        return torch.topk(scores, k=n_return_sequences, dim=-1).indices
