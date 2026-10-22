import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import numpy as np

from seqrec.base import AbstractModel
from seqrec.modules import (
    TransformerEncoder_v2, get_attention_mask, gather_indexes,
    FeedForward, MultiHeadAttention_v2
)
from ..Embedding2 import GeometryAwareLinearAdapter


# ============================================================
# Cross-Attention Module (separate Q from K/V)
# ============================================================
class CrossAttention(nn.Module):
    """
    交叉注意力：query 来自序列 A，key/value 来自序列 B。
    支持因果掩码（用于自回归预测）和非因果两种模式。
    """
    def __init__(self, n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps, bidirectional=False):
        super().__init__()
        if hidden_size % n_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (hidden_size, n_heads)
            )
        self.num_attention_heads = n_heads
        self.attention_head_size = int(hidden_size / n_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.sqrt_attention_head_size = math.sqrt(self.attention_head_size)
        self.bidirectional = bidirectional

        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)

        self.softmax = nn.Softmax(dim=-1)
        self.attn_dropout = nn.Dropout(attn_dropout_prob)

        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.out_dropout = nn.Dropout(hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x

    def forward(self, query_input, key_input, attention_mask):
        """
        Args:
            query_input: [B, T_q, H]  (from path A)
            key_input:   [B, T_k, H]  (from path B)
            attention_mask: [B, 1, 1, T_k] 或 [B, 1, T_q, T_k]
        Returns:
            hidden_states: [B, T_q, H]
        """
        mixed_query_layer = self.query(query_input)        # [B, T_q, H]
        mixed_key_layer = self.key(key_input)              # [B, T_k, H]
        mixed_value_layer = self.value(key_input)          # [B, T_k, H]

        query_layer = self.transpose_for_scores(mixed_query_layer).permute(0, 2, 1, 3)  # [B, nH, T_q, H/nH]
        key_layer = self.transpose_for_scores(mixed_key_layer).permute(0, 2, 3, 1)       # [B, nH, H/nH, T_k]
        value_layer = self.transpose_for_scores(mixed_value_layer).permute(0, 2, 1, 3)   # [B, nH, T_k, H/nH]

        attention_scores = torch.matmul(query_layer, key_layer) / self.sqrt_attention_head_size  # [B, nH, T_q, T_k]
        attention_scores = attention_scores + attention_mask

        attention_probs = self.softmax(attention_scores)
        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)  # [B, nH, T_q, H/nH]
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + query_input)  # residual from query

        return hidden_states


# ============================================================
# Cross-Attention Encoder Layer (双路 + 交叉注意力)
# ============================================================
class CrossAttnEncoderLayer(nn.Module):
    """
    单层交叉注意力编码器，处理两条序列 A 和 B。

    每层执行：
      1. A 自注意力、B 自注意力
      2. A→B 交叉注意力、B→A 交叉注意力
      3. FFN(A)、FFN(B)
    """
    def __init__(self, config):
        super().__init__()
        h = config['hidden_size']
        n = config['num_heads']
        d = config['dropout']
        eps = 1e-12

        # 自注意力：A 和 B 各自独立
        self.self_attn_A = MultiHeadAttention_v2(n, h, d, d, eps)
        self.self_attn_B = MultiHeadAttention_v2(n, h, d, d, eps)

        # 交叉注意力：A→B (Q从A, K/V从B), B→A (Q从B, K/V从A)
        # 使用单向掩码保证因果性（交叉时也要保持）
        self.cross_attn_AB = CrossAttention(n, h, d, d, eps, bidirectional=False)
        self.cross_attn_BA = CrossAttention(n, h, d, d, eps, bidirectional=False)

        # FFN
        self.ffn_A = FeedForward(h, 256, d, 'gelu', eps)
        self.ffn_B = FeedForward(h, 256, d, 'gelu', eps)

    def forward(self, seq_A, seq_B, attn_mask_A, attn_mask_B, cross_mask_AB, cross_mask_BA):
        """
        Args:
            seq_A, seq_B: [B, T, H]
            attn_mask_A, attn_mask_B: [B, 1, 1, T] — 自注意力的因果掩码
            cross_mask_AB: [B, 1, T, T] — A→B 的交叉掩码 (T_q=T_k)
            cross_mask_BA: [B, 1, T, T] — B→A 的交叉掩码
        Returns:
            seq_A, seq_B: [B, T, H]
        """
        # 1. 自注意力
        seq_A = self.self_attn_A(seq_A, attn_mask_A)
        seq_B = self.self_attn_B(seq_B, attn_mask_B)

        # 2. 交叉注意力
        # A→B: A 作为 query 从 B 中收集信息
        seq_A_cross = self.cross_attn_AB(seq_A, seq_B, cross_mask_AB)
        # B→A: B 作为 query 从 A 中收集信息
        seq_B_cross = self.cross_attn_BA(seq_B, seq_A, cross_mask_BA)

        # 3. FFN
        seq_A = self.ffn_A(seq_A_cross)
        seq_B = self.ffn_B(seq_B_cross)

        return seq_A, seq_B


# ============================================================
# Cross-Attention Encoder (多层堆叠)
# ============================================================
class CrossAttnEncoder(nn.Module):
    """
    多层交叉注意力编码器：将 CrossAttnEncoderLayer 堆叠 config['layer_num'] 层。
    """
    def __init__(self, config):
        super().__init__()
        layer = CrossAttnEncoderLayer(config)
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(config['layer_num'])])

    def forward(self, seq_A, seq_B, attn_mask_A, attn_mask_B):
        """
        Args:
            seq_A, seq_B: [B, T, H]
            attn_mask_A, attn_mask_B: [B, 1, 1, T] 单向因果掩码
        Returns:
            all_encoder_layers_A, all_encoder_layers_B: list of [B, T, H]
        """
        all_encoder_layers_A = [seq_A]
        all_encoder_layers_B = [seq_B]

        # 交叉注意力的掩码也基于因果掩码
        # 由于 T_q == T_k (都来自同一个序列长度)，交叉掩码 = 因果掩码
        cross_mask_AB = attn_mask_A  # A query 只看 B 的当前位置之前
        cross_mask_BA = attn_mask_B  # B query 只看 A 的当前位置之前

        for layer_module in self.layer:
            seq_A, seq_B = layer_module(
                seq_A, seq_B,
                attn_mask_A, attn_mask_B,
                cross_mask_AB, cross_mask_BA,
            )
            all_encoder_layers_A.append(seq_A)
            all_encoder_layers_B.append(seq_B)

        return all_encoder_layers_A, all_encoder_layers_B


# ============================================================
# CrossAttnFusionSASRec 主模型
# ============================================================
class CrossAttnFusionSASRec(AbstractModel):
    """
    基于交叉注意力的双路融合 SASRec。

    与 LateFusionSASRec 的核心区别：
    - 不再使用两个独立的 Transformer 做序列编码
    - 使用 CrossAttnEncoder 让两条路径在每层 Transformer
      中通过交叉注意力互相交换信息
    - 保留所有 geo loss 参数 (lambda_geo, lambda_geo_B)
    """
    def __init__(self, config: dict, pretrained_item_embeddings=None):
        super().__init__(config=config)
        self.config = config

        # 融合相关配置
        self.use_gate = config.get('fusion_gate', False)
        self.init_gate_bias = config.get('fusion_gate_init', 0.0)

        # geo 相关配置
        self.lambda_geo = config.get("lambda_geo", 0.0)
        self.lambda_geo_B = config.get("lambda_geo_B", 0.0)
        self.geometry_reg_sample_size = config.get("geometry_reg_sample_size", 0)

        # 确认双路输入
        assert isinstance(pretrained_item_embeddings, (list, tuple)) and len(pretrained_item_embeddings) == 2, \
            "CrossAttnFusionSASRec requires exactly two pretrained embedding sets: (CSFT, RoBERTa)"

        embs_A, embs_B = pretrained_item_embeddings
        assert embs_A.shape[0] == config['item_num'] + 1
        assert embs_B.shape[0] == config['item_num'] + 1

        # 1. 冻结预训练 Embedding
        self.emb_A = nn.Embedding.from_pretrained(embs_A, padding_idx=0)
        self.emb_A.weight.requires_grad = False
        self.emb_B = nn.Embedding.from_pretrained(embs_B, padding_idx=0)
        self.emb_B.weight.requires_grad = False

        # 2. 双路适配器（线性映射到统一 hidden_size）
        self.adapter_A = self._build_adapter(embs_A.shape[-1])
        self.adapter_B = self._build_adapter(embs_B.shape[-1])

        # 3. 位置编码
        self.pos_emb_A = nn.Embedding(config['max_seq_length'], config['hidden_size'])
        self.pos_emb_B = nn.Embedding(config['max_seq_length'], config['hidden_size'])
        self.emb_dropout = nn.Dropout(config['dropout'])

        # 4. ⭐ 交叉注意力编码器（核心创新）
        self.cross_attn_encoder = CrossAttnEncoder(config)

        # 5. 决策级动态门控
        if self.use_gate:
            self.gate_proj = nn.Linear(config['hidden_size'] * 2, 1)
            nn.init.xavier_uniform_(self.gate_proj.weight)
            if self.init_gate_bias is not None:
                nn.init.constant_(self.gate_proj.bias, self.init_gate_bias)
            else:
                nn.init.zeros_(self.gate_proj.bias)

        # 6. 损失函数
        if config['loss_type'] == 'ce':
            self.loss_func = nn.CrossEntropyLoss()
        elif config['loss_type'] == 'bce':
            self.loss_func = nn.BCEWithLogitsLoss()
        else:
            raise ValueError(f"Unsupported loss_type: {config['loss_type']}")

    def _build_adapter(self, input_dim):
        """根据 adapter_dims 配置构建 adapter"""
        adapter_dims = self.config.get('adapter_dims', [-1])

        if len(adapter_dims) == 1 and adapter_dims[0] == -1:
            adapter = GeometryAwareLinearAdapter(
                input_dim,
                self.config['hidden_size'],
                bias=self.config.get('adapter_bias', True),
            )
        else:
            assert adapter_dims[-1] == -1
            mlp_dims = [input_dim] + adapter_dims
            mlp_dims[-1] = self.config['hidden_size']

            adapter = nn.Sequential()
            adapter.add_module('linear_0', nn.Linear(mlp_dims[0], mlp_dims[1]))
            for i in range(1, len(mlp_dims) - 1):
                adapter.add_module(f'activation_{i}', nn.ReLU())
                adapter.add_module(f'linear_{i}', nn.Linear(mlp_dims[i], mlp_dims[i + 1]))

            for name, param in adapter.named_parameters():
                if 'weight' in name:
                    nn.init.xavier_normal_(param)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)

        return adapter

    def get_fused_representation(self, item_seqs, seq_lengths):
        """
        交叉注意力编码：双路序列通过交叉注意力互相增强后，
        分别获取最后一个有效位置的表征，再融合。
        """
        # a. 双路 Embedding 映射
        inputs_emb_A = self.adapter_A(self.emb_A(item_seqs))           # [B, T, H]
        inputs_emb_B = self.adapter_B(self.emb_B(item_seqs))

        # b. 加位置编码 + Dropout
        pos = torch.arange(self.config['max_seq_length']).to(inputs_emb_A.device)
        seq_A = self.emb_dropout(inputs_emb_A + self.pos_emb_A(pos))   # [B, T, H]
        seq_B = self.emb_dropout(inputs_emb_B + self.pos_emb_B(pos))

        # c. 构造注意力掩码（padding mask + 因果 mask）
        mask = torch.ne(item_seqs, 0).float().to(inputs_emb_A.device)   # [B, T]
        attn_mask = get_attention_mask(mask, bidirectional=False)       # [B, 1, T, T]

        # d. 交叉注意力编码
        all_layers_A, all_layers_B = self.cross_attn_encoder(
            seq_A, seq_B, attn_mask, attn_mask
        )
        seq_out_A = all_layers_A[-1]  # [B, T, H]
        seq_out_B = all_layers_B[-1]

        # e. 取最后一个有效位置的表征
        user_repr_A = gather_indexes(seq_out_A, seq_lengths - 1)       # [B, H]
        user_repr_B = gather_indexes(seq_out_B, seq_lengths - 1)

        return user_repr_A, user_repr_B

    def _generate_negative_samples(self, batch):
        target_neg = []
        for index in range(len(batch['labels'])):
            neg = np.random.randint(self.config['select_pool'][0], self.config['select_pool'][1])
            while neg == batch['labels'][index]:
                neg = np.random.randint(self.config['select_pool'][0], self.config['select_pool'][1])
            target_neg.append(neg)
        return torch.LongTensor(target_neg).to(batch['labels'].device).reshape(-1, 1)

    def _sample_geometry_items(self, batch):
        item_seq = batch['item_seqs'].reshape(-1)
        labels = batch['labels'].reshape(-1)
        geo_items = torch.cat([item_seq, labels], dim=0)
        geo_items = geo_items[geo_items > 0]
        if geo_items.numel() == 0:
            return geo_items
        geo_items = torch.unique(geo_items)
        if self.geometry_reg_sample_size and geo_items.numel() > self.geometry_reg_sample_size:
            perm = torch.randperm(geo_items.numel(), device=geo_items.device)[:self.geometry_reg_sample_size]
            geo_items = geo_items[perm]
        return geo_items

    def _compute_geo_loss(self, x):
        """通用各向同性约束：‖cov(x) - I‖²_F"""
        if x.dim() == 3:
            x = x.reshape(-1, x.size(-1))
        if x.size(0) <= 1:
            return x.new_tensor(0.0)
        x = x - x.mean(dim=0, keepdim=True)
        cov = x.transpose(0, 1) @ x / max(x.size(0), 1)
        identity = torch.eye(cov.size(0), device=cov.device, dtype=cov.dtype)
        return torch.sum((cov - identity) ** 2)

    def calculate_geo_loss_A(self, batch):
        if self.lambda_geo <= 0.0:
            return batch['item_seqs'].new_tensor(0.0, dtype=torch.float32)
        geo_items = self._sample_geometry_items(batch)
        if geo_items.numel() <= 1:
            return batch['item_seqs'].new_tensor(0.0, dtype=torch.float32)
        geo_embs = self.adapter_A(self.emb_A(geo_items))
        return self._compute_geo_loss(geo_embs)

    def calculate_geo_loss_B(self, batch):
        if self.lambda_geo_B <= 0.0:
            return batch['item_seqs'].new_tensor(0.0, dtype=torch.float32)
        geo_items = self._sample_geometry_items(batch)
        if geo_items.numel() <= 1:
            return batch['item_seqs'].new_tensor(0.0, dtype=torch.float32)
        geo_embs = self.adapter_B(self.emb_B(geo_items))
        return self._compute_geo_loss(geo_embs)

    def forward(self, batch):
        # 1. 交叉注意力编码，获取两条路径的融合表征
        user_repr_A, user_repr_B = self.get_fused_representation(
            batch['item_seqs'], batch['seq_lengths']
        )  # [B, H], [B, H]

        # 2. 全库商品表征
        all_item_ids = torch.arange(self.config['item_num'] + 1, device=user_repr_A.device)
        items_emb_A = self.adapter_A(self.emb_A(all_item_ids))   # [N, H]
        items_emb_B = self.adapter_B(self.emb_B(all_item_ids))   # [N, H]

        # 3. 决策打分
        logits_A = torch.matmul(user_repr_A, items_emb_A.transpose(0, 1))  # [B, N]
        logits_B = torch.matmul(user_repr_B, items_emb_B.transpose(0, 1))

        # 4. 融合
        if self.use_gate:
            alpha = torch.sigmoid(self.gate_proj(torch.cat([user_repr_A, user_repr_B], dim=-1)))
            final_logits = alpha * logits_A + (1 - alpha) * logits_B
        else:
            final_logits = logits_A + logits_B

        # 5. 推荐损失
        if self.config['loss_type'] == 'ce':
            rec_loss = self.loss_func(final_logits, batch['labels'].view(-1))
        elif self.config['loss_type'] == 'bce':
            labels_neg = self._generate_negative_samples(batch)
            pos_scores = torch.gather(final_logits, 1, batch['labels'].view(-1, 1))
            neg_scores = torch.gather(final_logits, 1, labels_neg)
            scores = torch.cat((pos_scores, neg_scores), dim=1).view(-1, 1)
            pos_labels = torch.ones((batch['labels'].shape[0], 1), device=final_logits.device)
            neg_labels = torch.zeros((batch['labels'].shape[0], labels_neg.shape[1]), device=final_logits.device)
            labels = torch.cat((pos_labels, neg_labels), dim=1).view(-1, 1)
            rec_loss = self.loss_func(scores, labels)

        # 6. geo 正则损失（双路独立）
        geo_loss_A = self.calculate_geo_loss_A(batch)
        geo_loss_B = self.calculate_geo_loss_B(batch)
        loss = rec_loss + self.lambda_geo * geo_loss_A + self.lambda_geo_B * geo_loss_B

        return {
            'loss': loss,
            'rec_loss': rec_loss.detach(),
            'geo_loss_A': geo_loss_A.detach(),
            'geo_loss_B': geo_loss_B.detach(),
        }

    def predict(self, batch, n_return_sequences=1):
        # 评估时同样使用交叉注意力
        user_repr_A, user_repr_B = self.get_fused_representation(
            batch['item_seqs'], batch['seq_lengths']
        )

        all_item_ids = torch.arange(self.config['item_num'] + 1, device=user_repr_A.device)
        items_emb_A = self.adapter_A(self.emb_A(all_item_ids))
        items_emb_B = self.adapter_B(self.emb_B(all_item_ids))

        logits_A = torch.matmul(user_repr_A, items_emb_A.transpose(0, 1))
        logits_B = torch.matmul(user_repr_B, items_emb_B.transpose(0, 1))

        if self.use_gate:
            alpha = torch.sigmoid(self.gate_proj(torch.cat([user_repr_A, user_repr_B], dim=-1)))
            final_logits = alpha * logits_A + (1 - alpha) * logits_B
        else:
            final_logits = logits_A + logits_B

        scores = final_logits[:, self.config['select_pool'][0]: self.config['select_pool'][1]]
        preds = scores.topk(n_return_sequences, dim=-1).indices + self.config['select_pool'][0]
        return preds
