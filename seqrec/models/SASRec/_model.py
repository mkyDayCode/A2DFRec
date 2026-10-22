import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from seqrec.base import AbstractModel
from seqrec.modules import TransformerEncoder_v2, get_attention_mask, gather_indexes
from ..Embedding2 import Embedding2, DualEmbedding2, GeometryAwareLinearAdapter


class SASRec(AbstractModel):
    def __init__(self, config: dict, pretrained_item_embeddings=None):
        super(SASRec, self).__init__(config=config)
        self.config = config
        self.lambda_geo = config.get("lambda_geo", 0.0)
        self.geometry_reg_sample_size = config.get("geometry_reg_sample_size", 0)
        
        # ⭐ 意图学习模块（A+B 组合）：时序意图一致性 + 在线EMA中心 + 意图门控残差
        self.num_intents = config.get("num_intents", 10)
        self.lambda_intent = config.get("lambda_intent", 0.1)
        self.intent_temperature = config.get("intent_temperature", 0.5)
        # B: 意图中心改为 buffer，仅由在线 EMA（迷你 k-means）更新，不参与梯度优化，
        #    避免"随机初始化 + 弱梯度"导致中心学不到位的问题
        centers = torch.randn(self.num_intents, config['hidden_size'])
        self.register_buffer("intent_centers", F.normalize(centers, p=2, dim=-1))
        # 中心是否已用真实数据初始化（避免"随机初始化 + 锐利softmax"自洽死锁）
        self._centers_initialized = False
        # B: 意图门控残差强度（意图直接参与打分）
        self.intent_gate = config.get("intent_gate", 0.5)
        # B: EMA 衰减系数（VQ 约定：越接近 1，中心移动越慢）
        self.intent_ema = config.get("intent_ema", 0.99)
        # A: 时序意图一致性损失的相对权重（相对 intent_loss 的比例）
        self.intent_consist = config.get("intent_consist", 1.0)
        # B: 中心几何排斥强度（替代原"余弦取负"的 buggy 对比项）
        self.intent_repel = config.get("intent_repel", 0.1)
        
        self.load_item_embeddings(pretrained_item_embeddings)

        # Initialize embeddings
        self.positional_embeddings = nn.Embedding(
            num_embeddings=config['max_seq_length'],
            embedding_dim=config['hidden_size']
        )

        self.emb_dropout = nn.Dropout(config['dropout'])

        # Initialize Transformer layers
        self.transformer_encoder = TransformerEncoder_v2(config)

        # Initialize loss function
        if config['loss_type'] == 'bce':
            self.loss_func = nn.BCEWithLogitsLoss()
        elif config['loss_type'] == "ce":
            self.loss_func = nn.CrossEntropyLoss()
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

    def load_item_embeddings(self, pretrained_embs):
        if pretrained_embs is None:
            self.item_embeddings = nn.Embedding(
                num_embeddings=self.config['item_num'] + 1,
                embedding_dim=self.config['hidden_size'],
                padding_idx=0
            )
            nn.init.normal_(self.item_embeddings.weight, 0, 1)

        elif isinstance(pretrained_embs, (list, tuple)):
            # 双路独立投影融合：CSFT + RoBERTa 各过各的 adapter，输出相加
            assert len(pretrained_embs) == 2
            embs_A, embs_B = pretrained_embs
            assert embs_A.shape[0] == self.config['item_num'] + 1
            assert embs_B.shape[0] == self.config['item_num'] + 1

            # 两路独立 adapter
            adapter_A = self._build_adapter(embs_A.shape[-1])
            adapter_B = self._build_adapter(embs_B.shape[-1])

            # 冻结的 pretrained embedding
            emb_A = nn.Embedding.from_pretrained(embs_A, padding_idx=0)
            emb_A.weight.requires_grad = False
            emb_B = nn.Embedding.from_pretrained(embs_B, padding_idx=0)
            emb_B.weight.requires_grad = False

            self.item_embeddings = DualEmbedding2(
                adapter_A, emb_A, adapter_B, emb_B,
                use_gate=self.config.get('fusion_gate', False),
                hidden_size=self.config['hidden_size'],
                init_gate_bias=self.config.get('fusion_gate_init'),
            )

        # use pretrained textual embedding with linear mapping as item embedding
        else:
            more_token = 0
            assert pretrained_embs.shape[0] == self.config['item_num'] + 1
            self.pretrained_item_embeddings = nn.Embedding.from_pretrained(
                torch.cat([
                    pretrained_embs,
                    torch.randn(more_token, pretrained_embs.shape[-1]).to(pretrained_embs.device)
                ]),
                padding_idx=0
            )
            # fix pretrained item embedding
            self.pretrained_item_embeddings.weight.requires_grad = False
            if more_token > 0:
                self.pretrained_item_embeddings.weight[-more_token:].requires_grad = True

            self.item_embeddings_adapter = self._build_adapter(self.pretrained_item_embeddings.embedding_dim)
            self.item_embeddings = Embedding2(self.item_embeddings_adapter, self.pretrained_item_embeddings)

    # Note: to replace item_embedding, we need to modify both get_embeddings and get_all_embeddings functions.
    def get_embeddings(self, items):
        return self.item_embeddings(items)

    def get_all_embeddings(self, device=None):
        return self.item_embeddings.weight.data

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

    def calculate_geo_loss(self, batch):
        if self.lambda_geo <= 0:
            return batch['item_seqs'].new_tensor(0.0, dtype=torch.float32)

        geo_items = self._sample_geometry_items(batch)
        if geo_items.numel() <= 1:
            return batch['item_seqs'].new_tensor(0.0, dtype=torch.float32)

        geo_embs = self.get_embeddings(geo_items)
        
        # 兼容 GeometryAwareLinearAdapter 和通用 Adapter
        if isinstance(self.item_embeddings, Embedding2) and hasattr(self.item_embeddings.adapter, 'geometry_loss'):
            return self.item_embeddings.adapter.geometry_loss(geo_embs)
        elif isinstance(self.item_embeddings, DualEmbedding2) and hasattr(self.item_embeddings.adapter_A, 'geometry_loss'):
            # 如果是 DualEmbedding2 且有自带的方法（很少发生）
            return self.item_embeddings.adapter_A.geometry_loss(geo_embs)
        else:
            # 通用各向同性约束计算（应对使用 nn.Sequential 作为 adapter 的情况）
            x = geo_embs
            if x.dim() == 3:
                x = x.reshape(-1, x.size(-1))
            if x.size(0) <= 1:
                return x.new_tensor(0.0)
            x = x - x.mean(dim=0, keepdim=True)
            cov = x.transpose(0, 1) @ x / max(x.size(0), 1)
            identity = torch.eye(cov.size(0), device=cov.device, dtype=cov.dtype)
            return torch.sum((cov - identity) ** 2)

    def _encode(self, batch):
        """返回逐时间步的 hidden states [B, T, H]（供意图时序一致性使用）"""
        inputs_emb = self.get_embeddings(batch['item_seqs'])
        inputs_emb += self.positional_embeddings(
            torch.arange(self.config['max_seq_length']).to(inputs_emb.device)
        )
        seq = self.emb_dropout(inputs_emb)
        mask = torch.ne(batch['item_seqs'], 0).float().to(inputs_emb.device)

        mask = get_attention_mask(mask, bidirectional=False)

        seq = self.transformer_encoder(seq, attention_mask=mask)

        return seq[-1]

    def get_representation(self, batch):
        output = self._encode(batch)
        output = gather_indexes(output, batch['seq_lengths'] - 1)
        return output

    def _intent_projection(self, state_hidden, update_centers=False):
        """B 部分：在线 EMA 意图中心 + 意图门控残差
        - 软聚类在 L2 归一化空间进行，规避量级问题
        - 意图中心是 buffer，仅由 EMA（迷你 k-means）更新，不参与梯度优化
        - 意图中心加权和以 intent_gate 强度加到打分表征上（意图直接参与打分）"""
        intent_loss = state_hidden.new_tensor(0.0, dtype=torch.float32)
        intent_ctr_loss = state_hidden.new_tensor(0.0, dtype=torch.float32)
        if self.lambda_intent <= 0 or self.num_intents <= 0:
            return intent_loss, intent_ctr_loss, state_hidden

        state_norm = F.normalize(state_hidden, p=2, dim=-1)
        sim = torch.mm(state_norm, self.intent_centers.T) / self.intent_temperature
        weight = F.softmax(sim, dim=-1)  # [B, num_intents]

        # 1) 聚类损失：拉近（归一化）表征与加权意图中心
        center_repr = torch.mm(weight, self.intent_centers)
        intent_loss = F.mse_loss(state_norm, center_repr)

        # 2) 中心分离损失：取负余弦相似度 → 推开各意图中心（修复原符号问题）
        sim_center = torch.mm(self.intent_centers, self.intent_centers.T)
        mask = 1 - torch.eye(self.num_intents, device=sim_center.device)
        intent_ctr_loss = -(sim_center * mask).sum() / max(self.num_intents * (self.num_intents - 1), 1)

        # 3) 在线 EMA 更新中心（迷你 k-means，仅训练时）
        # 注意：不能用 in-place（mul_/add_/copy_）修改 buffer——旧中心已被 autograd 图引用，
        #       就地修改会触发 "modified by an inplace operation" 报错。
        #       改为：读旧值 → 生成新张量 → 重新赋值 buffer（旧张量对象保持不变）。
        if update_centers:
            with torch.no_grad():
                if not self._centers_initialized:
                    # 数据驱动初始化：取当前 batch 中 K 个样本方向作为中心，
                    # 避免"随机初始化 + 锐利softmax"自洽死锁导致中心永远学不动
                    idx = torch.randperm(state_norm.size(0), device=state_norm.device)[:self.num_intents]
                    if idx.numel() < self.num_intents:
                        idx = torch.arange(self.num_intents, device=state_norm.device) % state_norm.size(0)
                    self.intent_centers = state_norm[idx].clone()
                    self._centers_initialized = True
                else:
                    new_centers = torch.mm(weight.T, state_norm)  # [K, H] 软分配加权均值
                    count = weight.sum(dim=0).clamp_min(1e-8).unsqueeze(-1)
                    new_centers = new_centers / count
                    ema_centers = self.intent_ema * self.intent_centers + (1.0 - self.intent_ema) * new_centers
                    self.intent_centers = F.normalize(ema_centers, p=2, dim=-1)

        # 4) 意图门控残差：保持用户表征的范数不变，只把方向往意图中心偏
        #    这样残差与 state_hidden 同量级，意图真正参与打分（gate=0 时退化为原表征）
        residual = torch.mm(weight, self.intent_centers)  # [B, H] 单位向量加权和
        norm_h = state_hidden.norm(p=2, dim=-1, keepdim=True)  # [B, 1]
        refined = state_hidden + self.intent_gate * residual
        refined = F.normalize(refined, p=2, dim=-1) * norm_h
        return intent_loss, intent_ctr_loss, refined

    def _temporal_consistency_loss(self, batch, hidden_states):
        """A 部分：时序意图一致性——相邻 1~3 步的软意图分布应平滑一致。
        自监督信号，利用 Transformer 逐时间步 hidden，与 ELCRec 的对比学习完全不同源。"""
        h_norm = F.normalize(hidden_states, p=2, dim=-1)  # [B, T, H]
        logits_t = torch.matmul(h_norm, self.intent_centers.T) / self.intent_temperature  # [B, T, K]
        w_t = F.softmax(logits_t, dim=-1)
        valid = torch.ne(batch['item_seqs'], 0).float()  # [B, T]

        total = 0.0
        n_windows = 0
        for d in (1, 2, 3):
            diff = (w_t[:, d:, :] - w_t[:, :-d, :]).pow(2).sum(-1)  # [B, T-d]
            pair_mask = valid[:, d:] * valid[:, :-d]
            total = total + (diff * pair_mask).sum() / pair_mask.sum().clamp_min(1.0)
            n_windows += 1
        return total / n_windows

    def forward(self, batch):
        # 逐时间步 hidden [B, T, H]（供 A 时序一致性使用）
        hidden_states = self._encode(batch)
        state_hidden = gather_indexes(hidden_states, batch['seq_lengths'] - 1)  # [B, H]

        # ⭐ 意图模块（A+B）：先算意图损失 + 门控残差，再打分
        intent_loss, intent_ctr_loss, state_hidden = self._intent_projection(
            state_hidden, update_centers=True)

        consist_loss = state_hidden.new_tensor(0.0, dtype=torch.float32)
        if self.lambda_intent > 0 and self.num_intents > 0 and self.intent_consist > 0:
            consist_loss = self._temporal_consistency_loss(batch, hidden_states)

        test_item_emb = self.get_all_embeddings(state_hidden.device)
        if self.config['loss_type'] == 'bce':
            labels_neg = self._generate_negative_samples(batch)
            logits = torch.matmul(state_hidden, test_item_emb.transpose(0, 1))
            pos_scores = torch.gather(logits, 1, batch['labels'].view(-1, 1))
            neg_scores = torch.gather(logits, 1, labels_neg)
            pos_labels = torch.ones((batch['labels'].shape[0], 1), device=state_hidden.device)
            neg_labels = torch.zeros((batch['labels'].shape[0], labels_neg.shape[1]), device=state_hidden.device)

            scores = torch.cat((pos_scores, neg_scores), dim=1).view(-1, 1)
            labels = torch.cat((pos_labels, neg_labels), dim=1).view(-1, 1)
            rec_loss = self.loss_func(scores, labels)

        elif self.config['loss_type'] == 'ce':
            logits = torch.matmul(state_hidden, test_item_emb.transpose(0, 1))
            rec_loss = self.loss_func(logits, batch['labels'].view(-1))

        geo_loss = self.calculate_geo_loss(batch)

        loss = (rec_loss
                + self.lambda_geo * geo_loss
                + self.lambda_intent * (intent_loss
                                        + self.intent_repel * intent_ctr_loss
                                        + self.intent_consist * consist_loss))

        return {
            'loss': loss,
            'rec_loss': rec_loss.detach(),
            'geo_loss': geo_loss.detach(),
            'intent_loss': intent_loss.detach() if isinstance(intent_loss, torch.Tensor) else intent_loss,
            'intent_ctr_loss': intent_ctr_loss.detach() if isinstance(intent_ctr_loss, torch.Tensor) else intent_ctr_loss,
            'intent_consist_loss': consist_loss.detach() if isinstance(consist_loss, torch.Tensor) else consist_loss,
        }

    def predict(self, batch, n_return_sequences=1):
        hidden_states = self._encode(batch)
        state_hidden = gather_indexes(hidden_states, batch['seq_lengths'] - 1)
        # 推理：用冻结中心应用意图门控残差（不更新 EMA），保持训练/评估一致
        _, _, state_hidden = self._intent_projection(state_hidden, update_centers=False)
        state_hidden = state_hidden.view(-1, self.config['hidden_size'])
        test_item_emb = self.get_all_embeddings(state_hidden.device)
        scores = torch.matmul(state_hidden, test_item_emb.transpose(0, 1))[
            :, self.config['select_pool'][0]: self.config['select_pool'][1]
        ]
        preds = scores.topk(n_return_sequences, dim=-1).indices + self.config['select_pool'][0]
        return preds

    def _generate_negative_samples(self, batch):
        target_neg = []
        for index in range(len(batch['labels'])):
            neg = np.random.randint(self.config['select_pool'][0], self.config['select_pool'][1])
            while neg == batch['labels'][index]:
                neg = np.random.randint(self.config['select_pool'][0], self.config['select_pool'][1])
            target_neg.append(neg)

        return torch.LongTensor(target_neg).to(batch['labels'].device).reshape(-1, 1)
