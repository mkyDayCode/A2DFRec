"""
LateFusionSASRecBoost: LateFusionSASRec 的干净门控变体。

与 LateFusionSASRec 的核心区别（消融"动态路由 + SGG 梯度截断"这套设计）：
  1. 删除 SGG（StopGradientGate）：门控融合不再做梯度截断，编码器梯度被 alpha 正常调制。
  2. 门控融合公式改为：final = alpha * logits_A + logits_B
        - alpha = sigmoid(gate_proj(concat(user_repr_A, user_repr_B))) ∈ (0, 1)
        - B 路（OpenAI）始终全量参与，alpha 只调制 A 路（CSFT）的参与量；
        - 结果范围在 logits_B（alpha→0）~ logits_A + logits_B（alpha→1）之间。
  3. 删除 TIE（TimeEncoding / timestamps_to_rel_dmh / use_time_encoding）逻辑。
  4. 删除 logits_norm（zscore / softmax）归一化逻辑：两路 logits 保持原始尺度融合。
  5. 删除两阶段交替训练（use_alternating / freeze_encoder / freeze_gate 等）逻辑。
  6. 不含 intent clustering（配置中也不再读取 num_intents/lambda_intent）。

保留 LateFusionSASRec 的其它结构：
  - 双路冻结预训练 embedding（emb_A/emb_B）-> 各自 adapter -> 共享 TransformerEncoder_v2
  - 独立位置编码 pos_emb_A/B；决策级 gate_proj（可开关：config fusion_gate）
  - geo 正则（lambda_geo / lambda_geo_B，默认 0 关闭）
  - 评估诊断：get_alpha_stats / get_logits_stats / get_oracle_stats

融合阶段开关（用于"早期融合 vs 晚期融合"对照，config）：
  - fusion_stage: 'late'（默认）= 现有行为：两路各自编码成序列表征，决策级融合
                  'early'      = 早期融合：编码器之前把两路物品表征合成单路，只过一遍
                                 shared_encoder，用单路表征对（融合后的）物品表打分
  - early_fusion_mode（仅 fusion_stage='early' 时生效）:
                  'add'（默认）= A_i + B_i（等权相加，对应 DualEmbedding2 的 sum 模式）
                  'gate'       = g_i * A_i + (1 - g_i) * B_i，g_i 为逐物品（逐位置）sigmoid 门控
      注意命令行只能写 'add' / 'gate'：不要写 'sum'，utils.parse_command_line_args 会对字符串
      做 eval，'sum' 会被解析成内置函数而静默失效。
  - early_fusion_weight（可选，仅 fusion_stage='early' 时生效）: 给定时用静态加权
                  w * A_i + B_i（w 是 A 路权重，取值 [0,1]，默认为 None 表示等权相加 A_i + B_i），
                  此时 early_fusion_mode 被忽略（会打印提示）。
                  与晚期 fixed_alpha 同构：都只给 A 路加权，B 路不缩放。
  早期融合下 fixed_alpha / fusion_gate 不生效（会被显式提示忽略）。

执行（供参考，具体以你的评测脚本为准）：
  # 晚期融合（现有）
  python repeated_evaluate_with_seqrec.py --model=LateFusionSASRecBoost \
      --dataset=Games_5core \
      --embedding=./item_info/Games_5core/<CSFT>_title_item_embs.npy \
      --embedding2=./output/Video_Games/openai_embs.npy \
      --fusion_gate=true --fusion_gate_init=0 --adapter_dims="[512,-1]" \
      --exp_seeds="2024,2025,2026"

  # 早期融合对照（编码器前融合，单路打分）
  python repeated_evaluate_with_seqrec.py --model=LateFusionSASRecBoost \
      --dataset=Games_5core \
      --embedding=./item_info/Games_5core/<CSFT>_title_item_embs.npy \
      --embedding2=./output/Video_Games/openai_embs.npy \
      --fusion_stage=early --early_fusion_mode=gate --adapter_dims="[512,-1]" \
      --exp_seeds="2024,2025,2026"
"""

import torch
import torch.nn as nn
import numpy as np

from seqrec.base import AbstractModel
from seqrec.modules import TransformerEncoder_v2, get_attention_mask, gather_indexes
from ..Embedding2 import GeometryAwareLinearAdapter


class LateFusionSASRecBoost(AbstractModel):
    def __init__(self, config: dict, pretrained_item_embeddings=None):
        super(LateFusionSASRecBoost, self).__init__(config=config)
        self.config = config

        # 融合相关配置
        self.use_gate = config.get('fusion_gate', False)
        self.init_gate_bias = config.get('fusion_gate_init', 0.0)
        # 静态门控（诊断用）：给定 fixed_alpha ∈ [0,1] 时 final = fixed_alpha*A + B；
        # None 表示使用可学习的动态门控（若 fusion_gate=True）或纯相加（fusion_gate=False）
        self.fixed_alpha = config.get('fixed_alpha', None)

        # 融合阶段：'late'（默认，决策级晚期融合）/ 'early'（编码器之前早期融合）
        self.fusion_stage = str(config.get('fusion_stage', 'late')).lower()
        if self.fusion_stage not in ('late', 'early'):
            raise ValueError(f"Unsupported fusion_stage: {self.fusion_stage!r}，可选 'late' / 'early'")
        # 早期融合模式：'add'=两路相加；'gate'=逐物品（逐位置）sigmoid 门控
        self.early_fusion_mode = str(config.get('early_fusion_mode', 'add')).lower()
        # 早期融合的静态权重：给定 w 时用 w*A+(1-w)*B（优先于 early_fusion_mode）；None 表示等权相加
        self.early_fusion_weight = config.get('early_fusion_weight', None)
        if self.fusion_stage == 'early':
            if self.early_fusion_mode not in ('add', 'gate'):
                raise ValueError(
                    f"Unsupported early_fusion_mode: {self.early_fusion_mode!r}，可选 'add' / 'gate'"
                    f"（勿用 'sum'：命令行字符串会被 eval 成内置函数）")
            if self.early_fusion_weight is not None:
                self.early_fusion_weight = float(self.early_fusion_weight)
                if not 0.0 <= self.early_fusion_weight <= 1.0:
                    raise ValueError(
                        f"early_fusion_weight 必须在 [0, 1] 内，当前为 {self.early_fusion_weight}")
                if self.early_fusion_mode == 'gate':
                    print("[EarlyFusion] 已给定 early_fusion_weight，early_fusion_mode='gate' 被忽略（改用静态凸组合）")
            ignored = [name for name, enabled in
                       (('fixed_alpha', self.fixed_alpha is not None), ('fusion_gate', self.use_gate)) if enabled]
            if ignored:
                print(f"[EarlyFusion] fusion_stage='early'，以下参数在早期融合下不生效: {', '.join(ignored)}")

        # logits 归一化已删除（不再支持 zscore/softmax），仅保留属性用于兼容打印显示
        self.logits_norm = config.get('logits_norm', None) or None

        # geo 相关配置（默认关闭）
        self.lambda_geo = config.get("lambda_geo", 0.0)
        self.lambda_geo_B = config.get("lambda_geo_B", 0.0)
        self.geometry_reg_sample_size = config.get("geometry_reg_sample_size", 0)

        # 确认输入是双路 embeddings: (embs_A, embs_B) 即 (CSFT, OpenAI)
        assert isinstance(pretrained_item_embeddings, (list, tuple)) and len(pretrained_item_embeddings) == 2, \
            "LateFusionSASRecBoost requires exactly two pretrained embedding sets: (CSFT, OpenAI)"
        embs_A, embs_B = pretrained_item_embeddings
        assert embs_A.shape[0] == config['item_num'] + 1, f"Embedding A shape mismatch, expected {config['item_num'] + 1}, got {embs_A.shape[0]}"
        assert embs_B.shape[0] == config['item_num'] + 1, f"Embedding B shape mismatch, expected {config['item_num'] + 1}, got {embs_B.shape[0]}"

        # 1. 冻结两路预训练文本 Embedding
        self.emb_A = nn.Embedding.from_pretrained(embs_A, padding_idx=0)
        self.emb_A.weight.requires_grad = False
        self.emb_B = nn.Embedding.from_pretrained(embs_B, padding_idx=0)
        self.emb_B.weight.requires_grad = False

        # 2. 独立输入适配器映射到统一 hidden 维度
        self.adapter_A = self._build_adapter(embs_A.shape[-1])
        self.adapter_B = self._build_adapter(embs_B.shape[-1])

        # 3. 独立位置编码 + dropout
        self.pos_emb_A = nn.Embedding(config['max_seq_length'], config['hidden_size'])
        self.pos_emb_B = nn.Embedding(config['max_seq_length'], config['hidden_size'])
        self.emb_dropout = nn.Dropout(config['dropout'])

        # 4. 共享 Transformer 编码器（序列建模层共享，adapter/pos_emb 各自保留）
        self.shared_encoder = TransformerEncoder_v2(config)

        # 5. 决策级动态门控（基于两路序列最终表示）
        if self.use_gate:
            self.gate_proj = nn.Linear(config['hidden_size'] * 2, 1)
            nn.init.xavier_uniform_(self.gate_proj.weight)
            if self.init_gate_bias is not None:
                nn.init.constant_(self.gate_proj.bias, self.init_gate_bias)
            else:
                nn.init.zeros_(self.gate_proj.bias)

        # 5b. 早期融合的物品级门控（融合发生在编码器之前，故门控按物品/位置逐个计算）
        if self.fusion_stage == 'early' and self.early_fusion_mode == 'gate' and self.early_fusion_weight is None:
            self.early_gate_proj = nn.Linear(config['hidden_size'] * 2, 1)
            nn.init.xavier_uniform_(self.early_gate_proj.weight)
            if self.init_gate_bias is not None:
                nn.init.constant_(self.early_gate_proj.bias, self.init_gate_bias)
            else:
                nn.init.zeros_(self.early_gate_proj.bias)

        # 6. 损失函数
        if config['loss_type'] == 'ce':
            self.loss_func = nn.CrossEntropyLoss()
        elif config['loss_type'] == 'bce':
            self.loss_func = nn.BCEWithLogitsLoss()
        else:
            raise ValueError(f"Unsupported loss_type: {config['loss_type']}")

        # 7. 评估统计缓存（预测阶段收集，供评估后打印）
        self._alpha_samples = []
        self._early_alpha_samples = []   # 早期融合门控的逐物品/逐位置 alpha
        self._logits_A_means = []
        self._logits_B_means = []
        self._logits_A_stds = []
        self._logits_B_stds = []
        # 归一化统计列表仅用于对齐 repeated_evaluate 的打印接口；本变体不归一化，
        # 记录值与原始 logits 统计一致。
        self._logits_A_norm_means = []
        self._logits_B_norm_means = []
        self._logits_A_norm_stds = []
        self._logits_B_norm_stds = []
        # oracle/分歧度分析
        self._oracle_analysis = str(config.get('oracle_analysis', False)).lower() in ('true', '1', 'yes')
        self._oracle_topk_A = []
        self._oracle_topk_B = []
        self._oracle_labels = []

    def _build_adapter(self, input_dim):
        """根据 adapter_dims 配置构建 adapter（-1 结尾；单层 -1 时用 GeometryAwareLinearAdapter）"""
        adapter_dims = self.config.get('adapter_dims', [-1])
        if len(adapter_dims) == 1 and adapter_dims[0] == -1:
            adapter = GeometryAwareLinearAdapter(
                input_dim,
                self.config['hidden_size'],
                bias=self.config.get('adapter_bias', True),
            )
        else:
            assert adapter_dims[-1] == -1, "Last element of adapter_dims must be -1"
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

    def get_representation_A(self, item_seqs, seq_lengths):
        """路径 A: CSFT 序列特征提取"""
        inputs_emb = self.adapter_A(self.emb_A(item_seqs))
        inputs_emb += self.pos_emb_A(torch.arange(self.config['max_seq_length']).to(inputs_emb.device))
        seq = self.emb_dropout(inputs_emb)

        mask = torch.ne(item_seqs, 0).float().to(inputs_emb.device)
        attention_mask = get_attention_mask(mask, bidirectional=False)
        seq = self.shared_encoder(seq, attention_mask=attention_mask)
        seq_out = seq[-1]
        return gather_indexes(seq_out, seq_lengths - 1)  # [B, H]

    def get_representation_B(self, item_seqs, seq_lengths):
        """路径 B: OpenAI 序列特征提取"""
        inputs_emb = self.adapter_B(self.emb_B(item_seqs))
        inputs_emb += self.pos_emb_B(torch.arange(self.config['max_seq_length']).to(inputs_emb.device))
        seq = self.emb_dropout(inputs_emb)

        mask = torch.ne(item_seqs, 0).float().to(inputs_emb.device)
        attention_mask = get_attention_mask(mask, bidirectional=False)
        seq = self.shared_encoder(seq, attention_mask=attention_mask)
        seq_out = seq[-1]
        return gather_indexes(seq_out, seq_lengths - 1)  # [B, H]

    def get_all_embeddings(self, device=None, which="sum"):
        """导出全库物品嵌入 [item_num+1, hidden]，供相似性统计 / t-SNE 可视化。

        repeated_evaluate_with_seqrec.py 的 --save_final_embs 会调用本方法。
        which 指定导出哪一路（晚期决策级融合不存在单一融合表征）：
          "sum"（默认）: adapter_A(emb_A) + adapter_B(emb_B)，两路逐元素和作为代理
          "A"          : 仅 adapter_A(emb_A)，CSFT 支路
          "B"          : 仅 adapter_B(emb_B)，OpenAI/text-embedding 支路
        第 0 行为 padding 占位行（emb 的 padding_idx=0）。
        """
        dev = device if device is not None else self.emb_A.weight.device
        all_item_ids = torch.arange(self.config['item_num'] + 1, device=dev)
        with torch.no_grad():
            repr_A = self.adapter_A(self.emb_A(all_item_ids))  # [N, H]
            repr_B = self.adapter_B(self.emb_B(all_item_ids))  # [N, H]
        if which == "A":
            return repr_A
        if which == "B":
            return repr_B
        return repr_A + repr_B

    def _fuse_item_repr(self, item_ids):
        """早期融合：在编码器之前把两路物品表征合成单路（逐物品/逐位置进行）。

        - early_fusion_weight 给定 w : w * A_i + B_i（静态加权，B 不加权，与晚期 fixed_alpha 同构）
        - 'add'                      : A_i + B_i
        - 'gate'                     : g_i * A_i + (1 - g_i) * B_i，g_i = sigmoid(early_gate_proj([A_i, B_i]))
        输出维度与单路一致 [*, H]，可直接喂给 shared_encoder 或与用户表征打分。
        """
        repr_A = self.adapter_A(self.emb_A(item_ids))
        repr_B = self.adapter_B(self.emb_B(item_ids))
        if self.early_fusion_weight is not None:
            return self.early_fusion_weight * repr_A + repr_B
        if self.early_fusion_mode == 'gate':
            gate = torch.sigmoid(self.early_gate_proj(torch.cat([repr_A, repr_B], dim=-1)))  # [*, 1]
            self._early_alpha_samples.append(gate.detach().float().cpu().numpy().reshape(-1))
            return gate * repr_A + (1 - gate) * repr_B
        return repr_A + repr_B

    def get_representation_early(self, item_seqs, seq_lengths):
        """早期融合路径：先融合物品表征（单路），再过 shared_encoder（位置编码复用 pos_emb_A）"""
        inputs_emb = self._fuse_item_repr(item_seqs)
        inputs_emb = inputs_emb + self.pos_emb_A(torch.arange(self.config['max_seq_length']).to(inputs_emb.device))
        seq = self.emb_dropout(inputs_emb)

        mask = torch.ne(item_seqs, 0).float().to(inputs_emb.device)
        attention_mask = get_attention_mask(mask, bidirectional=False)
        seq = self.shared_encoder(seq, attention_mask=attention_mask)
        seq_out = seq[-1]
        return gather_indexes(seq_out, seq_lengths - 1)  # [B, H]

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

    def _fuse(self, logits_A, logits_B, user_repr_A, user_repr_B):
        """融合规则：
        - fixed_alpha 给定：final = fixed_alpha * logits_A + logits_B（静态调制 A）
        - fusion_gate=True：final = alpha * logits_A + logits_B，alpha 为动态 sigmoid 门控
        - 其余：final = logits_A + logits_B（等权相加）
        无 SGG、无 logits 归一化。
        """
        if self.fixed_alpha is not None:
            return self.fixed_alpha * logits_A + logits_B
        if self.use_gate:
            alpha = torch.sigmoid(self.gate_proj(torch.cat([user_repr_A, user_repr_B], dim=-1)))  # [B, 1]
            # 记录逐样本 alpha（每个用户一个值）
            self._alpha_samples.append(alpha.detach().float().cpu().numpy().reshape(-1))
            return alpha * logits_A + logits_B
        return logits_A + logits_B

    def forward(self, batch):
        if self.fusion_stage == 'early':
            # 早期融合：编码器之前合成单路表征，单路打分（不做任何晚期融合）
            user_repr = self.get_representation_early(batch['item_seqs'], batch['seq_lengths'])  # [B, H]
            all_item_ids = torch.arange(self.config['item_num'] + 1, device=user_repr.device)
            items_emb = self._fuse_item_repr(all_item_ids)  # [N, H]
            final_logits = torch.matmul(user_repr, items_emb.transpose(0, 1))  # [B, N]
        else:
            # 1. 两条路径的用户序列表征
            user_repr_A = self.get_representation_A(batch['item_seqs'], batch['seq_lengths'])  # [B, H]
            user_repr_B = self.get_representation_B(batch['item_seqs'], batch['seq_lengths'])  # [B, H]

            # 2. 两条路径下全库商品的目标表征
            all_item_ids = torch.arange(self.config['item_num'] + 1, device=user_repr_A.device)
            items_emb_A = self.adapter_A(self.emb_A(all_item_ids))  # [N, H]
            items_emb_B = self.adapter_B(self.emb_B(all_item_ids))  # [N, H]

            # 3. 两路打分
            logits_A = torch.matmul(user_repr_A, items_emb_A.transpose(0, 1))  # [B, N]
            logits_B = torch.matmul(user_repr_B, items_emb_B.transpose(0, 1))  # [B, N]

            # 4. 融合（raw logits，不做归一化；无 SGG）
            final_logits = self._fuse(logits_A, logits_B, user_repr_A, user_repr_B)

        # 5. 推荐损失
        if self.config['loss_type'] == 'ce':
            rec_loss = self.loss_func(final_logits, batch['labels'].view(-1))
        else:
            labels_neg = self._generate_negative_samples(batch)
            pos_scores = torch.gather(final_logits, 1, batch['labels'].view(-1, 1))
            neg_scores = torch.gather(final_logits, 1, labels_neg)
            scores = torch.cat((pos_scores, neg_scores), dim=1).view(-1, 1)
            pos_labels = torch.ones((batch['labels'].shape[0], 1), device=final_logits.device)
            neg_labels = torch.zeros((batch['labels'].shape[0], labels_neg.shape[1]), device=final_logits.device)
            labels = torch.cat((pos_labels, neg_labels), dim=1).view(-1, 1)
            rec_loss = self.loss_func(scores, labels)

        geo_loss_A = self.calculate_geo_loss_A(batch)
        geo_loss_B = self.calculate_geo_loss_B(batch)
        loss = rec_loss + self.lambda_geo * geo_loss_A + self.lambda_geo_B * geo_loss_B

        return {
            'loss': loss,
            'rec_loss': rec_loss.detach(),
            'geo_loss_A': geo_loss_A.detach(),
            'geo_loss_B': geo_loss_B.detach(),
        }

    def predict(self, batch, n_return_sequences=1, mask_history=False):
        """预测 top-k 物品。

        mask_history: 是否把用户输入历史中已出现的物品从候选中屏蔽（置 -inf）。
                       默认 False（与主流序列推荐协议一致，重复消费可被命中）。
                       仅为消融/诊断用的协议变体，只在显式开启时生效。
        """
        if self.fusion_stage == 'early':
            # 早期融合：单路表征 + 融合后的物品表打分（不存在两路 logits，故跳过尺度/oracle 统计）
            user_repr = self.get_representation_early(batch['item_seqs'], batch['seq_lengths'])
            all_item_ids = torch.arange(self.config['item_num'] + 1, device=user_repr.device)
            items_emb = self._fuse_item_repr(all_item_ids)
            final_logits = torch.matmul(user_repr, items_emb.transpose(0, 1))
        else:
            user_repr_A = self.get_representation_A(batch['item_seqs'], batch['seq_lengths'])
            user_repr_B = self.get_representation_B(batch['item_seqs'], batch['seq_lengths'])

            all_item_ids = torch.arange(self.config['item_num'] + 1, device=user_repr_A.device)
            items_emb_A = self.adapter_A(self.emb_A(all_item_ids))
            items_emb_B = self.adapter_B(self.emb_B(all_item_ids))

            logits_A = torch.matmul(user_repr_A, items_emb_A.transpose(0, 1))
            logits_B = torch.matmul(user_repr_B, items_emb_B.transpose(0, 1))

            # 记录两路 logits 的 batch 均值/方差（原始尺度）
            self._logits_A_means.append(logits_A.mean().item())
            self._logits_B_means.append(logits_B.mean().item())
            self._logits_A_stds.append(logits_A.std().item())
            self._logits_B_stds.append(logits_B.std().item())
            # 本变体不归一化：norm 统计 = 原始统计（仅用于兼容打印接口）
            self._logits_A_norm_means.append(logits_A.mean().item())
            self._logits_B_norm_means.append(logits_B.mean().item())
            self._logits_A_norm_stds.append(logits_A.std().item())
            self._logits_B_norm_stds.append(logits_B.std().item())

            # oracle/分歧度分析（基于归一化前的原始两路 logits）
            if self._oracle_analysis:
                pool = self.config['select_pool']
                self._oracle_topk_A.append(
                    logits_A[:, pool[0]:pool[1]].topk(n_return_sequences, dim=-1).indices.detach().cpu().numpy() + pool[0])
                self._oracle_topk_B.append(
                    logits_B[:, pool[0]:pool[1]].topk(n_return_sequences, dim=-1).indices.detach().cpu().numpy() + pool[0])
                self._oracle_labels.append(batch['labels'].detach().cpu().numpy())

            # 融合后取 top-k（预测阶段不使用固定 alpha，动态门控同 forward）
            final_logits = self._fuse(logits_A, logits_B, user_repr_A, user_repr_B)

        scores = final_logits[:, self.config['select_pool'][0]: self.config['select_pool'][1]]
        if mask_history:
            # 协议变体：屏蔽用户输入历史中已出现的物品（默认关闭，主表口径不受影响）
            pool_start, pool_end = self.config['select_pool']
            hist = batch['item_seqs']                                    # [B, L]，0 为 padding
            valid = (hist >= pool_start) & (hist < pool_end)             # 落在候选池内的历史物品
            banned = torch.zeros_like(scores, dtype=torch.bool)
            if valid.any():
                rows = torch.arange(scores.size(0), device=scores.device).unsqueeze(1).expand_as(hist)
                banned[rows[valid], hist[valid] - pool_start] = True
            scores = scores.masked_fill(banned, float('-inf'))
        preds = scores.topk(n_return_sequences, dim=-1).indices + self.config['select_pool'][0]
        return preds

    def get_alpha_stats(self):
        """返回评估阶段逐样本 alpha 统计 (mean, std, min, max, n)；未启用门控或无数据返回 None"""
        if not self.use_gate or len(self._alpha_samples) == 0:
            return None
        arr = np.concatenate(self._alpha_samples)
        return float(arr.mean()), float(arr.std()), float(arr.min()), float(arr.max()), int(arr.size)

    def get_early_alpha_stats(self):
        """返回早期融合门控的逐物品/逐位置 alpha 统计 (mean, std, min, max, n)；未启用或无数据返回 None。

        与 get_alpha_stats 的区别：这里是每个物品/每个位置一个 alpha（早期融合），
        而 get_alpha_stats 是每个用户一个 alpha（晚期决策级融合）。
        """
        if self.fusion_stage != 'early' or self.early_fusion_mode != 'gate' or len(self._early_alpha_samples) == 0:
            return None
        arr = np.concatenate(self._early_alpha_samples)
        return float(arr.mean()), float(arr.std()), float(arr.min()), float(arr.max()), int(arr.size)

    def get_logits_stats(self):
        """返回评估阶段两路 logits 的尺度统计；无数据返回 None。

        返回: (mean_A, mean_B, std_A, std_B, ratio, n_batches,
              norm_mean_A, norm_mean_B, norm_std_A, norm_std_B)
        本变体不归一化，norm_* 与原始统计一致。
        """
        if len(self._logits_A_means) == 0 or len(self._logits_B_means) == 0:
            return None
        mean_A = float(np.mean(self._logits_A_means))
        mean_B = float(np.mean(self._logits_B_means))
        std_A = float(np.mean(self._logits_A_stds))
        std_B = float(np.mean(self._logits_B_stds))
        n = min(len(self._logits_A_means), len(self._logits_B_means))
        return (mean_A, mean_B, std_A, std_B,
                (mean_A / mean_B if mean_B != 0 else float('inf')), n,
                mean_A, mean_B, std_A, std_B)

    def reset_oracle_stats(self):
        """清空 oracle 缓存，使统计只覆盖本次评估（调用方在 test 前调用）"""
        self._oracle_topk_A = []
        self._oracle_topk_B = []
        self._oracle_labels = []

    def get_oracle_stats(self):
        """返回 oracle/分歧度分析结果；未开启或无数据返回 None。

        返回: (k, avg_jaccard, avg_divergence, recall_A, recall_B, recall_oracle,
              only_A, only_B, both, none, num_users)
        """
        if len(self._oracle_topk_A) == 0:
            return None
        A = np.concatenate(self._oracle_topk_A, axis=0)
        B = np.concatenate(self._oracle_topk_B, axis=0)
        labels = np.concatenate(self._oracle_labels, axis=0).reshape(-1)

        k = int(A.shape[1])
        n = int(A.shape[0])
        hitA = (A == labels[:, None]).any(axis=1)
        hitB = (B == labels[:, None]).any(axis=1)

        recA = float(hitA.mean())
        recB = float(hitB.mean())
        recOracle = float((hitA | hitB).mean())
        onlyA = float((hitA & ~hitB).mean())
        onlyB = float((hitB & ~hitA).mean())
        both = float((hitA & hitB).mean())
        none = float((~hitA & ~hitB).mean())

        jaccards = []
        for i in range(n):
            sa, sb = set(A[i].tolist()), set(B[i].tolist())
            union = len(sa | sb)
            jaccards.append(len(sa & sb) / union if union else 1.0)
        jacc = float(np.mean(jaccards))

        return k, jacc, 1.0 - jacc, recA, recB, recOracle, onlyA, onlyB, both, none, n
