import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

from seqrec.base import AbstractModel
from seqrec.modules import TransformerEncoder_v2, get_attention_mask, gather_indexes
from ..Embedding2 import GeometryAwareLinearAdapter

class StopGradientGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s_A, s_B, alpha):
        ctx.save_for_backward(s_A, s_B, alpha)
        return alpha * s_A + (1 - alpha) * s_B

    @staticmethod
    def backward(ctx, grad_output):
        s_A, s_B, alpha = ctx.saved_tensors
        grad_s_A = grad_output        # 全量，不乘 alpha
        grad_s_B = grad_output        # 全量，不乘 (1-alpha)
        grad_alpha = ((s_A - s_B) * grad_output).sum(dim=-1, keepdim=True)
        return grad_s_A, grad_s_B, grad_alpha

class TimeEncoding(nn.Module):
    """TIE 时间感知位置编码（8 维一组、4 时间信号互补版）。

    每个 2D 维度对做一次 RoPE 式旋转（不引入可学习参数）：
      (0,1) recency：距序列最后一个有效交互的天数（log1p 压缩），天然含跨年信息
      (2,3) day    ：月内日 1-31（周期分量）
      (4,5) month  ：年内月 1-12（周期分量）
      (6,7) hour   ：日内小时 0-24（周期分量）
    频率 theta_j = exp(-8j * ln(10000) / d)，j = 0 .. d/8-1。

    recency（相对时间差）与绝对周期分量互补：前者刻画"最近性"（低频购买更有区分度），
    后者刻画周期性（每月 1 号、换季等）。padding 位置的时间信号在
    timestamps_to_rel_dmh 中已置 0（旋转角 0，嵌入原样保留）。
    兼容 d % 8 != 0：仅旋转前 d_rot = d - (d % 8) 维，剩余维度原样保留。
    """

    def __init__(self, d_model, dropout=0.2):
        super().__init__()
        self.d_rot = (d_model // 8) * 8
        assert self.d_rot >= 8, f"d_model={d_model} 过小，无法进行 8 维组时间旋转"
        idx = torch.arange(0, self.d_rot, 8, dtype=torch.float32)   # j*8, j=0..d_rot/8-1
        theta = torch.exp(idx * -(math.log(10000.0) / d_model))     # [d_rot/8]
        self.register_buffer('theta', theta)
        self.drop = nn.Dropout(p=dropout)

    def forward(self, x, t_r, t_d, t_m, t_h):
        """x: [b, n, d]；t_r/t_d/t_m/t_h: [b, n]（float，recency/day/month/hour）。返回 [b, n, d]"""
        x_rot = x[..., :self.d_rot]
        x_rest = x[..., self.d_rot:] if self.d_rot < x.size(-1) else None

        pr = t_r.unsqueeze(-1) * self.theta    # [b, n, d_rot/8]
        pd = t_d.unsqueeze(-1) * self.theta
        pm = t_m.unsqueeze(-1) * self.theta
        ph = t_h.unsqueeze(-1) * self.theta
        cos_r, sin_r = torch.cos(pr), torch.sin(pr)
        cos_d, sin_d = torch.cos(pd), torch.sin(pd)
        cos_m, sin_m = torch.cos(pm), torch.sin(pm)
        cos_h, sin_h = torch.cos(ph), torch.sin(ph)

        x_1, x_2 = x_rot[..., 0::8], x_rot[..., 1::8]
        x_3, x_4 = x_rot[..., 2::8], x_rot[..., 3::8]
        x_5, x_6 = x_rot[..., 4::8], x_rot[..., 5::8]
        x_7, x_8 = x_rot[..., 6::8], x_rot[..., 7::8]

        r1 = x_1 * cos_r + x_2 * sin_r
        r2 = x_2 * cos_r - x_1 * sin_r
        d1 = x_3 * cos_d + x_4 * sin_d
        d2 = x_4 * cos_d - x_3 * sin_d
        m3 = x_5 * cos_m + x_6 * sin_m
        m4 = x_6 * cos_m - x_5 * sin_m
        h5 = x_7 * cos_h + x_8 * sin_h
        h6 = x_8 * cos_h - x_7 * sin_h
        out = torch.cat([r1, r2, d1, d2, m3, m4, h5, h6], dim=-1)  # [b, n, d_rot]
        if x_rest is not None:
            out = torch.cat([out, x_rest], dim=-1)                 # [b, n, d]
        return self.drop(out)


def timestamps_to_rel_dmh(times_ms):
    """毫秒时间戳 -> (recency, day, month, hour) 四个 float 张量（[b, n]）。

    - recency：距序列最后一个有效交互的天数，log1p 压缩（越早的交互值越大，天然含跨年信息）
    - day/month/hour：公历绝对周期分量（civil_from_days）
    全程 int64 计算，避免 float32 精度丢失（毫秒时间戳 ~1.7e12 超出 float32 有效位，
    直接转 float 会引入数十万毫秒级误差导致 hour 偏移）。
    padding 位置（时间戳 0）四个分量均置 0：旋转角 0，嵌入原样保留。
    """
    times = times_ms.long()
    # 最后一个有效交互时间：时间戳单调递增，每行最大值即最后一个非零（全 padding 行 = 0）
    last_valid = times.max(dim=-1, keepdim=True).values.clamp(min=0)   # [b, 1]
    recency_days = (last_valid - times).float() / 86400000.0           # 天（可带小数）
    recency = torch.log1p(torch.clamp(recency_days, min=0.0))          # log1p 防低维角度爆炸

    days = torch.div(times, 1000 * 86400, rounding_mode='floor')
    z = days + 719468
    era = torch.div(z, 146097, rounding_mode='floor')
    doe = z - era * 146097
    yoe = torch.div(doe - torch.div(doe, 1460, rounding_mode='floor') +
                    torch.div(doe, 36524, rounding_mode='floor') -
                    torch.div(doe, 146096, rounding_mode='floor'), 365, rounding_mode='floor')
    doy = doe - (365 * yoe + torch.div(yoe, 4, rounding_mode='floor') - torch.div(yoe, 100, rounding_mode='floor'))
    mp = torch.div(5 * doy + 2, 153, rounding_mode='floor')
    day = doy - torch.div(153 * mp + 2, 5, rounding_mode='floor') + 1
    month = mp + torch.where(mp < 10, 3, -9)
    hour = torch.remainder(times, 1000 * 86400).float() / 3600000.0

    pad = (times == 0)
    recency = recency.masked_fill(pad, 0.0)
    return (recency,
            day.masked_fill(pad, 0.0).float(),
            month.masked_fill(pad, 0.0).float(),
            hour.masked_fill(pad, 0.0))

class LateFusionSASRec(AbstractModel):
    def __init__(self, config: dict, pretrained_item_embeddings=None):
        super(LateFusionSASRec, self).__init__(config=config)
        self.config = config
        
        # 提取融合相关配置
        self.use_gate = config.get('fusion_gate', False)
        self.init_gate_bias = config.get('fusion_gate_init', 0.0)
        # 固定融合权重（None=用门控；设值如 0.5 则绕过门控强制平均，用于诊断"冗余 vs 门控没学好"）
        self.fixed_alpha = config.get('fixed_alpha', None)

        # 融合前 logits 归一化：''/None/'none'=不归一化；'softmax'=逐行概率化；
        # 'zscore'=逐用户标准化 (x-μ)/σ，两路均值 0 方差 1，量级严格对齐（推荐）
        self.logits_norm = config.get('logits_norm', None) or None
        if self.logits_norm not in (None, 'none', 'softmax', 'zscore'):
            raise ValueError(f"Unsupported logits_norm: {self.logits_norm}")
        
        # geo 相关配置
        self.lambda_geo = config.get("lambda_geo", 0.0)
        self.lambda_geo_B = config.get("lambda_geo_B", 0.0)
        self.geometry_reg_sample_size = config.get("geometry_reg_sample_size", 0)

        # 时间感知编码（TIE）配置
        self.use_time_encoding = config.get('use_time_encoding', False)
        self.time_encoding_route = config.get('time_encoding_route', 'A')  # 'A'/'B'/'both'
        self.time_add_pos = config.get('time_add_pos', False)  # True=TIE 与位置编码叠加；False=TIE 替代位置编码
        if self.use_time_encoding:
            self.tie_A = TimeEncoding(config['hidden_size'])
            self.tie_B = TimeEncoding(config['hidden_size'])

        # 确认输入是双路 embeddings: (embs_A, embs_B) 即 (CSFT, RoBERTa)
        assert isinstance(pretrained_item_embeddings, (list, tuple)) and len(pretrained_item_embeddings) == 2, \
            "LateFusionSASRec requires exactly two pretrained embedding sets: (CSFT, RoBERTa)"
            
        embs_A, embs_B = pretrained_item_embeddings
        assert embs_A.shape[0] == config['item_num'] + 1, f"Embedding A shape mismatch, expected {config['item_num'] + 1}, got {embs_A.shape[0]}"
        assert embs_B.shape[0] == config['item_num'] + 1, f"Embedding B shape mismatch, expected {config['item_num'] + 1}, got {embs_B.shape[0]}"

        # 1. 冻结两路预训练的文本 Embedding
        self.emb_A = nn.Embedding.from_pretrained(embs_A, padding_idx=0)
        self.emb_A.weight.requires_grad = False

        self.emb_B = nn.Embedding.from_pretrained(embs_B, padding_idx=0)
        self.emb_B.weight.requires_grad = False

        # 2. 独立的输入适配器（线性映射）将双路映射到统一维度 (hidden_size)
        self.adapter_A = self._build_adapter(embs_A.shape[-1])  # 映射 CSFT
        self.adapter_B = self._build_adapter(embs_B.shape[-1])  # 映射 RoBERTa

        # 3. 独立的位置编码
        self.pos_emb_A = nn.Embedding(config['max_seq_length'], config['hidden_size'])
        self.pos_emb_B = nn.Embedding(config['max_seq_length'], config['hidden_size'])
        self.emb_dropout = nn.Dropout(config['dropout'])

        # 4. 共享 Transformer 编码器（两路共用同一套自注意力参数，减少约一半参数）
        # 两路各自保留 adapter / pos_emb / tie / items_emb 投影，仅序列建模层共享
        self.shared_encoder = TransformerEncoder_v2(config)

        # 5. 决策级动态门控 (门控基于两路序列的最终表示进行融合)
        if self.use_gate:
            self.gate_proj = nn.Linear(config['hidden_size'] * 2, 1)
            nn.init.xavier_uniform_(self.gate_proj.weight)
            if self.init_gate_bias is not None:
                nn.init.constant_(self.gate_proj.bias, self.init_gate_bias)
            else:
                nn.init.zeros_(self.gate_proj.bias)

        # 6. 两阶段交替训练：默认关闭，启用后奇数步冻结门控、按固定 α=alt_fixed_alpha 更新编码器，偶数步冻结编码器更新门控
        self.use_alternating = config.get('use_alternating', False)
        self.alt_fixed_alpha = float(config.get('alt_fixed_alpha', 0.5))  # 交替训练奇数步的固定融合系数（可设 0.3/0.5/0.7 等）
        self._use_fixed_alpha = False  # 交替训练时奇数步强制使用 alt_fixed_alpha

        # 6. 损失函数
        if config['loss_type'] == 'ce':
            self.loss_func = nn.CrossEntropyLoss()
        elif config['loss_type'] == 'bce':
            self.loss_func = nn.BCEWithLogitsLoss()
        else:
            raise ValueError(f"Unsupported loss_type: {config['loss_type']}")

        # 7. 评估阶段 alpha 统计（样本级，用于判断门控是否真正 per-user 动态）
        self._alpha_samples = []
        # 8. 评估阶段两路 logits 尺度统计（用于解释门控权重与真实贡献的差异）
        self._logits_A_means = []
        self._logits_B_means = []
        self._logits_A_stds = []
        self._logits_B_stds = []
        # 8b. 评估阶段归一化后的 logits 尺度统计（验证两路是否已对齐到同一量级）
        self._logits_A_norm_means = []
        self._logits_B_norm_means = []
        self._logits_A_norm_stds = []
        self._logits_B_norm_stds = []
        # 9. oracle/分歧度分析：评估时收集两路各自 top-k 与标签，量化动态路由理论上限
        self._oracle_analysis = str(config.get('oracle_analysis', False)).lower() in ('true', '1', 'yes')
        self._oracle_topk_A = []
        self._oracle_topk_B = []
        self._oracle_labels = []

    def freeze_encoder(self):
        """冻结编码器参数（adapter_A/B, pos_emb_A/B, shared_encoder, tie_A/B, emb_A/B）"""
        for param in self.emb_A.parameters():
            param.requires_grad = False
        for param in self.emb_B.parameters():
            param.requires_grad = False
        for param in self.adapter_A.parameters():
            param.requires_grad = False
        for param in self.adapter_B.parameters():
            param.requires_grad = False
        for param in self.pos_emb_A.parameters():
            param.requires_grad = False
        for param in self.pos_emb_B.parameters():
            param.requires_grad = False
        for param in self.shared_encoder.parameters():
            param.requires_grad = False
        if self.use_time_encoding:
            for param in self.tie_A.parameters():
                param.requires_grad = False
            for param in self.tie_B.parameters():
                param.requires_grad = False

    def freeze_gate(self):
        """冻结门控参数（gate_proj）"""
        if self.use_gate:
            for param in self.gate_proj.parameters():
                param.requires_grad = False

    def unfreeze_encoder(self):
        """解冻编码器参数"""
        for param in self.emb_A.parameters():
            param.requires_grad = False  # emb_A/B 始终冻结
        for param in self.emb_B.parameters():
            param.requires_grad = False
        for param in self.adapter_A.parameters():
            param.requires_grad = True
        for param in self.adapter_B.parameters():
            param.requires_grad = True
        for param in self.pos_emb_A.parameters():
            param.requires_grad = True
        for param in self.pos_emb_B.parameters():
            param.requires_grad = True
        for param in self.shared_encoder.parameters():
            param.requires_grad = True
        if self.use_time_encoding:
            for param in self.tie_A.parameters():
                param.requires_grad = True
            for param in self.tie_B.parameters():
                param.requires_grad = True

    def unfreeze_gate(self):
        """解冻门控参数"""
        if self.use_gate:
            for param in self.gate_proj.parameters():
                param.requires_grad = True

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

    def _normalize_logits(self, logits):
        """融合前对 logits 做归一化，对齐两路尺度（默认不归一化）。

        - 'zscore'：逐用户在候选池上标准化 (x-μ)/σ，两路均值 0 方差 1，量级严格对齐，
          且标准化后仍是 logits 尺度，CE 损失可直接计算（推荐）。
        - 'softmax'：逐行概率化，两路和均为 1；但分布锐度差异仍可能巨大
          （大尺度支路近似 one-hot，易致门控退化），且 CE 需在 log 域计算（见 forward）。
        """
        if self.logits_norm in (None, 'none', ''):
            return logits
        if self.logits_norm == 'softmax':
            return F.softmax(logits, dim=-1)
        if self.logits_norm == 'zscore':
            mean = logits.mean(dim=-1, keepdim=True)
            std = logits.std(dim=-1, keepdim=True)
            return (logits - mean) / (std + 1e-8)
        raise ValueError(f"Unsupported logits_norm: {self.logits_norm}")

    def get_representation_A(self, item_seqs, seq_lengths, time_seqs=None):
        """路径 A: CSFT 序列特征提取"""
        inputs_emb = self.adapter_A(self.emb_A(item_seqs))
        time_applied = False
        if self.use_time_encoding and time_seqs is not None and self.time_encoding_route in ('A', 'both'):
            t_r, t_d, t_m, t_h = timestamps_to_rel_dmh(time_seqs)
            inputs_emb = self.tie_A(inputs_emb, t_r, t_d, t_m, t_h)
            time_applied = True
        if self.time_add_pos or not time_applied:
            inputs_emb += self.pos_emb_A(torch.arange(self.config['max_seq_length']).to(inputs_emb.device))
        seq = self.emb_dropout(inputs_emb)

        mask = torch.ne(item_seqs, 0).float().to(inputs_emb.device)
        attention_mask = get_attention_mask(mask, bidirectional=False)
        seq = self.shared_encoder(seq, attention_mask=attention_mask)
        seq_out = seq[-1]

        return gather_indexes(seq_out, seq_lengths - 1) # [B, H]

    def get_representation_B(self, item_seqs, seq_lengths, time_seqs=None):
        """路径 B: RoBERTa 序列特征提取"""
        inputs_emb = self.adapter_B(self.emb_B(item_seqs))
        time_applied = False
        if self.use_time_encoding and time_seqs is not None and self.time_encoding_route in ('B', 'both'):
            t_r, t_d, t_m, t_h = timestamps_to_rel_dmh(time_seqs)
            inputs_emb = self.tie_B(inputs_emb, t_r, t_d, t_m, t_h)
            time_applied = True
        if self.time_add_pos or not time_applied:
            inputs_emb += self.pos_emb_B(torch.arange(self.config['max_seq_length']).to(inputs_emb.device))
        seq = self.emb_dropout(inputs_emb)

        mask = torch.ne(item_seqs, 0).float().to(inputs_emb.device)
        attention_mask = get_attention_mask(mask, bidirectional=False)
        seq = self.shared_encoder(seq, attention_mask=attention_mask)
        seq_out = seq[-1]

        return gather_indexes(seq_out, seq_lengths - 1) # [B, H]
        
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
        """对 CSFT (路径 A) 计算 geo loss"""
        if self.lambda_geo <= 0.0:
            return batch['item_seqs'].new_tensor(0.0, dtype=torch.float32)

        geo_items = self._sample_geometry_items(batch)
        if geo_items.numel() <= 1:
            return batch['item_seqs'].new_tensor(0.0, dtype=torch.float32)

        geo_embs = self.adapter_A(self.emb_A(geo_items))
        return self._compute_geo_loss(geo_embs)

    def calculate_geo_loss_B(self, batch):
        """对 RoBERTa (路径 B) 计算 geo loss"""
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

    def forward(self, batch):
        # 1. 分别获取两条路径下的用户序列表征
        user_repr_A = self.get_representation_A(batch['item_seqs'], batch['seq_lengths'], batch.get('time_seqs')) # [B, H]
        user_repr_B = self.get_representation_B(batch['item_seqs'], batch['seq_lengths'], batch.get('time_seqs')) # [B, H]

        # 2. 分别获取两条路径下全库商品的目标表征
        all_item_ids = torch.arange(self.config['item_num'] + 1, device=user_repr_A.device)
        items_emb_A = self.adapter_A(self.emb_A(all_item_ids)) # [Num_Items, H]
        items_emb_B = self.adapter_B(self.emb_B(all_item_ids)) # [Num_Items, H]

        # 3. 分别计算两条路径下的推荐决策打分 (Score/Logits)
        logits_A = torch.matmul(user_repr_A, items_emb_A.transpose(0, 1)) # [B, Num_Items]
        logits_B = torch.matmul(user_repr_B, items_emb_B.transpose(0, 1)) # [B, Num_Items]

        # 4. 融合前归一化（可选，对齐两路 logits 尺度）
        logits_A = self._normalize_logits(logits_A)
        logits_B = self._normalize_logits(logits_B)

        # 5. 后融合：通过门控加权决策结果
        # SGG 仅在 use_gate=True 时启用：切断 α 对编码器梯度的调制，防止门控塌缩
        # 静态融合（fixed_alpha 或 use_gate=False）时保持标准反向传播
        # 交替训练模式：奇数步按固定 alt_fixed_alpha 融合（默认 0.5）更新编码器
        if self._use_fixed_alpha:
            final_logits = self.alt_fixed_alpha * logits_A + (1 - self.alt_fixed_alpha) * logits_B
        elif self.fixed_alpha is not None:
            final_logits = self.fixed_alpha * logits_A + (1 - self.fixed_alpha) * logits_B
        elif self.use_gate:
            alpha = torch.sigmoid(self.gate_proj(torch.cat([user_repr_A, user_repr_B], dim=-1)))
            final_logits = StopGradientGate.apply(logits_A, logits_B, alpha)
        else:
            final_logits = logits_A + logits_B

        # 6. 计算推荐损失
        # softmax 归一化后 final_logits 已是概率分布：CE 需在 log 域计算
        # （softmax(log p) ≡ p，等价于对融合分布直接做 NLL），否则"双重 softmax"
        # 会把输入压成均匀分布，梯度 ∝ p 趋零，损失卡在 ln(N) 无法学习。
        # （BCE 分支当前实验未使用，保持原行为。）
        if self.config['loss_type'] == 'ce':
            if self.logits_norm == 'softmax':
                rec_loss = self.loss_func(torch.log(final_logits.clamp(min=1e-12)), batch['labels'].view(-1))
            else:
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

        geo_loss_A = self.calculate_geo_loss_A(batch)
        geo_loss_B = self.calculate_geo_loss_B(batch)
        loss = rec_loss + self.lambda_geo * geo_loss_A + self.lambda_geo_B * geo_loss_B

        if not hasattr(self, '_debug_printed'):
            print(f"[DEBUG] lambda_geo: {self.lambda_geo}, lambda_geo_B: {self.lambda_geo_B}, "
                  f"logits_norm: '{self.logits_norm}', loss_type: {self.config['loss_type']}")
            print(f"[DEBUG] geo_loss_A: {geo_loss_A.item():.4f}, geo_loss_B: {geo_loss_B.item():.4f}")
            self._debug_printed = True

        return {
            'loss': loss,
            'rec_loss': rec_loss.detach(),
            'geo_loss_A': geo_loss_A.detach(),
            'geo_loss_B': geo_loss_B.detach()
        }

    def predict(self, batch, n_return_sequences=1):
        # 预测推理阶段
        user_repr_A = self.get_representation_A(batch['item_seqs'], batch['seq_lengths'], batch.get('time_seqs'))
        user_repr_B = self.get_representation_B(batch['item_seqs'], batch['seq_lengths'], batch.get('time_seqs'))

        all_item_ids = torch.arange(self.config['item_num'] + 1, device=user_repr_A.device)
        items_emb_A = self.adapter_A(self.emb_A(all_item_ids))
        items_emb_B = self.adapter_B(self.emb_B(all_item_ids))

        logits_A = torch.matmul(user_repr_A, items_emb_A.transpose(0, 1))
        logits_B = torch.matmul(user_repr_B, items_emb_B.transpose(0, 1))

        # 记录两路 logits 的 batch 均值/方差（归一化前的原始尺度，用于评估后打印尺度对比）
        self._logits_A_means.append(logits_A.mean().item())
        self._logits_B_means.append(logits_B.mean().item())
        self._logits_A_stds.append(logits_A.std().item())
        self._logits_B_stds.append(logits_B.std().item())

        # 融合前归一化（可选，与训练 forward 保持一致）
        logits_A = self._normalize_logits(logits_A)
        logits_B = self._normalize_logits(logits_B)

        # 记录归一化后的尺度（验证两路是否已对齐到同一量级）
        self._logits_A_norm_means.append(logits_A.mean().item())
        self._logits_B_norm_means.append(logits_B.mean().item())
        self._logits_A_norm_stds.append(logits_A.std().item())
        self._logits_B_norm_stds.append(logits_B.std().item())

        # oracle/分歧度分析：收集两路各自 top-k 与标签，供评估后计算动态路由理论上限
        if self._oracle_analysis:
            pool = self.config['select_pool']
            self._oracle_topk_A.append(
                logits_A[:, pool[0]:pool[1]].topk(n_return_sequences, dim=-1).indices.detach().cpu().numpy() + pool[0])
            self._oracle_topk_B.append(
                logits_B[:, pool[0]:pool[1]].topk(n_return_sequences, dim=-1).indices.detach().cpu().numpy() + pool[0])
            self._oracle_labels.append(batch['labels'].detach().cpu().numpy())

        if self._use_fixed_alpha:
            final_logits = self.alt_fixed_alpha * logits_A + (1 - self.alt_fixed_alpha) * logits_B
        elif self.fixed_alpha is not None:
            final_logits = self.fixed_alpha * logits_A + (1 - self.fixed_alpha) * logits_B
        elif self.use_gate:
            alpha = torch.sigmoid(self.gate_proj(torch.cat([user_repr_A, user_repr_B], dim=-1)))
            # 记录逐样本 alpha（每个用户一个值），用于评估后判断门控是否真正 per-user 动态
            self._alpha_samples.append(alpha.detach().float().cpu().numpy().reshape(-1))
            final_logits = StopGradientGate.apply(logits_A, logits_B, alpha)
        else:
            final_logits = logits_A + logits_B

        # 截取召回池候选
        scores = final_logits[:, self.config['select_pool'][0]: self.config['select_pool'][1]]
        preds = scores.topk(n_return_sequences, dim=-1).indices + self.config['select_pool'][0]
        return preds

    def get_alpha_stats(self):
        """返回评估阶段逐样本 alpha 的统计信息 (mean, std, min, max, num_samples)；未启用门控或无数据时返回 None"""
        if not self.use_gate or len(self._alpha_samples) == 0:
            return None
        arr = np.concatenate(self._alpha_samples)
        return float(arr.mean()), float(arr.std()), float(arr.min()), float(arr.max()), int(arr.size)

    def get_logits_stats(self):
        """返回评估阶段两路 logits 的尺度统计；无数据时返回 None。

        返回: (mean_A, mean_B, std_A, std_B, ratio, n_batches,
              norm_mean_A, norm_mean_B, norm_std_A, norm_std_B)
        - 前 5 项为归一化前的原始尺度（解释门控权重与真实贡献的差异）
        - 后 4 项为归一化后的尺度（验证两路是否已对齐到同一量级；未开启归一化时与原始一致）
        """
        if len(self._logits_A_means) == 0 or len(self._logits_B_means) == 0:
            return None
        mean_A = float(np.mean(self._logits_A_means))
        mean_B = float(np.mean(self._logits_B_means))
        std_A = float(np.mean(self._logits_A_stds))
        std_B = float(np.mean(self._logits_B_stds))
        n = min(len(self._logits_A_means), len(self._logits_B_means))
        if self._logits_A_norm_means and self._logits_B_norm_means:
            norm_mean_A = float(np.mean(self._logits_A_norm_means))
            norm_mean_B = float(np.mean(self._logits_B_norm_means))
            norm_std_A = float(np.mean(self._logits_A_norm_stds))
            norm_std_B = float(np.mean(self._logits_B_norm_stds))
        else:
            norm_mean_A = norm_mean_B = norm_std_A = norm_std_B = None
        return (mean_A, mean_B, std_A, std_B,
                (mean_A / mean_B if mean_B != 0 else float('inf')), n,
                norm_mean_A, norm_mean_B, norm_std_A, norm_std_B)

    def reset_oracle_stats(self):
        """清空 oracle 缓存，使统计只覆盖本次评估。
        调用方在 test 评估前调用，实现 test-only 口径（避免 val+test 累积稀释）。"""
        self._oracle_topk_A = []
        self._oracle_topk_B = []
        self._oracle_labels = []

    def get_oracle_stats(self):
        """返回 oracle/分歧度分析结果；未开启分析或无数据时返回 None。

        返回: (k, avg_jaccard, avg_divergence, recall_A, recall_B, recall_oracle,
              only_A, only_B, both, none, num_users)
        - recall_oracle: 至少一路把正样本排进 top-k 的比例（动态路由的理论上限）
        - only_A/only_B: 只有一路命中正样本的用户占比（= 动态路由的潜在收益空间）
        - jaccard: 两路 top-k 的平均重叠率，divergence = 1 - jaccard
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
