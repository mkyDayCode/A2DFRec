import torch
from torch import nn
from dataclasses import dataclass

@dataclass
class Weight:
    data: None


class GeometryAwareLinearAdapter(nn.Module):
    def __init__(self, input_dim, output_dim, bias=True):
        super().__init__()
        self.proj = nn.Linear(input_dim, output_dim, bias=bias)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        return self.proj(x)

    def geometry_loss(self, x, eps=1e-6):
        if x.dim() == 3:
            x = x.reshape(-1, x.size(-1))

        if x.size(0) <= 1:
            return x.new_tensor(0.0)

        x = x - x.mean(dim=0, keepdim=True)
        cov = x.transpose(0, 1) @ x / max(x.size(0), 1)
        identity = torch.eye(cov.size(0), device=cov.device, dtype=cov.dtype)
        return torch.sum((cov - identity) ** 2) + eps * 0.0


class Embedding2(nn.Module):
    def __init__(self, adapter, embedding):
        super().__init__()
        self.embedding = embedding
        self.adapter = adapter

    def forward(self, indices):
        return self.adapter(self.embedding(indices))

    @property
    def weight(self):
        return Weight(self.adapter(self.embedding.weight.data))
        # return Weight(10)


class DualEmbedding2(nn.Module):
    """
    双路独立投影再相加：适用于 CSFT + RoBERTa 两种无关联的 embedding。
    每路各自有一个 adapter。

    支持两种融合模式：
      - sum（默认）: adapter_A(emb_A) + adapter_B(emb_B)
      - gate:      α * adapter_A(emb_A) + (1-α) * adapter_B(emb_B)，α 为每个 item 学习到的门控权重
    """
    def __init__(self, adapter1, embedding1, adapter2, embedding2, use_gate=False, hidden_size=None,
                 init_gate_bias=None):
        """
        Args:
            init_gate_bias: 初始 gate bias 的 logit 值。sigmoid(init_gate_bias) = CSFT 初始权重
                           例如 init_gate_bias=1.39 → sigmoid≈0.8，即 CSFT 初始占 80%
        """
        super().__init__()
        self.adapter1 = adapter1
        self.embedding1 = embedding1
        self.adapter2 = adapter2
        self.embedding2 = embedding2
        self.use_gate = use_gate
        self._printed_gate_stats_forward = False
        self._printed_gate_stats_weight = False
        if use_gate:
            assert hidden_size is not None, "门控模式需要指定 hidden_size"
            self.gate_proj = nn.Linear(hidden_size * 2, 1)
            nn.init.xavier_uniform_(self.gate_proj.weight)
            if init_gate_bias is not None:
                nn.init.constant_(self.gate_proj.bias, init_gate_bias)
            else:
                nn.init.zeros_(self.gate_proj.bias)

    def forward(self, indices):
        a = self.adapter1(self.embedding1(indices))
        b = self.adapter2(self.embedding2(indices))
        if self.use_gate:
            gate = torch.sigmoid(self.gate_proj(torch.cat([a, b], dim=-1)))
            if not self._printed_gate_stats_forward:
                print("[DualEmbedding2.forward]", gate.shape, gate.mean().item(), gate.std().item(), gate.min().item(), gate.max().item())
                self._printed_gate_stats_forward = True
            return gate * a + (1 - gate) * b
        else:
            return a + b

    @property
    def weight(self):
        w1 = self.adapter1(self.embedding1.weight.data)
        w2 = self.adapter2(self.embedding2.weight.data)
        if self.use_gate:
            gate = torch.sigmoid(self.gate_proj(torch.cat([w1, w2], dim=-1)))
            if not self._printed_gate_stats_weight:
                print("[DualEmbedding2.weight]", gate.shape, gate.mean().item(), gate.std().item(), gate.min().item(), gate.max().item())
                self._printed_gate_stats_weight = True
            return Weight(gate * w1 + (1 - gate) * w2)
        else:
            return Weight(w1 + w2)

if __name__ == "__main__":
    print(Embedding2(None, None).weight.data)
