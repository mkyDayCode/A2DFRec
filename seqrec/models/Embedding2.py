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

    def isotropy_loss(self, x, eps=1e-6):
        """Isotropy regularization: ||cov(x) - I||_F^2"""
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
    Two independent projections then sum: suited for the two unrelated embeddings
    CSFT and text-3-small. Each branch has its own adapter.

    Supports two fusion modes:
      - sum (default): adapter_A(emb_A) + adapter_B(emb_B)
      - gate:          alpha * adapter_A(emb_A) + (1-alpha) * adapter_B(emb_B), where alpha is a
                       per-item learned gate weight
    """
    def __init__(self, adapter1, embedding1, adapter2, embedding2, use_gate=False, hidden_size=None,
                 init_gate_bias=None):
        """
        Args:
            init_gate_bias: logit value of the initial gate bias. sigmoid(init_gate_bias) = initial CSFT weight,
                           e.g. init_gate_bias=1.39 -> sigmoid~0.8, i.e. CSFT starts at 80%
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
            assert hidden_size is not None, "gate mode requires hidden_size"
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
