"""
LateFusionSASRec: SASRec with decision-level late fusion of two branches (CSFT + text-3-small).

Fusion design:
  1. No SGG (StopGradientGate): gate fusion does not stop gradients; encoder gradients are
     modulated by alpha as usual.
  2. Gate fusion formula: final = alpha * logits_A + logits_B
        - alpha = sigmoid(gate_proj(concat(user_repr_A, user_repr_B))) in (0, 1)
        - branch B (text-3-small) always participates fully; alpha only modulates the
          contribution of branch A (CSFT);
        - the result ranges between logits_B (alpha->0) and logits_A + logits_B (alpha->1).
  3. No TIE (TimeEncoding / timestamps_to_rel_dmh / use_time_encoding) logic.
  4. No two-stage alternating training (use_alternating / freeze_encoder / freeze_gate, etc.).
  5. No intent clustering (num_intents/lambda_intent are no longer read from config).

Model structure:
  - two frozen pretrained embeddings (emb_A/emb_B) -> separate adapters -> shared TransformerEncoder_v2
  - separate positional encodings pos_emb_A/B; decision-level gate_proj (toggle: config fusion_gate)
  - iso isotropy regularization (lambda_iso / lambda_iso_B, disabled by default with 0)
  - evaluation diagnostics: get_alpha_stats / get_logits_stats / get_oracle_stats

Fusion stage switch (config, for the "early fusion vs late fusion" comparison):
  - fusion_stage: 'late' (default) = current behavior: each branch is encoded into its own
                  sequence representation, then fused at decision level
                  'early'      = early fusion: merge the two item representations into a single
                                 branch before the encoder, run shared_encoder once, and score the
                                 (fused) item table with the single-branch representation
  - early_fusion_mode (only effective when fusion_stage='early'):
                  'add' (default) = A_i + B_i (equal-weight sum, matching DualEmbedding2 sum mode)
                  'gate'       = g_i * A_i + (1 - g_i) * B_i, g_i is a per-item (per-position) sigmoid gate
      Note: on the command line only 'add' / 'gate' are allowed: do not write 'sum', because
      utils.parse_command_line_args evals the string and 'sum' resolves to the builtin, silently failing.
  - early_fusion_weight (optional, only effective when fusion_stage='early'): when given, use static
                  weighting w * A_i + B_i (w is the branch-A weight in [0,1]; None means the
                  equal-weight sum A_i + B_i); early_fusion_mode is then ignored (a notice is printed).
                  Isomorphic to late fixed_alpha: only branch A is weighted, branch B is unscaled.
  Under early fusion fixed_alpha / fusion_gate have no effect (an explicit notice is printed).

Execution (for reference only; rely on your own evaluation script):
  # late fusion (current)
  python repeated_evaluate_with_seqrec.py --model=LateFusionSASRec \
      --dataset=Games_5core \
      --embedding=./item_info/Games_5core/<CSFT>_title_item_embs.npy \
      --embedding2=./output/Video_Games/text_3_small_embs.npy \
      --fusion_gate=true --fusion_gate_init=0 --adapter_dims="[512,-1]" \
      --exp_seeds="2024,2025,2026,2027,2028"

  # early fusion comparison (fuse before the encoder, single-branch scoring)
  python repeated_evaluate_with_seqrec.py --model=LateFusionSASRec \
      --dataset=Games_5core \
      --embedding=./item_info/Games_5core/<CSFT>_title_item_embs.npy \
      --embedding2=./output/Video_Games/text_3_small_embs.npy \
      --fusion_stage=early --early_fusion_mode=gate --adapter_dims="[512,-1]" \
      --exp_seeds="2024,2025,2026,2027,2028"
"""

import torch
import torch.nn as nn
import numpy as np

from seqrec.base import AbstractModel
from seqrec.modules import TransformerEncoder_v2, get_attention_mask, gather_indexes
from ..Embedding2 import GeometryAwareLinearAdapter


class LateFusionSASRec(AbstractModel):
    def __init__(self, config: dict, pretrained_item_embeddings=None):
        super(LateFusionSASRec, self).__init__(config=config)
        self.config = config

        # Fusion-related config
        self.use_gate = config.get('fusion_gate', False)
        self.init_gate_bias = config.get('fusion_gate_init', 0.0)
        # Static gate (for diagnostics): given fixed_alpha in [0,1], final = fixed_alpha*A + B;
        # None means use the learnable dynamic gate (if fusion_gate=True) or plain summation (fusion_gate=False)
        self.fixed_alpha = config.get('fixed_alpha', None)

        # Fusion stage: 'late' (default, decision-level late fusion) / 'early' (early fusion before the encoder)
        self.fusion_stage = str(config.get('fusion_stage', 'late')).lower()
        if self.fusion_stage not in ('late', 'early'):
            raise ValueError(f"Unsupported fusion_stage: {self.fusion_stage!r}, choose 'late' / 'early'")
        # Early fusion mode: 'add' = sum of both branches; 'gate' = per-item (per-position) sigmoid gate
        self.early_fusion_mode = str(config.get('early_fusion_mode', 'add')).lower()
        # Static weight for early fusion: when w is given use w*A+(1-w)*B (takes precedence over early_fusion_mode); None means equal-weight sum
        self.early_fusion_weight = config.get('early_fusion_weight', None)
        if self.fusion_stage == 'early':
            if self.early_fusion_mode not in ('add', 'gate'):
                raise ValueError(
                    f"Unsupported early_fusion_mode: {self.early_fusion_mode!r}, choose 'add' / 'gate'"
                    f"(do not use 'sum': the command-line string is eval'ed into the builtin)")
            if self.early_fusion_weight is not None:
                self.early_fusion_weight = float(self.early_fusion_weight)
                if not 0.0 <= self.early_fusion_weight <= 1.0:
                    raise ValueError(
                        f"early_fusion_weight must be within [0, 1], got {self.early_fusion_weight}")
                if self.early_fusion_mode == 'gate':
                    print("[EarlyFusion] early_fusion_weight is given, early_fusion_mode='gate' is ignored (using static convex combination)")
            ignored = [name for name, enabled in
                       (('fixed_alpha', self.fixed_alpha is not None), ('fusion_gate', self.use_gate)) if enabled]
            if ignored:
                print(f"[EarlyFusion] fusion_stage='early', the following args have no effect under early fusion: {', '.join(ignored)}")

        # iso isotropy regularization config (disabled by default)
        self.lambda_iso = config.get("lambda_iso", 0.0)
        self.lambda_iso_B = config.get("lambda_iso_B", 0.0)
        self.iso_reg_sample_size = config.get("iso_reg_sample_size", 0)

        # Confirm the input is dual-branch embeddings: (embs_A, embs_B) i.e. (CSFT, text-3-small)
        assert isinstance(pretrained_item_embeddings, (list, tuple)) and len(pretrained_item_embeddings) == 2, \
            "LateFusionSASRec requires exactly two pretrained embedding sets: (CSFT, text-3-small)"
        embs_A, embs_B = pretrained_item_embeddings
        assert embs_A.shape[0] == config['item_num'] + 1, f"Embedding A shape mismatch, expected {config['item_num'] + 1}, got {embs_A.shape[0]}"
        assert embs_B.shape[0] == config['item_num'] + 1, f"Embedding B shape mismatch, expected {config['item_num'] + 1}, got {embs_B.shape[0]}"

        # 1. Freeze the two pretrained text Embeddings
        self.emb_A = nn.Embedding.from_pretrained(embs_A, padding_idx=0)
        self.emb_A.weight.requires_grad = False
        self.emb_B = nn.Embedding.from_pretrained(embs_B, padding_idx=0)
        self.emb_B.weight.requires_grad = False

        # 2. Separate input adapters mapping to the shared hidden dimension
        self.adapter_A = self._build_adapter(embs_A.shape[-1])
        self.adapter_B = self._build_adapter(embs_B.shape[-1])

        # 3. Separate positional encodings + dropout
        self.pos_emb_A = nn.Embedding(config['max_seq_length'], config['hidden_size'])
        self.pos_emb_B = nn.Embedding(config['max_seq_length'], config['hidden_size'])
        self.emb_dropout = nn.Dropout(config['dropout'])

        # 4. Shared Transformer encoder (sequence modeling layers are shared; adapter/pos_emb stay separate)
        self.shared_encoder = TransformerEncoder_v2(config)

        # 5. Decision-level dynamic gate (based on the final representation of both sequences)
        if self.use_gate:
            self.gate_proj = nn.Linear(config['hidden_size'] * 2, 1)
            nn.init.xavier_uniform_(self.gate_proj.weight)
            if self.init_gate_bias is not None:
                nn.init.constant_(self.gate_proj.bias, self.init_gate_bias)
            else:
                nn.init.zeros_(self.gate_proj.bias)

        # 5b. Item-level gate for early fusion (fusion happens before the encoder, so the gate is computed per item/position)
        if self.fusion_stage == 'early' and self.early_fusion_mode == 'gate' and self.early_fusion_weight is None:
            self.early_gate_proj = nn.Linear(config['hidden_size'] * 2, 1)
            nn.init.xavier_uniform_(self.early_gate_proj.weight)
            if self.init_gate_bias is not None:
                nn.init.constant_(self.early_gate_proj.bias, self.init_gate_bias)
            else:
                nn.init.zeros_(self.early_gate_proj.bias)

        # 6. Loss function
        if config['loss_type'] == 'ce':
            self.loss_func = nn.CrossEntropyLoss()
        elif config['loss_type'] == 'bce':
            self.loss_func = nn.BCEWithLogitsLoss()
        else:
            raise ValueError(f"Unsupported loss_type: {config['loss_type']}")

        # 7. Evaluation statistics cache (collected during prediction, printed after evaluation)
        self._alpha_samples = []
        self._early_alpha_samples = []   # per-item/per-position alpha of the early-fusion gate
        self._logits_A_means = []
        self._logits_B_means = []
        self._logits_A_stds = []
        self._logits_B_stds = []
        # oracle/disagreement analysis
        self._oracle_analysis = str(config.get('oracle_analysis', False)).lower() in ('true', '1', 'yes')
        self._oracle_topk_A = []
        self._oracle_topk_B = []
        self._oracle_labels = []

    def _build_adapter(self, input_dim):
        """Build an adapter from the adapter_dims config (-1 at the end; a single -1 uses GeometryAwareLinearAdapter)"""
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
        """Path A: CSFT sequence feature extraction"""
        inputs_emb = self.adapter_A(self.emb_A(item_seqs))
        inputs_emb += self.pos_emb_A(torch.arange(self.config['max_seq_length']).to(inputs_emb.device))
        seq = self.emb_dropout(inputs_emb)

        mask = torch.ne(item_seqs, 0).float().to(inputs_emb.device)
        attention_mask = get_attention_mask(mask, bidirectional=False)
        seq = self.shared_encoder(seq, attention_mask=attention_mask)
        seq_out = seq[-1]
        return gather_indexes(seq_out, seq_lengths - 1)  # [B, H]

    def get_representation_B(self, item_seqs, seq_lengths):
        """Path B: text-3-small sequence feature extraction"""
        inputs_emb = self.adapter_B(self.emb_B(item_seqs))
        inputs_emb += self.pos_emb_B(torch.arange(self.config['max_seq_length']).to(inputs_emb.device))
        seq = self.emb_dropout(inputs_emb)

        mask = torch.ne(item_seqs, 0).float().to(inputs_emb.device)
        attention_mask = get_attention_mask(mask, bidirectional=False)
        seq = self.shared_encoder(seq, attention_mask=attention_mask)
        seq_out = seq[-1]
        return gather_indexes(seq_out, seq_lengths - 1)  # [B, H]

    def get_all_embeddings(self, device=None, which="sum"):
        """Export the full item embedding table [item_num+1, hidden] for similarity statistics / t-SNE visualization.

        --save_final_embs of repeated_evaluate_with_seqrec.py calls this method.
        which selects which branch to export (late decision-level fusion has no single fused representation):
          "sum" (default): adapter_A(emb_A) + adapter_B(emb_B), the element-wise sum of both branches as a proxy
          "A"            : adapter_A(emb_A) only, the CSFT branch
          "B"            : adapter_B(emb_B) only, the text-3-small branch
        Row 0 is the padding placeholder row (emb has padding_idx=0).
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
        """Early fusion: combine the two item representations into a single branch before the encoder (done per item/position).

        - early_fusion_weight given as w : w * A_i + B_i (static weighting, B is unweighted, isomorphic to late fixed_alpha)
        - 'add'                          : A_i + B_i
        - 'gate'                         : g_i * A_i + (1 - g_i) * B_i, g_i = sigmoid(early_gate_proj([A_i, B_i]))
        The output dimension matches a single branch [*, H], so it can feed shared_encoder directly or be scored against user representations.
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
        """Early fusion path: fuse item representations first (single branch), then pass through shared_encoder (positional encoding reuses pos_emb_A)"""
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

    def _sample_iso_items(self, batch):
        item_seq = batch['item_seqs'].reshape(-1)
        labels = batch['labels'].reshape(-1)
        iso_items = torch.cat([item_seq, labels], dim=0)
        iso_items = iso_items[iso_items > 0]
        if iso_items.numel() == 0:
            return iso_items
        iso_items = torch.unique(iso_items)
        if self.iso_reg_sample_size and iso_items.numel() > self.iso_reg_sample_size:
            perm = torch.randperm(iso_items.numel(), device=iso_items.device)[:self.iso_reg_sample_size]
            iso_items = iso_items[perm]
        return iso_items

    def calculate_iso_loss_A(self, batch):
        if self.lambda_iso <= 0.0:
            return batch['item_seqs'].new_tensor(0.0, dtype=torch.float32)
        iso_items = self._sample_iso_items(batch)
        if iso_items.numel() <= 1:
            return batch['item_seqs'].new_tensor(0.0, dtype=torch.float32)
        iso_embs = self.adapter_A(self.emb_A(iso_items))
        return self._compute_iso_loss(iso_embs)

    def calculate_iso_loss_B(self, batch):
        if self.lambda_iso_B <= 0.0:
            return batch['item_seqs'].new_tensor(0.0, dtype=torch.float32)
        iso_items = self._sample_iso_items(batch)
        if iso_items.numel() <= 1:
            return batch['item_seqs'].new_tensor(0.0, dtype=torch.float32)
        iso_embs = self.adapter_B(self.emb_B(iso_items))
        return self._compute_iso_loss(iso_embs)

    def _compute_iso_loss(self, x):
        """Isotropy regularization: || cov(x) - I ||^2_F"""
        if x.dim() == 3:
            x = x.reshape(-1, x.size(-1))
        if x.size(0) <= 1:
            return x.new_tensor(0.0)
        x = x - x.mean(dim=0, keepdim=True)
        cov = x.transpose(0, 1) @ x / max(x.size(0), 1)
        identity = torch.eye(cov.size(0), device=cov.device, dtype=cov.dtype)
        return torch.sum((cov - identity) ** 2)

    def _fuse(self, logits_A, logits_B, user_repr_A, user_repr_B):
        """Fusion rules:
        - fixed_alpha given: final = fixed_alpha * logits_A + logits_B (static modulation of A)
        - fusion_gate=True: final = alpha * logits_A + logits_B, where alpha is the dynamic sigmoid gate
        - otherwise: final = logits_A + logits_B (equal-weight sum)
        No SGG.
        """
        if self.fixed_alpha is not None:
            return self.fixed_alpha * logits_A + logits_B
        if self.use_gate:
            alpha = torch.sigmoid(self.gate_proj(torch.cat([user_repr_A, user_repr_B], dim=-1)))  # [B, 1]
            # Record per-sample alpha (one value per user)
            self._alpha_samples.append(alpha.detach().float().cpu().numpy().reshape(-1))
            return alpha * logits_A + logits_B
        return logits_A + logits_B

    def forward(self, batch):
        if self.fusion_stage == 'early':
            # Early fusion: combine into a single representation before the encoder, score with the single branch (no late fusion)
            user_repr = self.get_representation_early(batch['item_seqs'], batch['seq_lengths'])  # [B, H]
            all_item_ids = torch.arange(self.config['item_num'] + 1, device=user_repr.device)
            items_emb = self._fuse_item_repr(all_item_ids)  # [N, H]
            final_logits = torch.matmul(user_repr, items_emb.transpose(0, 1))  # [B, N]
        else:
            # 1. User sequence representations of the two paths
            user_repr_A = self.get_representation_A(batch['item_seqs'], batch['seq_lengths'])  # [B, H]
            user_repr_B = self.get_representation_B(batch['item_seqs'], batch['seq_lengths'])  # [B, H]

            # 2. Target representations of all items under the two paths
            all_item_ids = torch.arange(self.config['item_num'] + 1, device=user_repr_A.device)
            items_emb_A = self.adapter_A(self.emb_A(all_item_ids))  # [N, H]
            items_emb_B = self.adapter_B(self.emb_B(all_item_ids))  # [N, H]

            # 3. Scores of the two paths
            logits_A = torch.matmul(user_repr_A, items_emb_A.transpose(0, 1))  # [B, N]
            logits_B = torch.matmul(user_repr_B, items_emb_B.transpose(0, 1))  # [B, N]

            # 4. Fusion (raw logits, no normalization; no SGG)
            final_logits = self._fuse(logits_A, logits_B, user_repr_A, user_repr_B)

        # 5. Recommendation loss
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

        iso_loss_A = self.calculate_iso_loss_A(batch)
        iso_loss_B = self.calculate_iso_loss_B(batch)
        loss = rec_loss + self.lambda_iso * iso_loss_A + self.lambda_iso_B * iso_loss_B

        return {
            'loss': loss,
            'rec_loss': rec_loss.detach(),
            'iso_loss_A': iso_loss_A.detach(),
            'iso_loss_B': iso_loss_B.detach(),
        }

    def predict(self, batch, n_return_sequences=1, mask_history=False):
        """Predict top-k items.

        mask_history: whether to mask items already present in the user's input history from the candidates (set to -inf).
                       Default False (consistent with the main sequence-recommendation protocol, repeated consumption may be hit).
                       This is a protocol variant used only for ablation/diagnostics, effective only when explicitly enabled.
        """
        if self.fusion_stage == 'early':
            # Early fusion: single-branch representation scored with the fused item table (no two-branch logits, so scale/oracle stats are skipped)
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

            # Record the batch mean/std of both logit branches (raw scale)
            self._logits_A_means.append(logits_A.mean().item())
            self._logits_B_means.append(logits_B.mean().item())
            self._logits_A_stds.append(logits_A.std().item())
            self._logits_B_stds.append(logits_B.std().item())

            # oracle/disagreement analysis (based on the raw two-branch logits)
            if self._oracle_analysis:
                pool = self.config['select_pool']
                self._oracle_topk_A.append(
                    logits_A[:, pool[0]:pool[1]].topk(n_return_sequences, dim=-1).indices.detach().cpu().numpy() + pool[0])
                self._oracle_topk_B.append(
                    logits_B[:, pool[0]:pool[1]].topk(n_return_sequences, dim=-1).indices.detach().cpu().numpy() + pool[0])
                self._oracle_labels.append(batch['labels'].detach().cpu().numpy())

            # Take top-k after fusion (no fixed alpha at prediction time; the dynamic gate behaves as in forward)
            final_logits = self._fuse(logits_A, logits_B, user_repr_A, user_repr_B)

        scores = final_logits[:, self.config['select_pool'][0]: self.config['select_pool'][1]]
        if mask_history:
            # Protocol variant: mask items already present in the user input history (disabled by default, main table protocol unaffected)
            pool_start, pool_end = self.config['select_pool']
            hist = batch['item_seqs']                                    # [B, L], 0 is padding
            valid = (hist >= pool_start) & (hist < pool_end)             # history items falling inside the candidate pool
            banned = torch.zeros_like(scores, dtype=torch.bool)
            if valid.any():
                rows = torch.arange(scores.size(0), device=scores.device).unsqueeze(1).expand_as(hist)
                banned[rows[valid], hist[valid] - pool_start] = True
            scores = scores.masked_fill(banned, float('-inf'))
        preds = scores.topk(n_return_sequences, dim=-1).indices + self.config['select_pool'][0]
        return preds

    def get_alpha_stats(self):
        """Return the per-sample alpha statistics of the evaluation stage (mean, std, min, max, n); None if the gate is disabled or no data"""
        if not self.use_gate or len(self._alpha_samples) == 0:
            return None
        arr = np.concatenate(self._alpha_samples)
        return float(arr.mean()), float(arr.std()), float(arr.min()), float(arr.max()), int(arr.size)

    def get_early_alpha_stats(self):
        """Return the per-item/per-position alpha statistics of the early-fusion gate (mean, std, min, max, n); None if not enabled or no data.

        Difference from get_alpha_stats: here there is one alpha per item/position (early fusion),
        whereas get_alpha_stats has one alpha per user (late decision-level fusion).
        """
        if self.fusion_stage != 'early' or self.early_fusion_mode != 'gate' or len(self._early_alpha_samples) == 0:
            return None
        arr = np.concatenate(self._early_alpha_samples)
        return float(arr.mean()), float(arr.std()), float(arr.min()), float(arr.max()), int(arr.size)

    def get_logits_stats(self):
        """Return the scale statistics of both logit branches at the evaluation stage; None if no data.

        Returns: (mean_A, mean_B, std_A, std_B, ratio, n_batches)
        """
        if len(self._logits_A_means) == 0 or len(self._logits_B_means) == 0:
            return None
        mean_A = float(np.mean(self._logits_A_means))
        mean_B = float(np.mean(self._logits_B_means))
        std_A = float(np.mean(self._logits_A_stds))
        std_B = float(np.mean(self._logits_B_stds))
        n = min(len(self._logits_A_means), len(self._logits_B_means))
        return (mean_A, mean_B, std_A, std_B,
                (mean_A / mean_B if mean_B != 0 else float('inf')), n)

    def reset_oracle_stats(self):
        """Clear the oracle cache so that statistics only cover the current evaluation (the caller invokes it before test)"""
        self._oracle_topk_A = []
        self._oracle_topk_B = []
        self._oracle_labels = []

    def get_oracle_stats(self):
        """Return the oracle/disagreement analysis result; None if not enabled or no data.

        Returns: (k, avg_jaccard, avg_divergence, recall_A, recall_B, recall_oracle,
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
