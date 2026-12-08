"""Modded DDiT backbone + Muon v2 optimizer for speedrun-dlm.

Supports:
  - Phase 1a baseline modded DDiT (12x64, full RoPE, QK-Norm, ReLU^2, U-Net skips, value/x0 residuals)
  - Phase 1b Exp 1: Static-shape gather + 4-chunk CE (zero nonzero() sync, unlocks --fp8_lm_head)
  - Phase 1b Exp 2: Muon v2 (Split-QKV NS, 4-step Polar Express, Cautious WD, momentum cooldown)
  - Phase 1b Exp 3: Arch v2 (6x128 heads, Half-RoPE, learnable per-head QK scale, per-head sigmoid
    attn_gate, Bidirectional SmearGate into x0, mid-layer backout; all gates/scales in AdamW)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


VOCAB_SIZE_GPT2 = 50257
VOCAB_SIZE_PADDED = 50304  # next multiple of 128 for Hopper/Blackwell Tensor Cores


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


@dataclass
class ModdedDLMConfig:
    block_size: int = 1024
    vocab_size: int = VOCAB_SIZE_GPT2
    padded_vocab_size: int = VOCAB_SIZE_PADDED
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    use_qk_norm: bool = True
    use_relu_sq: bool = True
    use_unet_skip: bool = True
    use_value_residual: bool = True
    use_x0_residual: bool = True
    logit_softcap: float = 0.0
    rope_base: float = 10000.0
    # Phase 1b Exp 3 (Arch v2) toggles
    half_rope: bool = False
    use_qk_scale: bool = False
    use_attn_gate: bool = False
    use_smear_gate: bool = False
    use_backout: bool = False
    # Phase 1b Exp 4: Factorized low-rank gated value embeddings (layers 0,1,2,9,10,11)
    value_embed_rank: int = 0
    # Phase 1c: FlexAttention EOT document masking (training only; eval uses standard SDPA)
    use_doc_mask: bool = False


class RotaryCache(nn.Module):
    """Precomputed RoPE cos/sin tables cached on device (supports full or half-RoPE)."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0, half_rope: bool = False):
        super().__init__()
        self.rot_dim = head_dim // 2 if half_rope else head_dim
        assert self.rot_dim % 2 == 0
        inv_freq = 1.0 / (base ** (torch.arange(0, self.rot_dim, 2, dtype=torch.float32) / self.rot_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # [L, rot_dim/2]
        cos = freqs.cos()[None, None, :, :]  # [1, 1, L, rot_dim/2]
        sin = freqs.sin()[None, None, :, :]  # [1, 1, L, rot_dim/2]
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, L, D]
        seq_len = x.size(-2)
        r = self.rot_dim
        half = r // 2
        cos = self.cos[:, :, :seq_len, :].to(dtype=x.dtype)
        sin = self.sin[:, :, :seq_len, :].to(dtype=x.dtype)
        x_rot = x[..., :r]
        x1 = x_rot[..., :half]
        x2 = x_rot[..., half:]
        rotated = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        if r == x.size(-1):
            return rotated
        return torch.cat((rotated, x[..., r:]), dim=-1)


class ModdedSelfAttention(nn.Module):
    def __init__(self, config: ModdedDLMConfig, is_first_layer: bool = False, use_value_embed: bool = False):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.use_qk_norm = config.use_qk_norm
        self.use_value_residual = config.use_value_residual and (not is_first_layer)
        self.use_qk_scale = config.use_qk_scale
        self.use_attn_gate = config.use_attn_gate

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        nn.init.zeros_(self.c_proj.weight)
        if self.use_value_residual:
            self.v_lambda = nn.Parameter(torch.tensor(0.5))
        if self.use_qk_scale:
            # Init slightly sharper than 1/sqrt(head_dim) so QK-Norm doesn't flatten [MASK] attention
            self.qk_scale = nn.Parameter(torch.full((1, config.n_head, 1, 1), 1.35))
        if self.use_attn_gate:
            self.attn_gate = nn.Linear(config.n_embd, config.n_head, bias=True)
            nn.init.zeros_(self.attn_gate.weight)
            nn.init.constant_(self.attn_gate.bias, 1.0)  # sigmoid(1.0) ~ 0.73 initial pass-through
        if use_value_embed and config.value_embed_rank > 0:
            self.ve_proj = nn.Linear(config.value_embed_rank, config.n_embd, bias=False)
            nn.init.normal_(self.ve_proj.weight, mean=0.0, std=0.02)
            self.ve_gate = nn.Linear(32, config.n_head, bias=False)
            nn.init.zeros_(self.ve_gate.weight)
        else:
            self.ve_proj = None
            self.ve_gate = None

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryCache,
        v0: torch.Tensor | None,
        ve_tok: torch.Tensor | None = None,
        block_mask=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, channels = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        q = q.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        if self.use_qk_norm:
            q = rms_norm(q)
            k = rms_norm(k)
        if self.use_qk_scale:
            q = q * self.qk_scale.to(dtype=q.dtype)
        q = rope.apply(q)
        k = rope.apply(k)

        if v0 is None:
            v0 = v
        elif self.use_value_residual:
            lam = self.v_lambda.to(dtype=v.dtype)
            v = (1.0 - lam) * v + lam * v0

        if self.ve_proj is not None and ve_tok is not None:
            ve = self.ve_proj(ve_tok).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
            ve_g = (2.0 * torch.sigmoid(self.ve_gate(x[..., :32]))).transpose(1, 2).unsqueeze(-1).to(dtype=v.dtype)
            v = v + ve_g * ve

        if block_mask is not None:
            from torch.nn.attention.flex_attention import flex_attention
            y = flex_attention(q, k, v, block_mask=block_mask)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        if self.use_attn_gate:
            # Per-head sigmoid output gate [B, L, H] -> [B, H, L, 1]
            gate = torch.sigmoid(self.attn_gate(x)).transpose(1, 2).unsqueeze(-1).to(dtype=y.dtype)
            y = y * gate
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, channels)
        return self.c_proj(y), v0


class ModdedMLP(nn.Module):
    def __init__(self, config: ModdedDLMConfig):
        super().__init__()
        self.use_relu_sq = config.use_relu_sq
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        nn.init.zeros_(self.c_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c_fc(x)
        if self.use_relu_sq:
            h = F.relu(h).square()
        else:
            h = F.gelu(h, approximate="tanh")
        return self.c_proj(h)


class ModdedBlock(nn.Module):
    def __init__(self, config: ModdedDLMConfig, is_first_layer: bool = False, use_value_embed: bool = False):
        super().__init__()
        self.attn = ModdedSelfAttention(config, is_first_layer=is_first_layer, use_value_embed=use_value_embed)
        self.mlp = ModdedMLP(config)
        self.use_x0_residual = config.use_x0_residual
        if self.use_x0_residual:
            self.resid_lambda = nn.Parameter(torch.tensor(1.0))
            self.x0_lambda = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        x: torch.Tensor,
        x0: torch.Tensor,
        rope: RotaryCache,
        v0: torch.Tensor | None,
        ve_tok: torch.Tensor | None = None,
        block_mask=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_x0_residual:
            x = self.resid_lambda.to(dtype=x.dtype) * x + self.x0_lambda.to(dtype=x.dtype) * x0
        attn_out, v0 = self.attn(rms_norm(x), rope, v0, ve_tok=ve_tok, block_mask=block_mask)
        x = x + attn_out
        x = x + self.mlp(rms_norm(x))
        return x, v0


class ModdedDiffusionTransformer(nn.Module):
    """Non-causal DDiT upgraded with modded-nanogpt + DLM-native techniques."""

    def __init__(self, config: ModdedDLMConfig):
        super().__init__()
        self.config = config
        self.mask_token_id = config.vocab_size
        self.n_encoder = config.n_layer // 2
        self.n_decoder = config.n_layer - self.n_encoder

        self.wte = nn.Embedding(config.padded_vocab_size, config.n_embd)
        nn.init.normal_(self.wte.weight, mean=0.0, std=0.02)

        if config.value_embed_rank > 0:
            self.vte = nn.Embedding(config.padded_vocab_size, config.value_embed_rank)
            nn.init.normal_(self.vte.weight, mean=0.0, std=0.02)
            ve_layers = {0, 1, 2, config.n_layer - 3, config.n_layer - 2, config.n_layer - 1}
        else:
            self.vte = None
            ve_layers = set()

        if config.use_smear_gate:
            self.smear_gate = nn.Linear(config.n_embd, 2, bias=True)
            nn.init.zeros_(self.smear_gate.weight)
            nn.init.constant_(self.smear_gate.bias, -2.0)  # small initial neighbor mix
        else:
            self.smear_gate = None

        self.rope = RotaryCache(
            head_dim=config.n_embd // config.n_head,
            max_seq_len=config.block_size,
            base=config.rope_base,
            half_rope=config.half_rope,
        )
        self.blocks = nn.ModuleList(
            [
                ModdedBlock(config, is_first_layer=(i == 0), use_value_embed=(i in ve_layers))
                for i in range(config.n_layer)
            ]
        )

        if config.use_unet_skip:
            self.skip_weights = nn.Parameter(torch.ones(self.n_encoder))
        else:
            self.skip_weights = None

        if config.use_backout:
            self.backout_lambda = nn.Parameter(torch.tensor(0.0))
        else:
            self.backout_lambda = None

        self.lm_head = nn.Linear(config.n_embd, config.padded_vocab_size, bias=False)
        nn.init.zeros_(self.lm_head.weight)

    def _forward_hidden(self, idx: torch.Tensor, block_mask=None) -> torch.Tensor:
        x = rms_norm(self.wte(idx))
        ve_tok = self.vte(idx) if self.vte is not None else None
        if self.smear_gate is not None:
            # Bidirectional 1-hop gated neighbor mix before setting x0 so [MASK] tokens get local context
            gates = torch.sigmoid(self.smear_gate(x)).to(dtype=x.dtype)  # [B, L, 2]
            g_l = gates[..., 0:1]
            g_r = gates[..., 1:2]
            left_nb = F.pad(x[:, :-1, :], (0, 0, 1, 0))
            right_nb = F.pad(x[:, 1:, :], (0, 0, 0, 1))
            x = x + g_l * left_nb + g_r * right_nb

        x0 = x
        v0: torch.Tensor | None = None
        skip_connections: list[torch.Tensor] = []

        for i in range(self.n_encoder):
            x, v0 = self.blocks[i](x, x0, self.rope, v0, ve_tok=ve_tok, block_mask=block_mask)
            if self.skip_weights is not None:
                skip_connections.append(x)

        x_mid = x
        for i in range(self.n_decoder):
            if self.skip_weights is not None and skip_connections:
                w = self.skip_weights[i].to(dtype=x.dtype)
                x = x + w * skip_connections.pop()
            x, v0 = self.blocks[self.n_encoder + i](x, x0, self.rope, v0, ve_tok=ve_tok, block_mask=block_mask)

        if self.backout_lambda is not None:
            x = x - self.backout_lambda.to(dtype=x.dtype) * x_mid

        return rms_norm(x)

    def _project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(hidden)[..., : self.config.vocab_size]
        if self.config.logit_softcap > 0.0:
            cap = self.config.logit_softcap
            logits = cap * torch.tanh(logits / cap)
        return logits

    def forward(
        self,
        idx: torch.Tensor,
        timesteps: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        *,
        clean_tokens: torch.Tensor | None = None,
        loss_weight: torch.Tensor | None = None,
        normalization: str = "token_mean",
        mask_flat_idx: torch.Tensor | None = None,
        masked_targets: torch.Tensor | None = None,
        masked_weights: torch.Tensor | None = None,
        ce_chunks: int = 1,
        block_mask=None,
    ) -> torch.Tensor:
        """Full-sequence forward (eval), dynamic masked loss, or static-shape top-k loss."""
        if mask_flat_idx is not None and masked_targets is not None and masked_weights is not None:
            return self.forward_subs_static_loss(
                idx, mask_flat_idx, masked_targets, masked_weights, normalization, ce_chunks=ce_chunks, block_mask=block_mask
            )
        if clean_tokens is not None and loss_weight is not None:
            return self.forward_subs_masked_loss(
                idx, clean_tokens, loss_weight, normalization, ce_chunks=ce_chunks, block_mask=block_mask
            )
        hidden = self._forward_hidden(idx, block_mask=block_mask)
        return self._project_logits(hidden)

    def forward_subs_static_loss(
        self,
        noisy_tokens: torch.Tensor,  # [B, L]
        mask_flat_idx: torch.Tensor,  # [K_const], static multiple of 128 -> zero nonzero() sync!
        masked_targets: torch.Tensor,  # [K_const]
        masked_weights: torch.Tensor,  # [K_const]
        normalization: str = "token_mean",
        ce_chunks: int = 4,
        block_mask=None,
    ) -> torch.Tensor:
        """Zero-sync static-shape SUBS loss: unlocks fullgraph torch.compile + FP8 lm_head + chunked CE."""
        hidden = self._forward_hidden(noisy_tokens, block_mask=block_mask)  # [B, L, D]
        flat_hidden = hidden.reshape(-1, hidden.size(-1))
        gathered = flat_hidden.index_select(0, mask_flat_idx)  # [K_const, D]
        total_tokens = float(noisy_tokens.numel())

        if ce_chunks > 1 and gathered.size(0) >= ce_chunks * 16:
            h_chunks = gathered.chunk(ce_chunks, dim=0)
            t_chunks = masked_targets.chunk(ce_chunks, dim=0)
            w_chunks = masked_weights.chunk(ce_chunks, dim=0)
            numerator = gathered.new_zeros((), dtype=torch.float32)
            for hc, tc, wc in zip(h_chunks, t_chunks, w_chunks):
                logits_c = self._project_logits(hc)
                nll_c = F.cross_entropy(logits_c.float(), tc, reduction="none")
                numerator = numerator + (nll_c * wc).sum()
        else:
            logits_m = self._project_logits(gathered)
            nll = F.cross_entropy(logits_m.float(), masked_targets, reduction="none")
            numerator = (nll * masked_weights).sum()

        if normalization == "token_mean":
            return numerator / max(total_tokens, 1.0)
        if normalization == "masked_weight_mean":
            return numerator / masked_weights.sum().clamp_min(1.0)
        raise ValueError(f"Unsupported normalization: {normalization!r}")

    def forward_subs_masked_loss(
        self,
        noisy_tokens: torch.Tensor,  # [B, L]
        clean_tokens: torch.Tensor,  # [B, L]
        loss_weight: torch.Tensor,  # [B]
        normalization: str = "token_mean",
        ce_chunks: int = 1,
        block_mask=None,
    ) -> torch.Tensor:
        """Dynamic-shape masked SUBS loss (Bernoulli masking, padded to multiple of 16 for FP8 lm_head)."""
        hidden = self._forward_hidden(noisy_tokens, block_mask=block_mask)  # [B, L, D]
        is_mask = noisy_tokens.eq(self.mask_token_id)  # [B, L]
        total_tokens = float(noisy_tokens.numel())

        masked_hidden = hidden[is_mask]  # [N_mask, D]
        if masked_hidden.numel() == 0:
            return hidden.sum() * 0.0

        masked_targets = clean_tokens[is_mask]  # [N_mask]
        token_weights = loss_weight.unsqueeze(1).expand_as(is_mask)[is_mask].float()  # [N_mask]

        if ce_chunks > 1 and masked_hidden.size(0) >= ce_chunks * 16:
            h_chunks = masked_hidden.chunk(ce_chunks, dim=0)
            t_chunks = masked_targets.chunk(ce_chunks, dim=0)
            w_chunks = token_weights.chunk(ce_chunks, dim=0)
            numerator = masked_hidden.new_zeros((), dtype=torch.float32)
            for hc, tc, wc in zip(h_chunks, t_chunks, w_chunks):
                nc = hc.size(0)
                pad = (-nc) % 16
                if pad:
                    hc = F.pad(hc, (0, 0, 0, pad))
                logits_c = self._project_logits(hc)[:nc]
                nll_c = F.cross_entropy(logits_c.float(), tc, reduction="none")
                numerator = numerator + (nll_c * wc).sum()
        else:
            n_mask = masked_hidden.size(0)
            pad = (-n_mask) % 16
            if pad:
                masked_hidden = F.pad(masked_hidden, (0, 0, 0, pad))
            logits_masked = self._project_logits(masked_hidden)[:n_mask]  # [N_mask, 50257]
            nll = F.cross_entropy(logits_masked.float(), masked_targets, reduction="none")
            numerator = (nll * token_weights).sum()
        if normalization == "token_mean":
            return numerator / max(total_tokens, 1.0)
        if normalization == "masked_weight_mean":
            return numerator / token_weights.sum().clamp_min(1.0)
        raise ValueError(f"Unsupported normalization: {normalization!r}")


# =============================================================================
# MUON & MUON V2 OPTIMIZER (Newton-Schulz / Polar Express + Split-QKV + Cautious WD)
# =============================================================================

# 4-step Polar Express minimax orthogonalization coefficients (Amsel et al. / modded-nanogpt 2025-2026)
POLAR_EXPRESS_4 = (
    (8.2051, -22.9019, 16.4607),
    (4.0664, -2.8612, 0.5184),
    (3.9096, -2.8234, 0.5250),
    (3.2856, -2.4153, 0.4853),
)


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization in bfloat16 (Keller Jordan coefficients)."""
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


@torch.no_grad()
def zeropower_via_polar_express4(G: torch.Tensor) -> torch.Tensor:
    """4-step Polar Express minimax orthogonalization in bfloat16 (supports batched [N, R, C])."""
    assert G.ndim >= 2
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    for a, b, c in POLAR_EXPRESS_4:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


class Muon(torch.optim.Optimizer):
    """Muon / Muon v2 optimizer for 2D hidden weight matrices."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        compile_ns: bool = False,
        polar_express: bool = False,
        cautious_wd: bool = False,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            split_qkv=False,
        )
        super().__init__(params, defaults)
        self.polar_express = polar_express
        self.cautious_wd = cautious_wd
        if polar_express:
            self._ns_fn = torch.compile(zeropower_via_polar_express4) if compile_ns else zeropower_via_polar_express4
        else:
            self._ns_fn = torch.compile(zeropower_via_newtonschulz5) if compile_ns else zeropower_via_newtonschulz5

    def _ortho(self, update: torch.Tensor, ns_steps: int) -> torch.Tensor:
        if self.polar_express:
            return self._ns_fn(update)
        return self._ns_fn(update, steps=ns_steps)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            split_qkv = group.get("split_qkv", False)
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1.0 - momentum)
                update = g.lerp(buf, momentum) if nesterov else buf

                if split_qkv:
                    # Orthogonalize W_Q, W_K, W_V separately as a batched [3, D, D] tensor (scale = 1.0)
                    d = p.size(-1)
                    update = self._ortho(update.view(3, d, d), ns_steps).view_as(p)
                    scale = 1.0
                else:
                    update = self._ortho(update, ns_steps)
                    scale = max(1.0, p.size(-2) / p.size(-1)) ** 0.5

                u = update.to(dtype=p.dtype)
                if wd != 0.0:
                    if self.cautious_wd:
                        mask = (u * p) >= 0
                        p.sub_(p * mask.to(dtype=p.dtype), alpha=lr * wd)
                    else:
                        p.mul_(1.0 - lr * wd)
                p.add_(u, alpha=-lr * scale)
        return loss


def build_modded_optimizers(
    model: ModdedDiffusionTransformer,
    muon_lr: float = 0.02,
    muon_momentum: float = 0.95,
    muon_weight_decay: float = 0.0,
    embed_lr: float = 0.004,
    head_lr: float = 0.004,
    scalar_lr: float = 0.04,
    adam_betas: tuple[float, float] = (0.8, 0.95),
    adam_eps: float = 1e-10,
    adam_weight_decay: float = 0.0,
    compile_ns: bool = False,
    muon_v2: bool = False,
) -> list[torch.optim.Optimizer]:
    """Split parameters into Muon (2D block GEMMs) and fused AdamW (embed, head, gates, scalars)."""
    qkv_params = []
    muon_params = []
    embed_params = []
    head_params = []
    scalar_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("wte.") or name.startswith("vte."):
            embed_params.append(p)
        elif name.startswith("lm_head."):
            head_params.append(p)
        elif (
            "attn_gate" in name
            or "smear_gate" in name
            or "ve_gate" in name
            or "qk_scale" in name
            or "backout_lambda" in name
        ):
            # Extreme aspect-ratio gates and scales MUST go in AdamW, never Muon
            scalar_params.append(p)
        elif p.ndim >= 2 and name.startswith("blocks."):
            if muon_v2 and name.endswith("c_attn.weight"):
                qkv_params.append(p)
            else:
                muon_params.append(p)
        else:
            scalar_params.append(p)

    adam_groups = []
    if embed_params:
        adam_groups.append({"params": embed_params, "lr": embed_lr, "base_lr": embed_lr, "weight_decay": adam_weight_decay})
    if head_params:
        adam_groups.append({"params": head_params, "lr": head_lr, "base_lr": head_lr, "weight_decay": adam_weight_decay})
    if scalar_params:
        adam_groups.append({"params": scalar_params, "lr": scalar_lr, "base_lr": scalar_lr, "weight_decay": 0.0})

    use_fused = torch.cuda.is_available()
    adam_opt = torch.optim.AdamW(
        adam_groups,
        betas=adam_betas,
        eps=adam_eps,
        fused=use_fused,
    )

    muon_groups = [{"params": muon_params, "lr": muon_lr, "base_lr": muon_lr, "split_qkv": False}]
    if qkv_params:
        muon_groups.append({"params": qkv_params, "lr": muon_lr, "base_lr": muon_lr, "split_qkv": True})

    muon_opt = Muon(
        muon_groups,
        lr=muon_lr,
        momentum=muon_momentum,
        nesterov=True,
        ns_steps=5,
        weight_decay=muon_weight_decay,
        compile_ns=compile_ns,
        polar_express=muon_v2,
        cautious_wd=muon_v2,
    )
    return [adam_opt, muon_opt]
