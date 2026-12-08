"""Fast SUBS masked-diffusion trainer for speedrun-dlm hillclimbing (Phase 1a + 1b).

Supports:
  - Phase 1a: Modded DDiT + Muon + WSD + smooth 1/(t+0.1) + FP8 + length curriculum
  - Phase 1b Exp 1: Stratified Logit-Normal q(t) + Exact-Count Top-K static-shape gather
    (zero nonzero() sync, unlocks --fp8_lm_head + 4-chunk CE) + cooldown c-annealing
  - Phase 1b Exp 2: Muon v2 (Split-QKV NS, 4-step Polar Express, Cautious WD, AdamW-only clip,
    momentum cooldown 0.95 -> 0.85)
  - Phase 1b Exp 3: Arch v2 (6x128 Half-RoPE, per-head QK scale, sigmoid attn_gate,
    Bidirectional SmearGate into x0, mid-layer backout)
  - Phase 1b Exp 4: 4-stage length curriculum (128 -> 256 -> 512 -> 1024)
"""

from __future__ import annotations

import argparse
import math
import os
import random
import time
import uuid

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .modded_dlm import (
    ModdedDLMConfig,
    ModdedDiffusionTransformer,
    build_modded_optimizers,
)
from .train_dlm import (
    DiffusionTransformer,
    DistributedDataLoader,
    get_model_config,
    sample_mask_forward_marginal,
    sample_time,
    subs_mask_loss,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fast SUBS trainer for speedrun-dlm")
    # Data & I/O
    p.add_argument("--train_files", type=str, default="data/fineweb10B/fineweb_train_*.bin")
    p.add_argument("--val_files", type=str, default="data/fineweb10B/fineweb_val_*.bin")
    p.add_argument("--output_dir", type=str, default="")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--skip_checkpoint_save", action="store_true")
    p.add_argument("--checkpoint_every_timed_minutes", type=float, default=0.0)
    p.add_argument("--checkpoint_steps", type=str, default="")

    # Batch & steps
    p.add_argument("--batch_size", type=int, default=64, help="Micro-batch size per GPU")
    p.add_argument("--sequence_length", type=int, default=1024)
    p.add_argument("--train_seq_len", type=int, default=0)
    p.add_argument("--seq_curriculum", type=str, default="", help="e.g. '256,512,1024' or '128,256,512,1024'")
    p.add_argument("--total_batch_size", type=int, default=524288)
    p.add_argument("--num_iterations", type=int, default=2600)
    p.add_argument("--val_loss_every", type=int, default=200)
    p.add_argument("--val_max_steps", type=int, default=8)
    p.add_argument("--log_every", type=int, default=10)

    # Architecture
    p.add_argument("--arch", choices=("baseline", "modded"), default="modded")
    p.add_argument("--arch_v2", action="store_true", help="6x128 Half-RoPE + QK scale + attn_gate + SmearGate + backout")
    p.add_argument("--value_embed_rank", type=int, default=0, help="Factorized low-rank gated value embeddings (e.g. 128)")
    p.add_argument("--model", choices=("d12", "d24", "d36", "d48"), default="d12")
    p.add_argument("--no_qk_norm", action="store_true")
    p.add_argument("--no_relu_sq", action="store_true")
    p.add_argument("--no_unet_skip", action="store_true")
    p.add_argument("--no_value_residual", action="store_true")
    p.add_argument("--no_x0_residual", action="store_true")
    p.add_argument("--logit_softcap", type=float, default=0.0)
    p.add_argument("--no_masked_lm_head", action="store_true")
    p.add_argument("--fp8", action="store_true")
    p.add_argument("--fp8_lm_head", action="store_true")
    p.add_argument("--ce_chunks", type=int, default=4, help="Chunks for static-shape LM head + CE")
    p.add_argument("--no_compile", action="store_true")

    # Diffusion objective (SUBS) + Phase 1b sampling
    p.add_argument("--noise_schedule", choices=("linear", "loglinear", "cosine"), default="loglinear")
    p.add_argument("--continuous_time_eps", type=float, default=1e-3)
    p.add_argument("--subs_mask_normalization", choices=("token_mean", "masked_weight_mean"), default="token_mean")
    p.add_argument("--no_antithetic_sampling", action="store_true")
    p.add_argument("--loss_weight_mode", choices=("subs", "smooth", "sqrt", "uniform"), default="subs")
    p.add_argument("--loss_weight_c_start", type=float, default=0.1, help="c in 1/(t+c) during stable phase")
    p.add_argument("--loss_weight_c_end", type=float, default=0.1, help="c in 1/(t+c) at end of cooldown")
    p.add_argument("--t_sampling", choices=("uniform", "logit_normal"), default="uniform")
    p.add_argument("--t_mu", type=float, default=-0.4)
    p.add_argument("--t_sigma", type=float, default=1.0)
    p.add_argument("--exact_topk_mask", action="store_true", help="Static-shape exact-count top-k masking (multiple of 128)")

    # Optimizer & schedule
    p.add_argument("--optimizer", choices=("adamw", "muon"), default="muon")
    p.add_argument("--muon_v2", action="store_true", help="Split-QKV + 4-step Polar Express + Cautious WD + AdamW-only clip")
    p.add_argument("--learning_rate", type=float, default=3e-4)
    p.add_argument("--muon_lr", type=float, default=0.02)
    p.add_argument("--muon_momentum", type=float, default=0.95)
    p.add_argument("--muon_momentum_warmup", type=int, default=200)
    p.add_argument("--muon_momentum_cooldown", action="store_true", help="Decay Muon momentum 0.95 -> 0.85 over final 15%")
    p.add_argument("--muon_weight_decay", type=float, default=0.0)
    p.add_argument("--embed_lr", type=float, default=0.004)
    p.add_argument("--head_lr", type=float, default=0.004)
    p.add_argument("--scalar_lr", type=float, default=0.04)
    p.add_argument("--adam_beta1", type=float, default=0.8)
    p.add_argument("--adam_beta2", type=float, default=0.95)
    p.add_argument("--adam_eps", type=float, default=1e-10)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--warmup_iters", type=int, default=100)
    p.add_argument("--lr_schedule", choices=("constant", "cosine", "wsd"), default="wsd")
    p.add_argument("--cooldown_frac", type=float, default=0.35)
    p.add_argument("--min_lr_ratio", type=float, default=0.05)

    # Optional EMA / SWA
    p.add_argument("--ema_decay", type=float, default=0.0)
    p.add_argument("--save_ema_as_model", action="store_true")
    p.add_argument("--swa_frac", type=float, default=0.0, help="Average weights over final fraction of training (e.g. 0.15)")
    p.add_argument("--swa_every", type=int, default=10, help="Snapshot interval during SWA window")
    p.add_argument("--doc_mask", action="store_true", help="Use FlexAttention EOT (50256) document boundary masking during training")

    return p.parse_args()


def lr_multiplier(step: int, total_steps: int, warmup_iters: int, schedule: str, cooldown_frac: float, min_ratio: float) -> float:
    if warmup_iters > 0 and step < warmup_iters:
        return (step + 1) / warmup_iters
    if schedule == "constant":
        return 1.0
    if schedule == "cosine":
        decay_steps = max(1, total_steps - warmup_iters)
        progress = min(1.0, max(0.0, (step - warmup_iters) / decay_steps))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))
    if schedule == "wsd":
        cooldown_steps = max(1, int(round(total_steps * cooldown_frac)))
        cooldown_start = max(warmup_iters, total_steps - cooldown_steps)
        if step < cooldown_start:
            return 1.0
        progress = min(1.0, max(0.0, (step - cooldown_start) / cooldown_steps))
        return 1.0 - progress * (1.0 - min_ratio)
    raise ValueError(f"Unsupported schedule: {schedule!r}")


def current_c_value(step: int, total_steps: int, cooldown_frac: float, c_start: float, c_end: float) -> float:
    if c_start == c_end:
        return c_start
    cooldown_steps = max(1, int(round(total_steps * cooldown_frac)))
    cooldown_start = max(0, total_steps - cooldown_steps)
    if step < cooldown_start:
        return c_start
    progress = min(1.0, max(0.0, (step - cooldown_start) / cooldown_steps))
    return c_start + progress * (c_end - c_start)


def sample_stratified_t(
    batch_size: int,
    device: torch.device,
    t_sampling: str,
    t_mu: float,
    t_sigma: float,
    eps: float,
) -> torch.Tensor:
    """Stratified quantile sampling of t in [eps, 1 - eps] (uniform or logit-normal)."""
    offset = torch.rand((), device=device, dtype=torch.float32)
    u = ((torch.arange(batch_size, device=device, dtype=torch.float32) + offset) / batch_size).clamp(1e-5, 1.0 - 1e-5)
    # Shuffle order across batch so micro-batch positions aren't correlated with t
    perm = torch.randperm(batch_size, device=device)
    u = u[perm]
    if t_sampling == "logit_normal":
        # Inverse standard normal via erfinv
        z = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
        t = torch.sigmoid(t_mu + t_sigma * z)
        return t.clamp(eps, 1.0 - eps)
    return (eps + (1.0 - eps) * u).clamp(eps, 1.0 - eps)


def exact_topk_mask_batch(
    clean_x: torch.Tensor,  # [B, L]
    t: torch.Tensor,  # [B]
    loss_weight: torch.Tensor,  # [B]
    mask_token_id: int,
    k_const: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Static-shape exact-count masking: masks EXACTLY k_const tokens (multiple of 128) across the batch.

    Uses per-sequence priority score `u_ij - t_i` (or scaled rank `u_ij / t_i`): taking the global
    bottom `k_const` entries gives each sequence `i` an expected mask fraction proportional to `t_i`
    with zero Binomial variance, ZERO CPU-GPU sync (`topk` is pure GPU static-shape!), and an
    exact compile-time constant `k_const` divisible by 128 for `--fp8_lm_head`.
    """
    bsz, seq_len = clean_x.shape
    # Draw U ~ U(0, 1) and scale by 1/t_i so tokens with higher t_i have smaller scores -> masked first
    u = torch.rand((bsz, seq_len), device=clean_x.device, dtype=torch.float32)
    scores = u / t.unsqueeze(1).clamp_min(1e-4)  # smaller = more likely to be masked
    flat_scores = scores.reshape(-1)
    _, mask_flat_idx = torch.topk(flat_scores, k=k_const, largest=False, sorted=False)

    noisy_flat = clean_x.reshape(-1).clone()
    noisy_flat.scatter_(0, mask_flat_idx, mask_token_id)
    noisy_x = noisy_flat.view(bsz, seq_len)

    masked_targets = clean_x.reshape(-1).index_select(0, mask_flat_idx)
    expanded_w = loss_weight.unsqueeze(1).expand(bsz, seq_len).reshape(-1).float()
    masked_weights = expanded_w.index_select(0, mask_flat_idx)
    return noisy_x, mask_flat_idx, masked_targets, masked_weights


def maybe_enable_fp8(model: torch.nn.Module, is_master: bool, include_lm_head: bool = False) -> None:
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    except ImportError as exc:
        raise RuntimeError("--fp8 requires torchao on Hopper/Blackwell GPUs.") from exc

    major, _ = torch.cuda.get_device_capability()
    if major < 9:
        raise RuntimeError(f"--fp8 requires sm_90+, found sm_{major}x.")

    def module_filter_fn(mod: torch.nn.Module, fqn: str) -> bool:
        if not isinstance(mod, torch.nn.Linear):
            return False
        if "attn_gate" in fqn or "smear_gate" in fqn or "ve_gate" in fqn:
            return False
        ok_name = fqn.startswith("blocks.") or (include_lm_head and fqn == "lm_head")
        return ok_name and (mod.in_features % 16 == 0) and (mod.out_features % 16 == 0)

    convert_to_float8_training(model, config=Float8LinearConfig(), module_filter_fn=module_filter_fn)
    if is_master:
        print(f"Enabled FP8 training on transformer blocks (lm_head={include_lm_head}).")


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if ddp:
        dist.init_process_group(backend="nccl")
        ddp_rank = int(os.environ["RANK"])
        ddp_local_rank = int(os.environ["LOCAL_RANK"])
        ddp_world_size = int(os.environ["WORLD_SIZE"])
        device = torch.device(f"cuda:{ddp_local_rank}")
        torch.cuda.set_device(device)
    else:
        ddp_rank = 0
        ddp_local_rank = 0
        ddp_world_size = 1
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)

    master = ddp_rank == 0

    def print0(msg: str) -> None:
        if master:
            print(msg, flush=True)

    rank_seed = args.seed + ddp_rank
    torch.manual_seed(rank_seed)
    np.random.seed(rank_seed)
    random.seed(rank_seed)

    train_seq_len = args.train_seq_len if args.train_seq_len > 0 else args.sequence_length
    tokens_per_micro = args.batch_size * train_seq_len * ddp_world_size
    if args.total_batch_size % tokens_per_micro != 0:
        raise ValueError(
            f"total_batch_size ({args.total_batch_size}) must be divisible by "
            f"batch_size * train_seq_len * world_size ({tokens_per_micro})."
        )
    grad_accum_steps = args.total_batch_size // tokens_per_micro

    # Build model
    n_head = 6 if args.arch_v2 else 12
    if args.arch == "modded":
        cfg = ModdedDLMConfig(
            block_size=args.sequence_length,
            n_layer=12,
            n_head=n_head,
            n_embd=768,
            use_qk_norm=not args.no_qk_norm,
            use_relu_sq=not args.no_relu_sq,
            use_unet_skip=not args.no_unet_skip,
            use_value_residual=not args.no_value_residual,
            use_x0_residual=not args.no_x0_residual,
            logit_softcap=args.logit_softcap,
            half_rope=args.arch_v2,
            use_qk_scale=args.arch_v2,
            use_attn_gate=args.arch_v2,
            use_smear_gate=args.arch_v2,
            use_backout=args.arch_v2,
            value_embed_rank=args.value_embed_rank,
        )
        raw_model = ModdedDiffusionTransformer(cfg).to(device)
    else:
        cfg = get_model_config(args.model, cond_dim=128, dropout=0.0, time_conditioning=False)
        raw_model = DiffusionTransformer(cfg).to(device)

    if args.fp8:
        maybe_enable_fp8(raw_model, master, include_lm_head=args.fp8_lm_head)

    num_params = sum(p.numel() for p in raw_model.parameters())
    print0(f"PyTorch {torch.__version__} | GPU: {torch.cuda.get_device_name(device)} | world_size={ddp_world_size}")
    print0(
        f"arch={args.arch}(v2={args.arch_v2}) | params={num_params:,} | opt={args.optimizer}(v2={args.muon_v2}) | "
        f"sched={args.lr_schedule} | t_samp={args.t_sampling} | topk={args.exact_topk_mask} | "
        f"micro_bs={args.batch_size} | grad_accum={grad_accum_steps} | total_bs={args.total_batch_size:,}"
    )

    ema_state: dict[str, torch.Tensor] | None = None
    if args.ema_decay > 0.0:
        ema_state = {k: v.detach().clone() for k, v in raw_model.state_dict().items()}

    model: torch.nn.Module = raw_model
    if not args.no_compile:
        print0("Compiling model with torch.compile...")
        model = torch.compile(model)
    if ddp:
        model = DDP(model, device_ids=[ddp_local_rank], gradient_as_bucket_view=True)

    # Optimizers
    if args.optimizer == "muon":
        if args.arch != "modded":
            raise ValueError("--optimizer muon requires --arch modded.")
        optimizers = build_modded_optimizers(
            raw_model,
            muon_lr=args.muon_lr,
            muon_momentum=args.muon_momentum,
            muon_weight_decay=args.muon_weight_decay,
            embed_lr=args.embed_lr,
            head_lr=args.head_lr,
            scalar_lr=args.scalar_lr,
            adam_betas=(args.adam_beta1, args.adam_beta2),
            adam_eps=args.adam_eps,
            adam_weight_decay=args.weight_decay,
            compile_ns=not args.no_compile,
            muon_v2=args.muon_v2,
        )
        adam_clip_params = [p for g in optimizers[0].param_groups for p in g["params"]]
    else:
        opt = torch.optim.AdamW(
            raw_model.parameters(),
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_eps,
            weight_decay=args.weight_decay,
            fused=True,
        )
        for g in opt.param_groups:
            g["base_lr"] = args.learning_rate
        optimizers = [opt]
        adam_clip_params = list(raw_model.parameters())

    train_loader = DistributedDataLoader(
        args.train_files, args.batch_size, train_seq_len, ddp_rank, ddp_world_size, name="train"
    )
    val_bs = min(args.batch_size, 32)
    val_loader = (
        DistributedDataLoader(
            args.val_files, val_bs, args.sequence_length, ddp_rank, ddp_world_size, name="val"
        )
        if args.val_files
        else None
    )

    antithetic = not args.no_antithetic_sampling
    use_masked_head = (args.arch == "modded") and (not args.no_masked_lm_head)
    ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

    # Compute compile-time constant K_const (multiple of 128) for exact top-k masking
    expected_mask_frac = 0.40 if args.t_sampling == "logit_normal" else 0.50
    micro_tokens_per_gpu = args.batch_size * train_seq_len
    k_const = max(128, int(round(expected_mask_frac * micro_tokens_per_gpu / 128.0)) * 128)
    if args.exact_topk_mask:
        print0(f"Exact-Count Top-K static mask size: K_const={k_const:,} / {micro_tokens_per_gpu:,} ({100*k_const/micro_tokens_per_gpu:.1f}%), ce_chunks={args.ce_chunks}")

    def compute_weight_from_t(t: torch.Tensor, c_val: float) -> torch.Tensor:
        if args.loss_weight_mode == "subs":
            return 1.0 / t.clamp_min(args.continuous_time_eps)
        if args.loss_weight_mode == "smooth":
            return 1.0 / (t + c_val)
        if args.loss_weight_mode == "sqrt":
            return t.clamp_min(args.continuous_time_eps).rsqrt()
        if args.loss_weight_mode == "uniform":
            return torch.ones_like(t)
        raise ValueError(f"Unsupported loss_weight_mode: {args.loss_weight_mode!r}")

    def build_doc_block_mask(clean_x: torch.Tensor):
        if not args.doc_mask:
            return None
        from torch.nn.attention.flex_attention import create_block_mask
        doc_ids = (clean_x == 50256).cumsum(dim=1)
        bsz, slen = clean_x.shape

        def doc_mask_mod(b, h, q_idx, kv_idx):
            return doc_ids[b, q_idx] == doc_ids[b, kv_idx]

        return create_block_mask(doc_mask_mod, B=bsz, H=None, Q_LEN=slen, KV_LEN=slen, device=clean_x.device, _compile=True)

    def compute_train_loss(clean_x: torch.Tensor, step: int) -> torch.Tensor:
        c_val = current_c_value(step, args.num_iterations, args.cooldown_frac, args.loss_weight_c_start, args.loss_weight_c_end)
        bmask = build_doc_block_mask(clean_x)
        if args.exact_topk_mask and use_masked_head:
            t = sample_stratified_t(clean_x.size(0), device, args.t_sampling, args.t_mu, args.t_sigma, args.continuous_time_eps)
            lw = compute_weight_from_t(t, c_val)
            noisy_x, mask_flat_idx, masked_targets, masked_weights = exact_topk_mask_batch(
                clean_x, t, lw, raw_model.mask_token_id, k_const
            )
            return model(
                noisy_x,
                mask_flat_idx=mask_flat_idx,
                masked_targets=masked_targets,
                masked_weights=masked_weights,
                normalization=args.subs_mask_normalization,
                ce_chunks=args.ce_chunks,
                block_mask=bmask,
            )

        if args.t_sampling == "logit_normal":
            t = sample_stratified_t(clean_x.size(0), device, args.t_sampling, args.t_mu, args.t_sigma, args.continuous_time_eps)
            keep_prob = (1.0 - (1.0 - args.continuous_time_eps) * t).clamp(args.continuous_time_eps, 1.0)
            noisy_x = sample_mask_forward_marginal(clean_x, keep_prob, raw_model.mask_token_id)
            lw = compute_weight_from_t(t, c_val)
            return model(
                noisy_x,
                clean_tokens=clean_x,
                loss_weight=lw,
                normalization=args.subs_mask_normalization,
                ce_chunks=args.ce_chunks,
                block_mask=bmask,
            )

        tb = sample_time(clean_x.size(0), "subs_mask", args.noise_schedule, args.continuous_time_eps, antithetic, device)
        noisy_x = sample_mask_forward_marginal(clean_x, tb.keep_prob, raw_model.mask_token_id)
        if use_masked_head:
            t = (1.0 - tb.keep_prob).clamp_min(args.continuous_time_eps)
            lw = tb.loss_weight if args.loss_weight_mode == "subs" else compute_weight_from_t(t, c_val)
            return model(noisy_x, clean_tokens=clean_x, loss_weight=lw, normalization=args.subs_mask_normalization)
        logits = model(noisy_x, tb.model_times)
        loss, _ = subs_mask_loss(logits, clean_x, noisy_x, tb, raw_model.mask_token_id, args.subs_mask_normalization)
        return loss

    @torch.no_grad()
    def eval_val_loss() -> float:
        """Always evaluates EXACT official 1/t SUBS validation loss on full 1024-token FineWeb."""
        if val_loader is None:
            return float("nan")
        model.eval()
        val_loader.reset()
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(device)
        torch.manual_seed(1337 + ddp_rank)
        total_loss = 0.0
        for _ in range(args.val_max_steps):
            clean_val = val_loader.next_batch()
            tb = sample_time(clean_val.size(0), "subs_mask", args.noise_schedule, args.continuous_time_eps, antithetic, device)
            noisy_val = sample_mask_forward_marginal(clean_val, tb.keep_prob, raw_model.mask_token_id)
            with ctx:
                if use_masked_head:
                    loss = raw_model.forward_subs_masked_loss(
                        noisy_val, clean_val, tb.loss_weight, args.subs_mask_normalization
                    )
                else:
                    logits = model(noisy_val, tb.model_times)
                    loss, _ = subs_mask_loss(
                        logits, clean_val, noisy_val, tb, raw_model.mask_token_id, args.subs_mask_normalization
                    )
            total_loss += float(loss.item())
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng, device)
        val_t = torch.tensor(total_loss / args.val_max_steps, device=device)
        if ddp:
            dist.all_reduce(val_t, op=dist.ReduceOp.AVG)
        return float(val_t.item())

    run_id = str(uuid.uuid4())[:8]
    checkpoint_steps = {int(s) for s in args.checkpoint_steps.split(",") if s.strip()} if args.checkpoint_steps else set()

    swa_state: dict[str, torch.Tensor] | None = None
    swa_count = 0
    swa_start_step = int(round(args.num_iterations * (1.0 - args.swa_frac))) if args.swa_frac > 0.0 else args.num_iterations + 1

    def save_ckpt(tag: str, step: int, timed_s: float, wall_s: float) -> None:
        if args.skip_checkpoint_save or not master or not args.output_dir:
            return
        os.makedirs(args.output_dir, exist_ok=True)
        path = os.path.join(args.output_dir, f"{run_id}_{tag}.pt")
        saved_args = {
            "arch": args.arch,
            "model": args.model,
            "objective": "subs_mask",
            "recipe": "subs_mask",
            "noise_schedule": args.noise_schedule,
            "continuous_time_eps": args.continuous_time_eps,
            "subs_mask_normalization": args.subs_mask_normalization,
            "time_conditioning": False,
            "sequence_length": args.sequence_length,
            "n_layer": 12,
            "n_head": n_head,
            "n_embd": 768,
            "use_qk_norm": not args.no_qk_norm,
            "use_relu_sq": not args.no_relu_sq,
            "use_unet_skip": not args.no_unet_skip,
            "use_value_residual": not args.no_value_residual,
            "use_x0_residual": not args.no_x0_residual,
            "logit_softcap": args.logit_softcap,
            "half_rope": args.arch_v2,
            "use_qk_scale": args.arch_v2,
            "use_attn_gate": args.arch_v2,
            "use_smear_gate": args.arch_v2,
            "use_backout": args.arch_v2,
            "value_embed_rank": args.value_embed_rank,
            "optimizer": args.optimizer,
            "seed": args.seed,
        }
        if swa_state is not None and swa_count > 0:
            primary_state = {k: (v / swa_count).to(dtype=raw_model.state_dict()[k].dtype) for k, v in swa_state.items()}
        elif args.save_ema_as_model and ema_state is not None:
            primary_state = ema_state
        else:
            primary_state = raw_model.state_dict()
        payload = {
            "model": primary_state,
            "ema_model": ema_state,
            "args": saved_args,
            "trainer": "dlm",
            "checkpoint_tag": tag,
            "checkpoint_step": step,
            "timed_training_seconds": timed_s,
            "total_wallclock_seconds": wall_s,
            "total_tokens_processed": args.total_batch_size * step,
        }
        torch.save(payload, path)
        print0(f"Saved checkpoint: {path} (step={step}, timed={timed_s:.1f}s)")

    # Pre-warmup every curriculum shape outside the clock
    print0("Warming up step...")
    model.train()
    seq_stages = [int(s) for s in args.seq_curriculum.split(",") if s.strip()] if args.seq_curriculum else []
    warmup_lens = list(dict.fromkeys(seq_stages)) if seq_stages else [train_seq_len]
    x = train_loader.next_batch()
    for wl in warmup_lens:
        xw = x.view(-1, wl) if wl != x.size(1) else x
        with ctx:
            wloss = compute_train_loss(xw, 0)
        wloss.backward()
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    train_loader.reset()
    x = train_loader.next_batch()

    overall_t0 = time.perf_counter()
    timed_seconds = 0.0
    timed_ckpt_interval = 60.0 * args.checkpoint_every_timed_minutes
    last_timed_ckpt_idx = 0

    def cur_stage_seq_len(step: int) -> int:
        if not seq_stages:
            return train_seq_len
        frac = step / max(1, args.num_iterations)
        if len(seq_stages) == 4:
            return seq_stages[0] if frac < 0.25 else (seq_stages[1] if frac < 0.60 else (seq_stages[2] if frac < 0.80 else seq_stages[3]))
        if len(seq_stages) == 3:
            return seq_stages[0] if frac < 0.50 else (seq_stages[1] if frac < 0.75 else seq_stages[2])
        idx = min(len(seq_stages) - 1, int(frac * len(seq_stages)))
        return seq_stages[idx]

    torch.cuda.synchronize()
    interval_t0 = time.perf_counter()
    interval_steps = 0

    for step in range(args.num_iterations + 1):
        last_step = step == args.num_iterations
        if args.val_loss_every > 0 and (step % args.val_loss_every == 0 or last_step):
            if interval_steps > 0:
                torch.cuda.synchronize()
                timed_seconds += time.perf_counter() - interval_t0
                interval_steps = 0
            vl = eval_val_loss()
            print0(f"[VAL] step {step:4d}/{args.num_iterations} | tokens {(step * args.total_batch_size)/1e6:7.1f}M | val_loss {vl:.5f} | timed {timed_seconds:.1f}s")
            if not last_step:
                torch.cuda.synchronize()
                interval_t0 = time.perf_counter()
        if last_step:
            break

        model.train()

        # LR schedule + Muon momentum warmup & optional cooldown
        mult = lr_multiplier(step, args.num_iterations, args.warmup_iters, args.lr_schedule, args.cooldown_frac, args.min_lr_ratio)
        for opt in optimizers:
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * mult
        if args.optimizer == "muon":
            mom = args.muon_momentum
            if args.muon_momentum_warmup > 0 and step < args.muon_momentum_warmup:
                frac = step / args.muon_momentum_warmup
                mom = (1.0 - frac) * 0.85 + frac * args.muon_momentum
            elif args.muon_momentum_cooldown:
                cd_start = int(0.85 * args.num_iterations)
                if step >= cd_start:
                    cd_frac = min(1.0, (step - cd_start) / max(1, args.num_iterations - cd_start))
                    mom = args.muon_momentum * (1.0 - cd_frac) + 0.85 * cd_frac
            for g in optimizers[1].param_groups:
                g["momentum"] = mom

        stage_len = cur_stage_seq_len(step)
        loss_accum = torch.zeros((), device=device, dtype=torch.float32)
        for micro in range(grad_accum_steps):
            x_in = x.view(-1, stage_len) if stage_len != x.size(1) else x
            sync_ctx = model.no_sync() if (ddp and micro < grad_accum_steps - 1) else torch.enable_grad()
            with sync_ctx:
                with ctx:
                    loss = compute_train_loss(x_in, step) / grad_accum_steps
                loss.backward()
            loss_accum += loss.detach()
            x = train_loader.next_batch()

        if args.grad_clip > 0.0:
            clip_targets = adam_clip_params if args.muon_v2 else raw_model.parameters()
            torch.nn.utils.clip_grad_norm_(clip_targets, args.grad_clip)
        for opt in optimizers:
            opt.step()
            opt.zero_grad(set_to_none=True)

        if ema_state is not None:
            d = args.ema_decay
            with torch.no_grad():
                for k, v in raw_model.state_dict().items():
                    ema_state[k].mul_(d).add_(v.detach(), alpha=1.0 - d)

        if args.swa_frac > 0.0 and (step + 1) >= swa_start_step and ((step + 1) % args.swa_every == 0 or (step + 1) == args.num_iterations):
            with torch.no_grad():
                if swa_state is None:
                    swa_state = {k: v.detach().float().clone() for k, v in raw_model.state_dict().items()}
                else:
                    for k, v in raw_model.state_dict().items():
                        swa_state[k].add_(v.detach().float())
                swa_count += 1

        interval_steps += 1
        cstep = step + 1
        need_log = (cstep % args.log_every == 0) or (step == 0)
        need_ckpt = (cstep in checkpoint_steps) or (timed_ckpt_interval > 0)
        if need_log or need_ckpt:
            torch.cuda.synchronize()
            now = time.perf_counter()
            dt_interval = now - interval_t0
            timed_seconds += dt_interval
            avg_step_s = dt_interval / max(1, interval_steps)
            interval_t0 = now
            interval_steps = 0
            if need_log:
                tok_s = args.total_batch_size / max(avg_step_s, 1e-6)
                print0(
                    f"step {cstep:4d}/{args.num_iterations} | loss {loss_accum.item():.5f} | "
                    f"lr_mult {mult:.3f} | {avg_step_s * 1000:.1f} ms | {tok_s:,.0f} tok/s | timed {timed_seconds:.1f}s"
                )
            if cstep in checkpoint_steps:
                save_ckpt(f"step{cstep:06d}", cstep, timed_seconds, time.perf_counter() - overall_t0)
            if timed_ckpt_interval > 0:
                idx = int(timed_seconds // timed_ckpt_interval)
                if idx > last_timed_ckpt_idx:
                    last_timed_ckpt_idx = idx
                    save_ckpt(f"minute{idx:03d}", cstep, timed_seconds, time.perf_counter() - overall_t0)

    save_ckpt("final", args.num_iterations, timed_seconds, time.perf_counter() - overall_t0)
    print0(f"DONE | total_tokens={(args.num_iterations * args.total_batch_size)/1e6:.1f}M | timed={timed_seconds:.1f}s")

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
