#!/usr/bin/env bash
# Turnkey 10-seed training + official 128-MC HellaSwag confirmation for Modded SUBS (169.29M params)
# Designed for 8x GH200 (2 nodes x 4 GPUs via torchrun/srun) or single-node 8x GPU.
#
# Single-node 8-GPU usage:
#   bash scripts/run_modded_subs_8xgh200.sh
#
# Multi-node 2x4 GH200 usage (set NNODES=2, NPROC_PER_NODE=4, MASTER_ADDR, MASTER_PORT, NODE_RANK):
#   NNODES=2 NPROC_PER_NODE=4 MASTER_ADDR=<host> NODE_RANK=<0|1> bash scripts/run_modded_subs_8xgh200.sh
set -euo pipefail

OUT_ROOT="${OUT_ROOT:-results/modded_subs_1600}"
NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
DATA_HS="${DATA_HS:-data/hellaswag-validation.jsonl.gz}"

mkdir -p "$OUT_ROOT"

for SEED in 1 2 3 4 5 6 7 8 9 10; do
  SDIR="${OUT_ROOT}/seed_${SEED}"
  mkdir -p "$SDIR"
  echo "=== Training Modded SUBS (169.29M params, 209.7M tok) | Seed ${SEED}/10 ==="
  torchrun \
    --nnodes="$NNODES" \
    --nproc_per_node="$NPROC_PER_NODE" \
    --node_rank="$NODE_RANK" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    -m speedrun_dlm.train_fast_subs \
    --output_dir "$SDIR" \
    --arch modded \
    --arch_v2 \
    --value_embed_rank 128 \
    --optimizer muon \
    --muon_v2 \
    --muon_lr 0.035 \
    --muon_weight_decay 0.01 \
    --embed_lr 0.006 \
    --head_lr 0.006 \
    --scalar_lr 0.04 \
    --lr_schedule wsd \
    --warmup_iters 60 \
    --cooldown_frac 0.40 \
    --min_lr_ratio 0.0 \
    --seq_curriculum 128,256,512,1024 \
    --batch_size 16 \
    --total_batch_size 131072 \
    --num_iterations 1600 \
    --val_loss_every 800 \
    --val_max_steps 16 \
    --log_every 200 \
    --t_sampling logit_normal \
    --t_mu -0.4 \
    --t_sigma 1.0 \
    --exact_topk_mask \
    --loss_weight_mode smooth \
    --loss_weight_c_start 0.2 \
    --loss_weight_c_end 0.03 \
    --fp8 \
    --fp8_lm_head \
    --ce_chunks 1 \
    --seed "$SEED" 2>&1 | tee "$SDIR/train.log"
done

if [ "$NODE_RANK" -eq 0 ]; then
  echo "=== Official 128-MC HellaSwag evaluation (all 10,042 validation examples) ==="
  for SEED in 1 2 3 4 5 6 7 8 9 10; do
    SDIR="${OUT_ROOT}/seed_${SEED}"
    CKPT=$(ls -t "$SDIR"/*_final.pt | head -n 1)
    echo "--- Evaluating Seed ${SEED}/10: ${CKPT} ---"
    python -m speedrun_dlm.evaluate_hellaswag "$CKPT" \
      --data "$DATA_HS" \
      --output "$SDIR/hs128" \
      --mc-samples 128 \
      --prefixes 128 \
      --sampling-scheme randomized_lattice \
      --seed 314159
  done
fi
