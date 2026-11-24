#!/bin/bash
# CFRL-SVG-1D or CFRL-SVG-2D with the Table 1 recipe.  Usage: [SIZE=L] scripts/train_svg.sh TASK MODE [SEED]   (MODE = 2d or 1d)
# Uses the shipped pre-trained critic checkpoints/SIZE/critic/TASK_MODE.pt; replace it by outputs/critic/... to use your own.
set -euo pipefail; cd "$(dirname "$0")/.."; TASK=$1; MODE=$2; SEED=${3:-0}; source scripts/task_settings.sh
python cfrl/train_svg.py --task $TASK --config $CONFIG --checkpoint $CKPT_DIR/base/$TASK.pt --critic $CKPT_DIR/critic/${TASK}_$MODE.pt \
  --out_dir ${OUT_DIR:-$OUT_ROOT/svg$MODE/$TASK} --prompts 32 --steps $STEPS --gamma $GAMMA --window $WINDOW \
  --lr 1e-6 --lr_final 1e-7 --iters $SVG_ITERS --save_every 250 --buffer 16384 --critic_steps 2 --critic_batch 64 --critic_lr 1e-4 \
  --auc_every 10 --auc_floor 0.9 --extra_steps 8 --seed $SEED
