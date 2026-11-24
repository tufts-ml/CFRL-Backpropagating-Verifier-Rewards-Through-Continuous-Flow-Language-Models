#!/bin/bash
# CFRL-GRR with the Table 1 recipe.  Usage: [SIZE=L] scripts/train_grr.sh TASK [SEED]   (set OUT_DIR=... to write elsewhere than the default output folder)
set -euo pipefail; cd "$(dirname "$0")/.."; TASK=$1; SEED=${2:-0}; source scripts/task_settings.sh
python cfrl/train_grr.py --task $TASK --config $CONFIG --checkpoint $CKPT_DIR/base/$TASK.pt --out_dir ${OUT_DIR:-$OUT_ROOT/grr/$TASK} \
  --prompts 16 --group 8 --steps 16 --gamma 4 --transitions 8 --lr 3e-6 --iters 600 --save_every 100 --seed $SEED
