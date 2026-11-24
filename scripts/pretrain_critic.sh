#!/bin/bash
# Critic pre-training for one task: collect states of the task-SFT policy, then fit the critic.
# Usage: [SIZE=L] scripts/pretrain_critic.sh TASK MODE      (MODE = 2d or 1d)
set -euo pipefail; cd "$(dirname "$0")/.."; TASK=$1; MODE=$2; source scripts/task_settings.sh
SHARDS=$((C_ROLLOUTS / 4000)); OUT=$OUT_ROOT/critic_data/$TASK
for ((s = 0; s < SHARDS; s++)); do                      # the shards are independent: run them in parallel on several GPUs
  python cfrl/collect_rollouts.py --task $TASK --config $CONFIG --checkpoint $CKPT_DIR/base/$TASK.pt \
    --out $OUT/shard_$s.pt --num_rollouts 4000 --shard $s --num_shards $SHARDS --steps $C_STEPS --gamma $C_GAMMA --store_ks $C_KS --group 8
done
python cfrl/pretrain_critic.py --config $CONFIG --checkpoint $CKPT_DIR/base/$TASK.pt --data_glob "$OUT/shard_*.pt" \
  --mode $MODE --epochs $C_EPOCHS --out $OUT_ROOT/critic/${TASK}_$MODE.pt
