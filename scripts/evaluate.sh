#!/bin/bash
# Held-out accuracy of one checkpoint under the deployment sampler (val/test halves reported).
# Usage: [SIZE=L] scripts/evaluate.sh TASK CHECKPOINT [extra evaluate.py args]   (SIZE must match the checkpoint: B by default)
set -euo pipefail; cd "$(dirname "$0")/.."; TASK=$1; CKPT=$2; shift 2; source scripts/task_settings.sh
python cfrl/evaluate.py --task $TASK --config $CONFIG --checkpoint $CKPT --steps $STEPS --gamma $GAMMA "$@"
