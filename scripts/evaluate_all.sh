#!/bin/bash
# Evaluate every downloaded checkpoint (base and the three CFRL variants of each task) under the deployment
# sampler and print the test-half accuracies as a table, averaged over 5 sampler seeds.
# Needs the checkpoints under checkpoints/ (see README: hf download tufts-ml/CFRL --local-dir checkpoints).
# About 2 GPU-hours on one GPU; the four tasks can run in parallel.
set -euo pipefail; cd "$(dirname "$0")/.."; mkdir -p outputs/eval_all
for TASK in countdown sudoku kk game24; do
  source scripts/task_settings.sh
  for CKPT in checkpoints/base/$TASK.pt checkpoints/grr/$TASK.pt checkpoints/svg1d/$TASK.pt checkpoints/svg2d/$TASK.pt; do
    name=$(basename $(dirname $CKPT))_$TASK
    python cfrl/evaluate.py --task $TASK --config $CONFIG --checkpoint $CKPT --steps $STEPS --gamma $GAMMA --out outputs/eval_all/$name.json
  done
done
python - <<'PY'
import glob, json, os, collections
acc = collections.defaultdict(list)
for f in sorted(glob.glob("outputs/eval_all/*.json")):
    name = os.path.basename(f)[:-5]; variant, task = name.split("_", 1)
    acc[(task, variant)].append(list(json.load(open(f)).values())[0]["test"])
print(f"{'task':10s} {'base':>6s} {'CFRL-GRR':>9s} {'SVG-1D':>7s} {'SVG-2D':>7s}   (test half, mean over 5 sampler seeds)")
for task in ("countdown", "sudoku", "kk", "game24"):
    row = [sum(acc[(task, v)]) / len(acc[(task, v)]) if acc[(task, v)] else float("nan") for v in ("base", "grr", "svg1d", "svg2d")]
    print(f"{task:10s} " + " ".join(f"{x:>7.1f}" for x in row))
PY
