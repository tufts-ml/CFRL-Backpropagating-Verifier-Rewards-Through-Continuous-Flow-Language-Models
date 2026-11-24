#!/bin/bash
# Evaluate every downloaded checkpoint (base and the three CFRL variants of each task) under the deployment
# sampler and print the test-half accuracies as a table, averaged over 5 sampler seeds.
# Usage: [SIZE=L] scripts/evaluate_all.sh    (ELF-B by default; SIZE=L evaluates the ELF-L files, which have no kk)
# Needs the checkpoints under checkpoints/ (see README: hf download tufts-ml/CFRL --local-dir checkpoints).
# About 2 GPU-hours on one GPU for ELF-B; the tasks can run in parallel.
set -euo pipefail; cd "$(dirname "$0")/.."
if [ "${SIZE:-B}" = L ]; then TASKS="countdown sudoku game24"; else TASKS="countdown sudoku kk game24"; fi
for TASK in $TASKS; do
  source scripts/task_settings.sh; mkdir -p $OUT_ROOT/eval_all
  for CKPT in $CKPT_DIR/base/$TASK.pt $CKPT_DIR/grr/$TASK.pt $CKPT_DIR/svg1d/$TASK.pt $CKPT_DIR/svg2d/$TASK.pt; do
    name=$(basename $(dirname $CKPT))_$TASK
    python cfrl/evaluate.py --task $TASK --config $CONFIG --checkpoint $CKPT --steps $STEPS --gamma $GAMMA --out $OUT_ROOT/eval_all/$name.json
  done
done
EVAL_DIR=$OUT_ROOT/eval_all TASKS="$TASKS" python - <<'PY'
import glob, json, os, collections
acc = collections.defaultdict(list)
for f in sorted(glob.glob(os.environ["EVAL_DIR"] + "/*.json")):
    name = os.path.basename(f)[:-5]; variant, task = name.split("_", 1)
    acc[(task, variant)].append(list(json.load(open(f)).values())[0]["test"])
print(f"{'task':10s} {'base':>6s} {'CFRL-GRR':>9s} {'SVG-1D':>7s} {'SVG-2D':>7s}   (test half, mean over 5 sampler seeds)")
for task in os.environ["TASKS"].split():
    row = [sum(acc[(task, v)]) / len(acc[(task, v)]) if acc[(task, v)] else float("nan") for v in ("base", "grr", "svg1d", "svg2d")]
    print(f"{task:10s} " + " ".join(f"{x:>7.1f}" for x in row))
PY
