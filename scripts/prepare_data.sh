#!/bin/bash
# Build the four datasets from scratch (T5-tokenised HF datasets under data/). The datasets of the paper are
# downloaded from Hugging Face (see README); this script produces new datasets of the same form, with fresh
# random splits. Sudoku needs the CSV files of the "sudoku-extreme" collection
# (https://huggingface.co/datasets/sapientinc/sudoku-extreme), passed as $1.
set -euo pipefail; cd "$(dirname "$0")/.."
python cfrl/tasks/build_countdown.py --n_nums 5 --n 500000 --out data/countdown/train --seed 0
python cfrl/tasks/build_countdown.py --n_nums 5 --n 2000 --out data/countdown/valid --seed 1 --index --exclude data/countdown/train
python cfrl/tasks/build_kk.py --n 300000 --out data/kk/train --seed 0
python cfrl/tasks/build_kk.py --n 2000 --out data/kk/valid --seed 1 --index --exclude data/kk/train
python cfrl/tasks/build_game24.py --out_dir data/game24 --seed 0
if [ -n "${1:-}" ]; then
  python cfrl/tasks/build_sudoku.py --csv "$1/train.csv" --out data/sudoku/train --n 400000 --blank '*'
  python cfrl/tasks/build_sudoku.py --csv "$1/test.csv"  --out data/sudoku/valid --n 2000 --blank '*'
fi
