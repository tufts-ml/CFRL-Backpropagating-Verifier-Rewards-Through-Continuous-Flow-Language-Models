# CFRL: Backpropagating Verifier Rewards Through Continuous Flow Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2610.19080-b31b1b.svg)](https://arxiv.org/abs/2610.19080)&nbsp;
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-checkpoints-yellow.svg)](https://huggingface.co/tufts-ml/CFRL)&nbsp;
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-data-yellow.svg)](https://huggingface.co/datasets/tufts-ml/CFRL-data)&nbsp;
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)&nbsp;

This is the official PyTorch implementation of the paper *Backpropagating Verifier Rewards Through Continuous
Flow Language Models*. CFRL post-trains [ELF](https://github.com/lillian039/ELF), a continuous flow language
model, with reinforcement learning from verifier rewards. The repository contains the three CFRL variants of the
paper (CFRL-GRR, CFRL-SVG-1D and CFRL-SVG-2D), the data pipeline of the four reasoning tasks (Countdown, Game24,
Sudoku and Knights-and-Knaves), evaluation code, and training configurations for the released checkpoints. The model code is a
trimmed copy of the [PyTorch port of ELF](https://github.com/lillian039/ELF/tree/pytorch_elf).

## Overview

A continuous flow language model denoises a sequence of token embeddings over K steps and decodes them into
tokens only at the last step. Its stochastic sampler is a Markov chain with Gaussian transitions, so a verifier
reward on the decoded answer can be fed back to the denoiser in two ways:

* **CFRL-GRR** (group-relative REINFORCE) uses a score-function estimator. It samples G rollouts per prompt, normalizes rewards within each group, and uses them to update the model’s Gaussian transitions and output decoder, making higher-reward rollouts more likely.
* **CFRL-SVG** (stochastic value gradients) uses a pathwise gradient estimator, backpropagating through continuous actions using a differentiable critic. The critic predicts the probability of a correct answer from an intermediate state, allowing the policy to receive gradients through one denoiser step without differentiating through decoding. CFRL-SVG-1D predicts a single value per flow step from pooled state features. CFRL-SVG-2D predicts a value at each token position and flow step so that each token vector receives a direct gradient signal.

<p align="center">
  <img src="assets/reward_landing.png" alt="Where the reward lands" width="100%"/>
</p>
<p align="left">
  <em><strong>Where the reward lands.</strong> (a) RL for autoregressive models attaches the reward to token
  positions; (b) RL for discrete diffusion attaches one reward per denoising step; (c) CFRL-SVG-2D learns a
  value for every flow step and token position.</em>
</p>

<p align="center">
  <img src="assets/joint_training.png" alt="Joint actor-critic training" width="55%"/>
</p>
<p align="left">
  <em><strong>Joint actor-critic training.</strong> The denoiser is the actor. The critic reuses a frozen copy
  of the denoiser as its backbone; the head is trained jointly with the actor by binary cross-entropy against
  the verifier reward, on the pooled value and on every per-position reading. The actor ascends the pooled
  value through one denoiser step.</em>
</p>

**Main results.** Accuracy (%) under the deployment sampler on held-out problems (Table 1 of the paper; the
CFRL rows are means over three runs):

| Model | Countdown | Sudoku | K&K | Game24 |
|---|---|---|---|---|
| GPT-2 (124M, autoregressive), task SFT | 45.1 | 0.8 | 92.7 | 28.0 |
| &nbsp;&nbsp;+ token-level GRPO/PPO | 60.9 | 0.8 | 92.8 | 46.7 |
| LLaDA-8B-Instruct (masked diffusion), task SFT | 12.1 | 0.5 | 61.4 | 15.9 |
| &nbsp;&nbsp;+ diffu-GRPO | 14.9 | 0.8 | 63.2 | 18.8 |
| ELF-B (105M, continuous flow), task SFT | 42.8 | 64.0 | 68.2 | 44.0 |
| &nbsp;&nbsp;+ CFRL-GRR | 42.6 | 67.9 | 71.4 | 47.4 |
| &nbsp;&nbsp;+ CFRL-SVG-1D | 47.4 | 64.1 | 76.5 | 51.2 |
| &nbsp;&nbsp;**+ CFRL-SVG-2D** | **49.7** | **68.7** | **77.5** | **58.2** |

The same recipe on the larger ELF-L (one run per cell; the CFRL rows are means over five sampler seeds; task SFT
already solves K&K at this size, so it has no RL runs):

| Model | Countdown | Sudoku | Game24 |
|---|---|---|---|
| ELF-L (652M, continuous flow), task SFT | 60.5 | 71.0 | 58.6 |
| &nbsp;&nbsp;+ CFRL-GRR | 63.3 | 70.3 | 66.9 |
| &nbsp;&nbsp;+ CFRL-SVG-1D | 72.6 | **79.3** | 70.5 |
| &nbsp;&nbsp;+ CFRL-SVG-2D | **74.4** | 77.9 | **71.0** |

## Setup

```bash
conda create -n cfrl python=3.11 && conda activate cfrl
pip install -r requirements.txt
```
A single GPU with 40 GB of memory is enough for every script with ELF-B. The T5-small tokenizer and encoder are downloaded
from the Hugging Face hub on first use.

## Checkpoints

All checkpoints are on Hugging Face at [tufts-ml/CFRL](https://huggingface.co/tufts-ml/CFRL), in one folder per
model size: `B/` holds ELF-B (105M parameters, about 420 MB per file) and `L/` holds ELF-L (652M parameters, about
2.6 GB per file). Every file is a PyTorch weights file. The scripts expect them under `checkpoints/`:

```bash
hf download tufts-ml/CFRL --include "B/*" --local-dir checkpoints            # ELF-B: 24 files, about 10 GB
hf download tufts-ml/CFRL --include "L/*" --local-dir checkpoints            # ELF-L: 18 files, about 47 GB
hf download tufts-ml/CFRL B/svg2d/countdown.pt --local-dir checkpoints       # or single files
```

ELF-B (`checkpoints/B/`):

|  | Countdown | Sudoku | K&K | Game24 |
|---|---|---|---|---|
| task-SFT base (start of every RL run) | [base/countdown.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/base/countdown.pt) | [base/sudoku.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/base/sudoku.pt) | [base/kk.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/base/kk.pt) | [base/game24.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/base/game24.pt) |
| pre-trained critic, 1D | [critic/countdown_1d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/critic/countdown_1d.pt) | [critic/sudoku_1d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/critic/sudoku_1d.pt) | [critic/kk_1d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/critic/kk_1d.pt) | [critic/game24_1d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/critic/game24_1d.pt) |
| pre-trained critic, 2D | [critic/countdown_2d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/critic/countdown_2d.pt) | [critic/sudoku_2d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/critic/sudoku_2d.pt) | [critic/kk_2d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/critic/kk_2d.pt) | [critic/game24_2d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/critic/game24_2d.pt) |
| CFRL-GRR policy | [grr/countdown.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/grr/countdown.pt) | [grr/sudoku.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/grr/sudoku.pt) | [grr/kk.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/grr/kk.pt) | [grr/game24.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/grr/game24.pt) |
| CFRL-SVG-1D policy | [svg1d/countdown.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/svg1d/countdown.pt) | [svg1d/sudoku.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/svg1d/sudoku.pt) | [svg1d/kk.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/svg1d/kk.pt) | [svg1d/game24.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/svg1d/game24.pt) |
| CFRL-SVG-2D policy | [svg2d/countdown.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/svg2d/countdown.pt) | [svg2d/sudoku.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/svg2d/sudoku.pt) | [svg2d/kk.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/svg2d/kk.pt) | [svg2d/game24.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/B/svg2d/game24.pt) |

ELF-L (`checkpoints/L/`; there are no K&K files, because task SFT already solves K&K at this size):

|  | Countdown | Sudoku | Game24 |
|---|---|---|---|
| task-SFT base (start of every RL run) | [base/countdown.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/base/countdown.pt) | [base/sudoku.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/base/sudoku.pt) | [base/game24.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/base/game24.pt) |
| pre-trained critic, 1D | [critic/countdown_1d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/critic/countdown_1d.pt) | [critic/sudoku_1d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/critic/sudoku_1d.pt) | [critic/game24_1d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/critic/game24_1d.pt) |
| pre-trained critic, 2D | [critic/countdown_2d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/critic/countdown_2d.pt) | [critic/sudoku_2d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/critic/sudoku_2d.pt) | [critic/game24_2d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/critic/game24_2d.pt) |
| CFRL-GRR policy | [grr/countdown.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/grr/countdown.pt) | [grr/sudoku.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/grr/sudoku.pt) | [grr/game24.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/grr/game24.pt) |
| CFRL-SVG-1D policy | [svg1d/countdown.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/svg1d/countdown.pt) | [svg1d/sudoku.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/svg1d/sudoku.pt) | [svg1d/game24.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/svg1d/game24.pt) |
| CFRL-SVG-2D policy | [svg2d/countdown.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/svg2d/countdown.pt) | [svg2d/sudoku.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/svg2d/sudoku.pt) | [svg2d/game24.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/L/svg2d/game24.pt) |

There is one RL checkpoint per task and variant, taken from the runs reported in the paper and selected on the validation prompts.

The scripts use ELF-B by default. Set `SIZE=L` to use the ELF-L config (`configs/elf_l/<task>.yml`) and the
checkpoints under `checkpoints/L/`; outputs then go to `outputs/L/`.


## Data

| task | prompt | response | verifier |
|---|---|---|---|
| Countdown | five integers and a target | a chain of arithmetic equations | every equation correct, inputs used at most once, last result equals the target |
| Game24 | four numbers in 1..13 | a chain of equations reaching 24 | the Countdown verifier with target 24 |
| Sudoku | a 9x9 puzzle, `*` for blanks | all 81 cells | valid completed grid consistent with the givens |
| Knights-and-Knaves (kk) | statements of 4 to 6 characters | knight/knave assignment | the assignment satisfies every statement |

The datasets of the paper are T5-tokenised Hugging Face datasets, `data/<task>/train` (SFT training split) and
`data/<task>/valid` (held-out prompts: 2,000, or 1,601 for Game24, which is split by number set so that no
held-out set appears in training in any order). They are hosted on Hugging Face as the dataset
[tufts-ml/CFRL-data](https://huggingface.co/datasets/tufts-ml/CFRL-data); download them into `data/`:
```bash
hf download tufts-ml/CFRL-data --repo-type dataset --local-dir data        # about 890 MB
```


## Evaluation

Evaluate a checkpoint under the deployment sampler (gamma56@64, gamma28@32 for Sudoku; classifier-free guidance 2)
on the held-out prompts of its task:
```bash
scripts/evaluate.sh countdown checkpoints/B/svg2d/countdown.pt
SIZE=L scripts/evaluate.sh countdown checkpoints/L/svg2d/countdown.pt     # an ELF-L checkpoint
```
It prints the accuracy on the whole held-out set and on its validation and test halves, averaged over five
sampler seeds (the sampler is stochastic, and a fixed checkpoint moves by about one point with the seed). To
evaluate all downloaded ELF-B checkpoints and print them as one table (about two GPU-hours; `SIZE=L` does the
same for ELF-L):
```bash
scripts/evaluate_all.sh
```
To select the best checkpoint of a training run on the validation half and report its test accuracy:
```bash
python cfrl/evaluate.py --task countdown --config configs/countdown.yml --run_dir outputs/svg2d/countdown --steps 64 --gamma 56
```

## Training

All runs start from the task-SFT base `checkpoints/<size>/base/<task>.pt` (ELF-B or ELF-L fine-tuned on the
task's training split with the ELF recipe; see the ELF repository for the SFT code). The commands below train
ELF-B; prefix them with `SIZE=L` for ELF-L.

CFRL-GRR (no critic):
```bash
scripts/train_grr.sh countdown            # TASK [SEED]
```
CFRL-SVG-2D or CFRL-SVG-1D, with the pre-trained critic `checkpoints/<size>/critic/<task>_<mode>.pt`:
```bash
scripts/train_svg.sh countdown 2d         # TASK MODE [SEED]
```
To pre-train your own critic instead (collect rollouts of the base, then fit the denoiser copy and the head):
```bash
scripts/pretrain_critic.sh countdown 2d   # writes outputs/critic/countdown_2d.pt
```

Checkpoints are written to `outputs/<variant>/<task>/checkpoint_<iteration>` (`outputs/L/...` with `SIZE=L`) (set `OUT_DIR=...` to write
elsewhere) and selected with the `--run_dir` command above. Per-task settings (samplers, windows, iterations,
critic data) are in `scripts/task_settings.sh`; the recipes of the paper are the defaults of the scripts.


## Citation

If you find this work useful, please cite:

```bib
@article{han2026backpropagating,
  title={Backpropagating Verifier Rewards Through Continuous Flow Language Models},
  author={Han, Xu and Hu, Jiajing and Liu, Li-Ping},
  journal={arXiv preprint arXiv:2610.19080},
  year={2026}
}
```
