# CFRL: Backpropagating Verifier Rewards Through Continuous Flow Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2610.19080-b31b1b.svg)](https://arxiv.org/abs/2610.19080)&nbsp;
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-checkpoints-yellow.svg)](https://huggingface.co/tufts-ml/CFRL)&nbsp;
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-data-yellow.svg)](https://huggingface.co/datasets/tufts-ml/CFRL-data)&nbsp;
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)&nbsp;

This is the official PyTorch implementation of the paper *Backpropagating Verifier Rewards Through Continuous
Flow Language Models*. CFRL post-trains [ELF](https://github.com/lillian039/ELF), a continuous flow language
model, with reinforcement learning from verifier rewards. The repository contains the three CFRL variants of the
paper (CFRL-GRR, CFRL-SVG-1D and CFRL-SVG-2D), the data pipeline of the four reasoning tasks (Countdown, Game24,
Sudoku and Knights-and-Knaves), evaluation, and the recipes behind the released checkpoints. The model code is a
trimmed copy of the [PyTorch port of ELF](https://github.com/lillian039/ELF/tree/pytorch_elf).

## Overview

A continuous flow language model denoises a sequence of token embeddings over K steps and decodes them into
tokens only at the last step. Its stochastic sampler is a Markov chain with Gaussian transitions, so a verifier
reward on the decoded answer can be fed back to the denoiser in two ways:

* **CFRL-GRR** (group-relative REINFORCE) uses the exact Gaussian density of the chain: G rollouts per prompt,
  group-normalised rewards, and the REINFORCE gradient of the transition log-densities and of the decoder
  log-probabilities. It is the score-function estimator, the counterpart of GRPO for a continuous chain.
* **CFRL-SVG** (stochastic value gradients) backpropagates through the continuous actions instead. A critic
  estimates the probability that an intermediate state will decode to a correct answer; it bypasses the
  non-differentiable decoding step, and the actor ascends the critic through one denoiser step. The critic is
  a copy of the denoiser with a small head, pre-trained on rollouts of the SFT policy and refitted jointly with
  the policy during RL. **CFRL-SVG-1D** puts the head on the pooled features of the state; **CFRL-SVG-2D**
  reads a value from every token position at every flow step and pools them, so that the reward signal reaches
  every token vector directly.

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

## Checkpoints

All checkpoints are on Hugging Face at [tufts-ml/CFRL](https://huggingface.co/tufts-ml/CFRL). Every file is a
PyTorch weights file of ELF-B (105M parameters, about 420 MB). The scripts expect them under `checkpoints/`:

```bash
pip install -U "huggingface_hub[cli]"
hf download tufts-ml/CFRL --local-dir checkpoints                            # all 24 files, about 10 GB
hf download tufts-ml/CFRL svg2d/countdown.pt --local-dir checkpoints         # or single files
```

| | Countdown | Sudoku | K&K | Game24 |
|---|---|---|---|---|
| task-SFT base (start of every RL run) | [base/countdown.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/base/countdown.pt) | [base/sudoku.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/base/sudoku.pt) | [base/kk.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/base/kk.pt) | [base/game24.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/base/game24.pt) |
| pre-trained critic, 1D | [critic/countdown_1d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/critic/countdown_1d.pt) | [critic/sudoku_1d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/critic/sudoku_1d.pt) | [critic/kk_1d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/critic/kk_1d.pt) | [critic/game24_1d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/critic/game24_1d.pt) |
| pre-trained critic, 2D | [critic/countdown_2d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/critic/countdown_2d.pt) | [critic/sudoku_2d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/critic/sudoku_2d.pt) | [critic/kk_2d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/critic/kk_2d.pt) | [critic/game24_2d.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/critic/game24_2d.pt) |
| CFRL-GRR policy | [grr/countdown.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/grr/countdown.pt) | [grr/sudoku.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/grr/sudoku.pt) | [grr/kk.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/grr/kk.pt) | [grr/game24.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/grr/game24.pt) |
| CFRL-SVG-1D policy | [svg1d/countdown.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/svg1d/countdown.pt) | [svg1d/sudoku.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/svg1d/sudoku.pt) | [svg1d/kk.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/svg1d/kk.pt) | [svg1d/game24.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/svg1d/game24.pt) |
| CFRL-SVG-2D policy | [svg2d/countdown.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/svg2d/countdown.pt) | [svg2d/sudoku.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/svg2d/sudoku.pt) | [svg2d/kk.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/svg2d/kk.pt) | [svg2d/game24.pt](https://huggingface.co/tufts-ml/CFRL/resolve/main/svg2d/game24.pt) |

There is one RL checkpoint per task and variant, taken from the runs reported in the paper and selected on the
validation half of the held-out prompts. `MANIFEST.md` lists the test accuracy of every file as measured by
`scripts/evaluate.sh`.

## Setup

```bash
conda create -n cfrl python=3.11 && conda activate cfrl
pip install -r requirements.txt
```
A single GPU with 40 GB of memory is enough for every script. The T5-small tokenizer and encoder are downloaded
from the Hugging Face hub on first use.

Repository layout:
```
cfrl/                the method (one implementation of each component)
  sampler.py           ELF's stochastic sampler as a Markov chain: rollout, transition and decoder log-probabilities
  train_grr.py         CFRL-GRR: group-relative REINFORCE on the exact Gaussian density of the chain
  critic.py            the critic (denoiser copy + MLP head): 1D (head on the pooled features) or 2D (one reading per position)
  collect_rollouts.py  states of the task-SFT policy for critic pre-training
  pretrain_critic.py   critic pre-training (BCE against the verifier reward)
  train_svg.py         CFRL-SVG: joint actor-critic training, one differentiated denoiser step per update
  evaluate.py          held-out accuracy under a sampler; validation/test split and checkpoint selection
  common.py            config, tokenizer, T5 encoder, model construction, checkpoint I/O, decoding, task verifiers
  tasks/               verifiers and dataset builders for Countdown, Game24, Sudoku and Knights-and-Knaves
elf/                 trimmed PyTorch port of ELF (model, sampler steps, data loading); MIT license of the ELF authors
configs/             ELF-B configuration per task (architecture constants, data paths)
scripts/             the recipes of the paper as shell scripts
checkpoints/         downloaded checkpoints (see above)
data/                the four datasets (downloaded from Hugging Face; see Data)
```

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
The held-out prompts are split by index into a validation half (even indices), used to select checkpoints, and
a test half (odd indices), on which every reported accuracy is measured.

`scripts/prepare_data.sh [SUDOKU_CSV_DIR]` builds datasets of the same form from scratch with the generators in
`cfrl/tasks/` (Sudoku from the CSV files of the [sudoku-extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme)
collection, passed as the argument). Use it for new data; the released splits depend on the random state of the
original runs and are the ones to evaluate against.

## Evaluation

Evaluate a checkpoint under the deployment sampler (gamma56@64, gamma28@32 for Sudoku; classifier-free guidance 2)
on the held-out prompts of its task:
```bash
scripts/evaluate.sh countdown checkpoints/svg2d/countdown.pt
```
It prints the accuracy on the whole held-out set and on its validation and test halves, averaged over five
sampler seeds (the sampler is stochastic, and a fixed checkpoint moves by about one point with the seed). To
evaluate all downloaded checkpoints and print them as one table (about two GPU-hours):
```bash
scripts/evaluate_all.sh
```
To select the best checkpoint of a training run on the validation half and report its test accuracy:
```bash
python cfrl/evaluate.py --task countdown --config configs/countdown.yml --run_dir outputs/svg2d/countdown --steps 64 --gamma 56
```

## Training

All runs start from the task-SFT base `checkpoints/base/<task>.pt` (ELF-B fine-tuned on the task's training
split with the ELF recipe; see the ELF repository for the SFT code).

CFRL-GRR (no critic):
```bash
scripts/train_grr.sh countdown            # TASK [SEED]
```
CFRL-SVG-2D or CFRL-SVG-1D, with the pre-trained critic `checkpoints/critic/<task>_<mode>.pt`:
```bash
scripts/train_svg.sh countdown 2d         # TASK MODE [SEED]
```
To pre-train your own critic instead (collect rollouts of the base, then fit the denoiser copy and the head):
```bash
scripts/pretrain_critic.sh countdown 2d   # writes outputs/critic/countdown_2d.pt
```
Critic pre-training has noticeable run-to-run variance. `pretrain_critic.py` prints a field score for every
epoch (correlation of the critic's readings with the outcome on held-out states) and keeps the best epoch; when
pre-training several critics, prefer the one with the higher score. The released critics are the ones used in
the paper.

Checkpoints are written to `outputs/<variant>/<task>/checkpoint_<iteration>` (set `OUT_DIR=...` to write
elsewhere) and selected with the `--run_dir` command above. Per-task settings (samplers, windows, iterations,
critic data) are in `scripts/task_settings.sh`; the recipes of the paper are the defaults of the scripts.

## Implementation notes

* **The chain.** With K uniform steps and churn gamma, step k re-noises the state, y_k = alpha_k z_{k-1} + sigma_k eps_k
  (alpha_k = 1 - gamma/K, sigma_k = (1 - alpha_k) c_sigma), calls the denoiser at (y_k, alpha_k t_{k-1}) with the
  previous estimate as self-conditioning input, and moves part of the way to the estimate; the last step is
  deterministic and the decoder head reads out tokens. Given the previous state, y_k is Gaussian with mean
  alpha_k z_{k-1}: that density is the policy of CFRL-GRR, and the same chain differentiated through one step is
  the transition model of CFRL-SVG (`cfrl/sampler.py`).
* **CFRL-GRR.** G rollouts per prompt, group-normalised 0/1 rewards, one REINFORCE step per batch on
  A * [sum over steps of log p(y_k | s_{k-1}) + mean over positions of log pi(w_i | s_K)]; the step sum is
  estimated on 8 random steps. No ratio, clipping or KL term.
* **Critic.** A copy of the denoiser reads the state s_k = (y_k, xhat_{k-1}) and gives one feature per position;
  the head maps features to logits of the success probability, per position (2D, pooled by the mean) or after
  pooling the features (1D). Trained by BCE against the trajectory's reward: first on rollouts of the base
  (copy and head, pooled logit only), then during RL (head only) on a replay buffer of fresh rollouts' states at
  the top of the window, where the 2D critic also fits every per-position reading to the reward (the paper's
  critic loss).
* **CFRL-SVG.** Each actor update draws one step k in the window, rolls to s_{k-1} without gradients, takes the
  denoiser call at s_{k-1} with gradients, re-noises to y_k and ascends the critic's pooled logit at
  s_k = (y_k, xhat_{k-1}); the gradient passes through that single call only. Critic head refit after every
  actor step; extra refits when the critic's AUC on the newest buffer states falls below 0.9.
* **Evaluation.** ELF's own sampler (uniform time grid, classifier-free guidance 2, argmax decoding), scored by
  the verifiers; accuracy on the test half of the held-out prompts, averaged over the sampler's noise seeds.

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

## License

The code in `cfrl/`, `configs/` and `scripts/` is released under the MIT license (see `LICENSE`). `elf/` is a
trimmed copy of the PyTorch port of ELF and keeps its MIT license (`elf/LICENSE`).
