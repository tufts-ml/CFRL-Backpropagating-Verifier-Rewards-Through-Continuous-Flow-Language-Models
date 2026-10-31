#!/usr/bin/env python
"""CFRL-GRR: group-relative REINFORCE on the exact Gaussian density of ELF's sampler.

What the policy is.  Running the sampler for K steps gives a trajectory y_1, ..., y_{K-1} of re-noised
embeddings and, at the end, the decoded tokens w.  Given the previous state, each y_k is Gaussian with mean
alpha_k * z_{k-1} (z_{k-1} depends on theta through the denoiser call) and a fixed covariance, and the tokens
are drawn from the decoder's softmax.  So log p_theta(trajectory) is a sum of exact Gaussian log-densities plus
the decoder's log-probabilities: no likelihood bound is needed (unlike RL for masked diffusion models).

What one iteration does.
  1. Take a batch of prompts, run G rollouts per prompt (tokens SAMPLED from the decoder, so that the decoder
     term below has a probability), and score every response with the verifier (0/1).
  2. Group-normalise the rewards inside each prompt's group: A = (r - mean) / std  (A = 0 if the group agrees).
  3. Re-evaluate, with gradients, the log-density of the stored trajectory under the current theta:
        sum_k log p_theta(y_k | s_{k-1})   on `--transitions` randomly chosen steps k   (sampler.flow_logp)
      + mean_i log pi_theta(w_i | s_K)      the decoder term, averaged over response positions (sampler.decoder_logp)
  4. One AdamW step on  -mean_rollouts[ A * (step sum + decoder term) ].
This is the first step of GRPO at theta = theta_old (all importance ratios are 1), so there is no ratio, no
clipping and no KL term; the batch is used once.  Table 1 recipe (the defaults): 16 prompts x 8 rollouts,
sampler gamma4@16, 8 of the 14 stochastic transitions per update, lr 3e-6, 600 iterations.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from cfrl.common import TASKS, Runtime, load_config, load_weights, save_weights, task_rewards
from cfrl.sampler import uniform_grid, rollout, flow_logp, decoder_logp


def group_advantages(rewards, G, eps=1e-4):
    """rewards (B*G,) laid out as B consecutive groups of G -> std-normalised advantages of the same layout.
    A group whose rollouts all got the same reward carries no information and gets advantage 0."""
    r = rewards.view(-1, G)
    adv = r - r.mean(1, keepdim=True)
    std = r.std(1, keepdim=True)
    return torch.where(std > eps, adv / (std + eps), torch.zeros_like(adv)).view(-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=TASKS, required=True); p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True, help="task-SFT ELF checkpoint (the base)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--prompts", type=int, default=16, help="prompts per iteration"); p.add_argument("--group", type=int, default=8, help="rollouts per prompt (G)")
    p.add_argument("--steps", type=int, default=16, help="sampler steps K"); p.add_argument("--gamma", type=float, default=4.0, help="sampler churn")
    p.add_argument("--transitions", type=int, default=8, help="random steps per update on which the step sum is estimated")
    p.add_argument("--lr", type=float, default=3e-6); p.add_argument("--iters", type=int, default=600)
    p.add_argument("--save_every", type=int, default=100); p.add_argument("--cfg_scale", type=float, default=2.0, help="classifier-free guidance of the denoiser call")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)

    rt = Runtime(load_config(a.config)); cfg, dev = rt.config, rt.device
    model = rt.build_model(gradient_checkpointing=True); load_weights(model, a.checkpoint)   # the policy: ELF's denoiser (+ decoder head)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    loader = rt.loader(cfg.data_path, a.prompts, shuffle=True); it_data = iter(loader)
    t_grid = uniform_grid(a.steps, dev); G = a.group
    t0 = time.time()
    for it in range(1, a.iters + 1):
        try: batch = next(it_data)
        except StopIteration: it_data = iter(loader); batch = next(it_data)
        ids, cond, cmask = rt.encode_batch(batch)                     # prompt embeddings (T5) and the prompt-position mask
        rep = lambda t: t.repeat_interleave(G, dim=0)                 # G copies of each prompt, consecutive -> groups

        # 1. rollouts (no gradients) and verifier rewards
        model.eval()
        traj = rollout(model, cfg, t_grid, a.gamma, rep(cond), rep(cmask), cfg_scale=a.cfg_scale, sample_tokens=True)
        prompts = [c for c in rt.prompt_texts(ids, cmask) for _ in range(G)]
        rewards = task_rewards(a.task, prompts, rt.response_texts(traj.tokens, rep(cmask)))   # (B*G,) in {0, 1}

        # 2. group-relative advantages
        adv = group_advantages(rewards, G).to(dev)

        # 3. log-density of the stored trajectories under the current parameters (with gradients)
        model.train()
        ks = torch.randperm(a.steps - 2)[: a.transitions] + 2        # steps 2..K-1: step 1 has no denoiser call behind it
        lp_flow = flow_logp(model, cfg, traj, ks, dev, cfg_scale=a.cfg_scale).sum(0)        # (B*G,) sum over the chosen steps
        lp_dec = decoder_logp(model, cfg, traj, dev, cfg_scale=a.cfg_scale)                 # (B*G, L) per-token decoder log-probs
        gm = traj.gen_mask.to(dev)
        dec_term = (lp_dec * gm).sum(-1) / gm.sum(-1).clamp(min=1)                          # mean over response positions

        # 4. REINFORCE step: maximise E[A * log p]; gradient clipped at 1
        loss = -(adv * (lp_flow + dec_term)).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        print(f"[{it}] reward={100 * rewards.mean():.1f}%  |adv|={adv.abs().mean():.2f}  ({time.time() - t0:.0f}s)", flush=True)
        if it % a.save_every == 0:
            print("saved", save_weights(model, a.out_dir, it), flush=True)


if __name__ == "__main__":
    main()
