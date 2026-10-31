#!/usr/bin/env python
"""CFRL-SVG-1D and CFRL-SVG-2D: joint actor-critic training (Algorithm 1 of the paper).

Why a critic.  The reward is known only after the final decode (an argmax and a program), so it cannot be
differentiated.  A critic V_phi(s_k) that predicts the probability of success from an INTERMEDIATE state is
differentiable in the state, and the state is a differentiable function of theta through the denoiser call
that produced it.  Ascending the critic through that call is a pathwise (reparameterised) policy gradient:
no noise coordinate is weighted by a scalar advantage, which is what makes it so much less noisy than GRR.

The actor step (once per iteration).
  - Draw a step k uniformly from the window [k_lo, k_hi] (the middle of the trajectory: early states are
    noise, late states are already decided).
  - Run the sampler to s_{k-2} without gradients, then take the denoiser call at s_{k-1} WITH gradients.  That
    call produces z_{k-1} and the estimate xhat_{k-1}, the two quantities the next state depends on.
  - Re-noise: y_k = alpha_k z_{k-1} + sigma_k eps  (the noise eps is held fixed), giving s_k = (y_k, xhat_{k-1}).
  - Ascend V_phi(s_k), the critic's pooled logit, with one AdamW step (cosine-decayed learning rate, gradient
    clipped at 1).  Only this single denoiser call is differentiated; the later steps are summarised by the
    critic, so memory does not grow with K.

The critic step (after every actor step).  The critic must track the moving policy, otherwise the actor finds
states the critic rates highly but the verifier rejects (Table 2).  So each iteration also rolls out fresh
prompts to the end, verifies them, and pushes their state at the top of the window, s_{k_hi}, with the reward
into a replay buffer; the head is then refit on minibatches of the buffer by BCE.  The denoiser copy inside
the critic stays frozen.  Every --auc_every iterations the critic's AUC (how well it ranks successful above
failed rollouts) is measured on the newest buffer states; below --auc_floor it takes --extra_steps more.

1D vs 2D is decided by the critic file: `mode` inside it is "1d" (head on the pooled features) or "2d"
(one reading per position, pooled by the mean).  Table 1 recipe (the defaults): 32 prompts, deployment sampler
gamma56@64 and window 8..40 (Sudoku: gamma28@32, window 4..20), lr 1e-6 -> 1e-7 cosine, 1500 iterations
(Countdown, Game24) or 1000 (Sudoku, K&K), buffer 16384, 2 head steps of batch 64 at lr 1e-4, AUC floor 0.9.
"""
import argparse, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from cfrl.common import TASKS, Runtime, load_config, load_weights, save_weights, task_rewards
from cfrl.critic import load_critic, save_critic, auc
from cfrl.sampler import uniform_grid, step_constants, decode_logits
from utils.sampling_utils import _forward_sample, restore_cond   # ELF port: one denoiser call (with CFG); keep prompt positions fixed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=TASKS, required=True); p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True, help="task-SFT ELF checkpoint (the base)")
    p.add_argument("--critic", required=True, help="pre-trained critic (pretrain_critic.py); its mode selects SVG-1D or SVG-2D")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--prompts", type=int, default=32, help="prompts per actor step (and per buffer rollout)")
    p.add_argument("--steps", type=int, default=64, help="sampler steps K"); p.add_argument("--gamma", type=float, default=56.0, help="sampler churn")
    p.add_argument("--window", default="8:40", help="k_lo:k_hi, the steps the actor update is drawn from (2 <= k_lo, k_hi <= K-1)")
    p.add_argument("--lr", type=float, default=1e-6); p.add_argument("--lr_final", type=float, default=1e-7)
    p.add_argument("--iters", type=int, default=1500); p.add_argument("--save_every", type=int, default=250)
    p.add_argument("--buffer", type=int, default=16384, help="replay buffer size (states)"); p.add_argument("--critic_steps", type=int, default=2, help="head steps per actor step")
    p.add_argument("--critic_batch", type=int, default=64); p.add_argument("--critic_lr", type=float, default=1e-4)
    p.add_argument("--auc_every", type=int, default=10); p.add_argument("--auc_recent", type=int, default=256, help="newest buffer states used for the AUC check")
    p.add_argument("--auc_floor", type=float, default=0.9); p.add_argument("--extra_steps", type=int, default=8)
    p.add_argument("--cfg_scale", type=float, default=2.0, help="classifier-free guidance of the denoiser call"); p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(); torch.manual_seed(a.seed)

    rt = Runtime(load_config(a.config)); cfg, dev = rt.config, rt.device
    model = rt.build_model(gradient_checkpointing=True); load_weights(model, a.checkpoint); model.train()     # the actor
    critic = load_critic(a.critic, rt.build_model(), rt.D, dev).eval()
    critic.trunk.requires_grad_(False); critic.head.requires_grad_(True)       # the denoiser copy is frozen; only the head is refit
    print(f"critic mode {critic.mode}: training CFRL-SVG-{critic.mode.upper()}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    copt = torch.optim.AdamW(critic.head.parameters(), lr=a.critic_lr)
    loader = rt.loader(cfg.data_path, a.prompts, shuffle=True); it_data = iter(loader)
    K, c_sig, L, D = a.steps, rt.c_sig, rt.L, rt.D
    t_grid = uniform_grid(K, dev); consts = step_constants(t_grid, a.gamma)   # alpha_k, t_k and the re-noised time t~_k of every step
    k_lo, k_hi = [int(x) for x in a.window.split(":")]; assert 2 <= k_lo <= k_hi <= K - 1
    buf = {"y": [], "xh": [], "gm": [], "r": []}                             # replay buffer: y_{k_hi}, xhat_{k_hi-1}, response mask, reward

    def next_batch():
        nonlocal it_data
        try: return next(it_data)
        except StopIteration: it_data = iter(loader); return next(it_data)

    # ---- the three operations of one sampler step (see sampler.py for the chain)
    def renoise(z, k, cond, cmask):
        """y_k = alpha_k z_{k-1} + sigma_k eps on the response positions (prompt positions stay clean)."""
        alpha = consts["alpha"][k - 1].item()
        return restore_cond(alpha * z + (1.0 - alpha) * c_sig * torch.randn_like(z), cond, cmask)

    def fwd(y, k, x_pred, cond, cmask):
        """The denoiser call of step k at the re-noised state y (time t~_k, self-conditioning input x_pred).
        Returns (z_k, xhat_k): the state after the step and the new estimate."""
        t_back, t_k = consts["t_back"][k - 1].item(), consts["t_k"][k - 1].item()
        v, x_new = _forward_sample(z=y, t_batch=torch.full((y.shape[0],), t_back, device=dev), x_pred_prev=x_pred, model=model, config=cfg,
                                   cfg_scale=a.cfg_scale, self_cond_cfg_scale=1.0, cond_seq=cond, cond_seq_mask=cmask)
        return y + (t_k - t_back) * v, x_new

    def init_state(cond, cmask):
        """z_0 = Gaussian noise of scale c_sigma on the response positions; the first estimate is zero."""
        z = restore_cond(torch.randn((cond.shape[0], L, D), device=dev) * c_sig, cond, cmask)
        return z, restore_cond(torch.zeros_like(z), cond, cmask)

    def time_of(k, n):
        """The critic reads a state at the same time the denoiser would: the re-noised time t~_k."""
        return torch.full((n,), consts["t_back"][k - 1].item(), device=dev)

    @torch.no_grad()
    def buffer_rollouts():
        """Fresh prompts rolled to the end and verified; their state s_{k_hi} goes into the replay buffer.
        Returns the batch's success rate (a free training-progress signal)."""
        model.eval()
        ids, cond, cmask = rt.encode_batch(next_batch()); z, x_pred = init_state(cond, cmask); captured = None
        for k in range(1, K):
            y = renoise(z, k, cond, cmask)
            if k == k_hi: captured = (y.cpu(), x_pred.cpu())                        # s_k = (y_k, xhat_{k-1})
            z, x_pred = fwd(y, k, x_pred, cond, cmask)
        t_prev = t_grid[K - 1].item()                                                # deterministic last step, then decode (argmax)
        v, _ = _forward_sample(z=z, t_batch=torch.full((z.shape[0],), t_prev, device=dev), x_pred_prev=x_pred, model=model, config=cfg,
                               cfg_scale=a.cfg_scale, self_cond_cfg_scale=1.0, cond_seq=cond, cond_seq_mask=cmask)
        tokens = decode_logits(model, z + (1.0 - t_prev) * v, cfg).argmax(-1)
        r = task_rewards(a.task, rt.prompt_texts(ids, cmask), rt.response_texts(tokens, cmask))
        buf["y"].append(captured[0]); buf["xh"].append(captured[1]); buf["gm"].append((1.0 - cmask).cpu()); buf["r"].append(r)
        while sum(len(x) for x in buf["r"]) > a.buffer:                               # keep the newest states only
            for q in buf: buf[q].pop(0)
        model.train()
        return r.mean().item()

    def critic_steps(n):
        """n minibatch steps on the buffer (head parameters only). The loss is the paper's critic loss: pooled-logit
        BCE plus, for the 2D critic, the BCE of every per-position reading against the trajectory's reward."""
        Yb, XHb, GMb, Rb = (torch.cat(buf[q]) for q in ("y", "xh", "gm", "r"))
        for _ in range(n):
            sub = torch.randperm(len(Rb))[: a.critic_batch]
            loss = critic.loss(Yb[sub].to(dev), time_of(k_hi, len(sub)), GMb[sub].to(dev), XHb[sub].to(dev), Rb[sub].to(dev), per_position=True)
            copt.zero_grad(); loss.backward(); copt.step()
        return loss.item()

    @torch.no_grad()
    def critic_auc():
        """AUC of the pooled logit against the reward on the newest buffer states."""
        Yb, XHb, GMb, Rb = (torch.cat(buf[q])[-a.auc_recent:] for q in ("y", "xh", "gm", "r"))
        scores = torch.cat([critic(Yb[i:i + 64].to(dev), time_of(k_hi, len(Yb[i:i + 64])), GMb[i:i + 64].to(dev), XHb[i:i + 64].to(dev)).cpu()
                            for i in range(0, len(Rb), 64)])
        return auc(scores, Rb)

    t0 = time.time()
    for it in range(1, a.iters + 1):
        frac = (it - 1) / max(1, a.iters - 1)                                            # cosine decay of the actor's learning rate
        for g in opt.param_groups: g["lr"] = a.lr_final + (a.lr - a.lr_final) * 0.5 * (1 + math.cos(math.pi * frac))

        # ---- actor: one random step k of the window; gradient through the denoiser call at s_{k-1} only
        ids, cond, cmask = rt.encode_batch(next_batch()); z, x_pred = init_state(cond, cmask)
        k = int(torch.randint(k_lo, k_hi + 1, (1,)))
        with torch.no_grad():
            for j in range(1, k - 1):                                                 # steps 1..k-2 without gradients -> z_{k-2}, xhat_{k-2}
                z, x_pred = fwd(renoise(z, j, cond, cmask), j, x_pred, cond, cmask)
        z_prev, x_hat_prev = fwd(renoise(z, k - 1, cond, cmask), k - 1, x_pred, cond, cmask)   # the call at s_{k-1}, WITH gradients -> z_{k-1}, xhat_{k-1}
        y_k = renoise(z_prev, k, cond, cmask)                                         # y_k depends on theta through z_{k-1}
        V = critic(y_k, time_of(k, y_k.shape[0]), 1.0 - cmask, x_hat_prev)           # pooled logit at s_k = (y_k, xhat_{k-1}); both inputs carry gradients
        loss = -V.mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

        # ---- critic: fresh rollouts into the buffer, head refit, periodic AUC check
        rate = buffer_rollouts(); closs = critic_steps(a.critic_steps); boosted = ""
        if it % a.auc_every == 0:
            cur = critic_auc(); boosted = f" AUC={cur:.2f}"
            if cur == cur and cur < a.auc_floor:                                      # (cur == cur: AUC defined, both outcomes present)
                critic_steps(a.extra_steps); boosted += f" < {a.auc_floor}: +{a.extra_steps} head steps"
        print(f"[{it}] k={k} V={V.mean().item():.3f} batch reward={100 * rate:.1f}% critic loss={closs:.3f}{boosted} ({time.time() - t0:.0f}s)", flush=True)
        if it % a.save_every == 0:
            path = save_weights(model, a.out_dir, it); save_critic(critic, os.path.join(a.out_dir, f"critic_{it}.pt"))
            print("saved", path, flush=True)


if __name__ == "__main__":
    main()
