#!/usr/bin/env python
"""Critic pre-training (Algorithm 1, Require): fit the denoiser copy and the head on the stored states of the
task-SFT policy with BCE against the trajectory reward. Denoiser copy at --trunk_lr, head at --lr; the epoch
with the best held-out field score is kept. The field score is the mean over stored steps (except the first)
of half the Pearson correlation between the minimum per-position reading and the reward plus half the
within-group Spearman correlation between the pooled reading and the reward.

Table 1: 12 epochs on Countdown and Sudoku, 10 on K&K, 6 on Game24; batch 64; --mode 2d or 1d.
"""
import argparse, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from cfrl.common import Runtime, load_config, load_weights
from cfrl.critic import Critic, save_critic
from cfrl.sampler import step_constants


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if np.std(ra) > 0 and np.std(rb) > 0 else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True); p.add_argument("--checkpoint", required=True, help="task-SFT checkpoint copied into the critic")
    p.add_argument("--data_glob", required=True, help="shards written by collect_rollouts.py"); p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=["1d", "2d"], default="2d")
    p.add_argument("--epochs", type=int, default=12); p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--trunk_lr", type=float, default=1e-5)
    p.add_argument("--val_n", type=int, default=4000, help="held-out states (last ones) for epoch selection")
    p.add_argument("--seed", type=int, default=0, help="seed of the head initialisation and minibatch order")
    a = p.parse_args(); torch.manual_seed(a.seed)

    rt = Runtime(load_config(a.config)); dev = rt.device
    trunk = rt.build_model(); load_weights(trunk, a.checkpoint)
    critic = Critic(trunk, rt.D, mode=a.mode).to(dev).train()
    shards = [torch.load(f, map_location="cpu", weights_only=False) for f in sorted(glob.glob(a.data_glob))]
    Y = torch.cat([s["y"] for s in shards], 1); XH = torch.cat([s["xh"] for s in shards], 1)
    GM = 1.0 - torch.cat([s["cond_mask"] for s in shards]); R = torch.cat([s["reward"] for s in shards])
    ks, G = shards[0]["store_ks"], shards[0]["group"]
    consts = step_constants(shards[0]["t_grid"], shards[0]["gamma"])
    t_back = [consts["t_back"][k - 1].item() for k in ks]                         # time input of the stored state at step k
    S, N = Y.shape[0], Y.shape[1]
    vn = (a.val_n // G) * G; tr, va = torch.arange(N - vn), torch.arange(N - vn, N)
    print(f"{N} rollouts x {S} steps {ks}; reward rate {R.mean():.3f}; {len(tr)} train / {len(va)} held-out", flush=True)
    opt = torch.optim.AdamW([{"params": critic.head.parameters(), "lr": a.lr}, {"params": critic.trunk.parameters(), "lr": a.trunk_lr}])

    def batch_tensors(j, sub):
        return (Y[j, sub].to(dev, torch.float32), torch.full((len(sub),), t_back[j], device=dev), GM[sub].to(dev), XH[j, sub].to(dev, torch.float32))

    best, best_state = -1e9, None
    for ep in range(a.epochs):
        critic.train(); order = tr[torch.randperm(len(tr))]
        for i in range(0, len(order), a.batch):
            sub = order[i:i + a.batch]; j = int(torch.randint(S, (1,)))                 # one random stored step per minibatch: the critic learns every time t~_k
            loss = critic.loss(*batch_tensors(j, sub), R[sub].to(dev))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0); opt.step()
        critic.eval(); scores, msg = [], []
        with torch.no_grad():
            for j in range(S):
                P = torch.cat([torch.sigmoid(critic.readings(*batch_tensors(j, va[i:i + a.batch]))).cpu() for i in range(0, len(va), a.batch)])
                gm = GM[va]; rv = R[va].numpy()
                mean_s = ((P * gm).sum(1) / gm.sum(1).clamp(min=1)).numpy()
                min_s = torch.where(gm > 0.5, P, torch.ones_like(P)).min(1).values.numpy()
                sp = [spearman(mean_s[g:g + G], rv[g:g + G]) for g in range(0, len(va), G) if rv[g:g + G].std() > 1e-6]
                score = 0.5 * float(np.corrcoef(min_s, rv)[0, 1]) + 0.5 * float(np.mean(sp))
                if j > 0: scores.append(score)
                msg.append(f"k={ks[j]}: pearson(mean)={np.corrcoef(mean_s, rv)[0, 1]:.3f} within-group spearman={np.mean(sp):.3f}")
        score = float(np.mean(scores))
        print(f"[epoch {ep}] field score {score:.4f}\n  " + "\n  ".join(msg), flush=True)
        if score > best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}
    critic.load_state_dict(best_state)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); save_critic(critic, a.out)
    print(f"saved {a.out} (best field score {best:.4f})", flush=True)


if __name__ == "__main__":
    main()
