#!/usr/bin/env python
"""States for critic pre-training: roll out the task-SFT policy, verify the decoded responses, and store the
re-noised state y_k and the self-conditioning input xhat_{k-1} at the steps in --store_ks, each labelled
with the trajectory's 0/1 reward. Shardable: run --num_shards jobs with --shard 0..N-1.

Table 1: Countdown 64k rollouts under gamma4@16, steps 1,2,4,6,8,10,12,14; Sudoku 32k under gamma28@32,
steps 1,6,12,18,24; K&K 32k under gamma56@64, steps 1,8,16,24,32,40,48; Game24 16k under gamma56@64,
steps 1,8,16,32,48 (8 rollouts per prompt, so that groups of one prompt can be ranked).
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from cfrl.common import TASKS, Runtime, load_config, load_weights, task_rewards
from cfrl.sampler import uniform_grid, rollout


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=TASKS, required=True); p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True); p.add_argument("--out", required=True, help="output .pt of this shard")
    p.add_argument("--num_rollouts", type=int, default=500, help="rollouts in this shard")
    p.add_argument("--shard", type=int, default=0); p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--steps", type=int, default=16); p.add_argument("--gamma", type=float, default=4.0)
    p.add_argument("--store_ks", default="1,2,4,6,8,10,12,14"); p.add_argument("--group", type=int, default=8)
    p.add_argument("--batch", type=int, default=8, help="prompts per forward pass"); p.add_argument("--cfg_scale", type=float, default=2.0)
    a = p.parse_args()

    rt = Runtime(load_config(a.config)); cfg, dev = rt.config, rt.device
    model = rt.build_model(); load_weights(model, a.checkpoint); model.eval()
    from utils.data_utils import load_dataset_split, get_dataloader
    ds = load_dataset_split(cfg.data_path)
    order = np.random.RandomState(1234).permutation(len(ds))                  # shard-disjoint prompts
    n_prompts = a.num_rollouts // a.group
    idx = order[np.arange(a.shard * n_prompts, (a.shard + 1) * n_prompts) % len(order)]
    loader = get_dataloader(ds.select(idx), batch_size=a.batch, shuffle=False, num_workers=2, drop_last=False,
                            max_seq_length=cfg.max_length, pad_token_id=rt.pad_id, max_input_seq_length=cfg.max_input_length, distributed=False)
    torch.manual_seed(1000 + a.shard)
    t_grid = uniform_grid(a.steps, dev); ks = [int(x) for x in a.store_ks.split(",")]
    Y, XH, M, Rw = [], [], [], []
    for batch in loader:
        ids, cond, cmask = rt.encode_batch(batch)
        rep = lambda t: t.repeat_interleave(a.group, dim=0)
        traj = rollout(model, cfg, t_grid, a.gamma, rep(cond), rep(cmask), cfg_scale=a.cfg_scale, sample_tokens=False)
        prompts = [c for c in rt.prompt_texts(ids, cmask) for _ in range(a.group)]
        Rw.append(task_rewards(a.task, prompts, rt.response_texts(traj.tokens, rep(cmask))))
        # state s_k = (y_k, xhat_{k-1}) at every stored step k (x_prevs[k-1] is the estimate fed to the call at y_k)
        Y.append(traj.ys[ks]); XH.append(traj.x_prevs[[max(k - 1, 0) for k in ks]]); M.append(traj.cmask)
        print(f"shard {a.shard}: {sum(len(r) for r in Rw)}/{a.num_rollouts}", flush=True)
    res = {"y": torch.cat(Y, 1), "xh": torch.cat(XH, 1), "cond_mask": torch.cat(M), "reward": torch.cat(Rw),
           "store_ks": ks, "t_grid": t_grid.cpu(), "gamma": a.gamma, "group": a.group}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); torch.save(res, a.out)
    print(f"saved {tuple(res['y'].shape)} states to {a.out}; reward rate {res['reward'].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
