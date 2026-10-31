#!/usr/bin/env python
"""Held-out evaluation with ELF's own sampler, scored by the task verifier.

The held-out prompts are split by index: even = validation (checkpoint selection), odd = test (reported).
  one checkpoint:   python cfrl/evaluate.py --task countdown --config configs/countdown.yml --checkpoint PATH
  checkpoint selection over a run:  ... --run_dir RUN_DIR   (every checkpoint_* is evaluated; the one with the
                    best validation accuracy, ties to the earlier one, is selected and its test accuracy reported)
Sampler: --steps 64 --gamma 56 is the deployment sampler of the paper (--gamma 0 gives the ODE sampler);
Sudoku uses --steps 32 --gamma 28. Classifier-free guidance 2 throughout.
The sampler is stochastic, so the accuracy of a fixed checkpoint varies with the noise seed by about one point on
2,000 prompts; --seeds 0,1,2,3,4 (the default) averages over seeds and also reports the spread.
"""
import argparse, glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from cfrl.common import TASKS, Runtime, load_config, load_weights, task_rewards
from configs.config import SamplingConfig                                   # ELF port
from utils.sampling_utils import get_sampling_steps
from utils.generation_utils import _generate_samples_single_batch, _dlm_decode_batch


@torch.no_grad()
def generate_and_score(rt, model, a, seed):
    """Accuracy per prompt (0/1 array indexed by dataset position) under the requested sampler, for one noise seed."""
    cfg, dev = rt.config, rt.device
    sc = SamplingConfig(sampling_method="sde" if a.gamma > 0 else "ode", num_sampling_steps=[a.steps], cfgs=[a.cfg_scale],
                        self_cond_cfg_scales=[1.0], time_schedule="uniform", sde_gamma=a.gamma)
    loader = rt.loader(cfg.eval_data_path, a.batch, shuffle=False, drop_last=False, num_workers=0)
    gen = torch.Generator(device="cpu").manual_seed(seed); torch.manual_seed(seed)       # initial noise on the CPU generator, step noise on the device
    correct, done = [], 0
    for batch in loader:                                                    # dataset order = prompt index, which the split protocol relies on
        ids, cond, cmask = rt.encode_batch(batch)
        t_steps = get_sampling_steps(n_steps=a.steps, time_schedule="uniform", P_mean=cfg.denoiser_p_mean, P_std=cfg.denoiser_p_std, device=dev, dtype=torch.float32)
        z = (torch.randn((cond.shape[0], cfg.max_length, rt.D), generator=gen) * cfg.denoiser_noise_scale).to(dev)
        latent = _generate_samples_single_batch(model=model, generator=gen, z=z, t_steps=t_steps, cond_seq=cond, cond_seq_mask=cmask,
                                                config=cfg, sampling_config=sc, cfg_scale=a.cfg_scale, self_cond_cfg_scale=1.0)
        tokens = _dlm_decode_batch(z=latent, model=model, t_final_val=t_steps[-1].item(), config=cfg, self_cond_cfg_scale=1.0)
        correct.append(task_rewards(a.task, rt.prompt_texts(ids, cmask), rt.response_texts(tokens, cmask)))
        done += cond.shape[0]
        if a.n and done >= a.n: break
    return torch.cat(correct).numpy()[: a.n or None]


def summarize(per_seed):
    """Accuracy (%) on all held-out prompts and on the two index-parity halves (even = validation, used for selection;
    odd = test, reported), averaged over the noise seeds; `sd` is the spread of the test accuracy across seeds."""
    out = {"n": int(len(per_seed[0])), "seeds": len(per_seed)}
    for name, sel in (("full", slice(None)), ("val", slice(0, None, 2)), ("test", slice(1, None, 2))):
        vals = [100 * c[sel].mean() for c in per_seed]
        out[name] = float(np.mean(vals))
    out["sd"] = float(np.std([100 * c[1::2].mean() for c in per_seed])) if len(per_seed) > 1 else 0.0
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=TASKS, required=True); p.add_argument("--config", required=True)
    p.add_argument("--checkpoint"); p.add_argument("--run_dir", help="directory with checkpoint_* files (selection on the validation half)")
    p.add_argument("--steps", type=int, default=64); p.add_argument("--gamma", type=float, default=56.0); p.add_argument("--cfg_scale", type=float, default=2.0)
    p.add_argument("--batch", type=int, default=250); p.add_argument("--n", type=int, default=0, help="evaluate only the first n prompts (0 = all)")
    p.add_argument("--seeds", default="0,1,2,3,4", help="noise seeds of the sampler; the accuracy is averaged over them"); p.add_argument("--out", help="write the results as JSON here")
    a = p.parse_args()
    assert bool(a.checkpoint) != bool(a.run_dir), "give --checkpoint or --run_dir"
    rt = Runtime(load_config(a.config)); model = rt.build_model().eval()
    paths = [a.checkpoint] if a.checkpoint else sorted(glob.glob(os.path.join(a.run_dir, "checkpoint_*")), key=lambda s: int(re.search(r"checkpoint_(\d+)", s).group(1)))
    results = {}
    for path in paths:
        load_weights(model, path); model.eval()
        results[path] = summarize([generate_and_score(rt, model, a, int(s)) for s in a.seeds.split(",")])
        r = results[path]; print(f"{path}: full {r['full']:.1f}  val {r['val']:.1f}  test {r['test']:.1f} (sd {r['sd']:.1f} over {r['seeds']} seeds, n={r['n']})", flush=True)
    if a.run_dir:
        best = max(paths, key=lambda q: (results[q]["val"], -int(re.search(r"checkpoint_(\d+)", q).group(1))))
        results["selected"] = {"checkpoint": best, "test": results[best]["test"]}
        print(f"selected {best} by validation accuracy: test {results[best]['test']:.1f}", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
