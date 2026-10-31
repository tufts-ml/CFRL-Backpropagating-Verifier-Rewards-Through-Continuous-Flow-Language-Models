"""The stochastic sampler of ELF written as a Markov chain, with everything the RL variants need.

Notation follows the paper. With a uniform time grid t_0 = 0 < ... < t_K = 1 and churn gamma, step k
(k = 1..K-1) does three things:
    re-noise   y_k   = alpha_k * z_{k-1} + sigma_k * eps_k,      alpha_k = 1 - gamma (t_k - t_{k-1}),  sigma_k = (1 - alpha_k) c_sigma
    estimate   xhat_k = d_theta(y_k, t~_k, xhat_{k-1}, c),          t~_k = alpha_k * t_{k-1}
    step       z_k   = y_k + (t_k - t~_k) * v_k,                   v_k = (xhat_k - y_k) / (1 - t~_k)
The last step (k = K) is deterministic, and the decoder head turns z_K into tokens.
Given s_{k-1} = (y_{k-1}, xhat_{k-2}), the re-noised state y_k is Gaussian with mean alpha_k z_{k-1} and
covariance sigma_k^2 I on the response positions: that Gaussian is the policy of CFRL-GRR, and the same
chain, differentiated through one step, is the transition model of CFRL-SVG.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from utils.sampling_utils import _forward_sample, restore_cond   # ELF port


def uniform_grid(K, device):
    return torch.linspace(0.0, 1.0, K + 1, device=device)


def step_constants(t_grid, gamma):
    """Per-step constants for k = 1..K-1 (index k-1): alpha_k, t_{k-1}, t_k and the re-noised time t~_k."""
    K = t_grid.shape[0] - 1
    t_prev, t_k = t_grid[:K - 1], t_grid[1:K]
    alpha = 1.0 - gamma * (t_k - t_prev)
    assert (alpha > 0).all(), "gamma * step >= 1 would replace the state by pure noise (use gamma < K)"
    return {"alpha": alpha, "t_prev": t_prev, "t_k": t_k, "t_back": alpha * t_prev}


def decode_logits(model, z, config):
    """Decoder head: per-position vocabulary logits (B, L, V) of the final embeddings z."""
    B = z.shape[0]
    t = torch.full((B,), 1.0, dtype=z.dtype, device=z.device)
    sc = torch.full((B,), 1.0, dtype=z.dtype, device=z.device) if config.num_self_cond_cfg_tokens > 0 else None
    z_in = torch.cat([z, torch.zeros_like(z)], dim=-1) if config.self_cond_prob > 0 else z
    _, logits = model(z_in, t, deterministic=True, self_cond_cfg_scale=sc, decoder_step_active=True)
    return logits.float()


@dataclass
class Trajectory:
    """One batch of rollouts, stored on the CPU. ys[k] is y_k (ys[0] is the initial noise), x_prevs[k-1] is
    the self-conditioning input xhat_{k-1} fed to the call at y_k, tokens are the sampled response tokens."""
    t_grid: torch.Tensor
    gamma: float
    ys: torch.Tensor          # (K, B, L, D) bf16
    x_prevs: torch.Tensor     # (K-1, B, L, D) bf16
    tokens: torch.Tensor      # (B, L)
    gen_mask: torch.Tensor    # (B, L): 1 on response positions
    cond: torch.Tensor        # (B, L, D) bf16 prompt embeddings
    cmask: torch.Tensor       # (B, L): 1 on prompt positions


@torch.no_grad()
def rollout(model, config, t_grid, gamma, cond, cmask, cfg_scale=2.0, sample_tokens=True):
    """Run the chain once for a batch of prompts and record it. Tokens are sampled from the decoder
    (needed by CFRL-GRR); with sample_tokens=False they are the argmax (evaluation)."""
    device, dtype = cond.device, cond.dtype
    B, L, D = cond.shape
    c_sig = config.denoiser_noise_scale
    consts = step_constants(t_grid, gamma)
    K = t_grid.shape[0] - 1
    fwd = dict(model=model, config=config, cfg_scale=cfg_scale, self_cond_cfg_scale=1.0, cond_seq=cond, cond_seq_mask=cmask)

    # z_0: Gaussian noise of scale c_sigma on the response positions; prompt positions hold the prompt embeddings throughout
    z = restore_cond(torch.randn((B, L, D), dtype=dtype, device=device) * c_sig, cond, cmask)
    x_pred = restore_cond(torch.zeros_like(z), cond, cmask)          # first self-conditioning input: zero
    ys, x_prevs = [z.clone()], []
    for k in range(1, K):                                                # stochastic steps 1..K-1
        alpha, t_back, t_k = consts["alpha"][k - 1].item(), consts["t_back"][k - 1].item(), consts["t_k"][k - 1].item()
        y = restore_cond(alpha * z + (1.0 - alpha) * c_sig * torch.randn_like(z), cond, cmask)   # re-noise: y_k ~ N(alpha_k z_{k-1}, sigma_k^2 I)
        x_prevs.append(x_pred.clone())                                   # xhat_{k-1}, the self-conditioning input of this call
        v, x_pred = _forward_sample(z=y, t_batch=torch.full((B,), t_back, dtype=dtype, device=device), x_pred_prev=x_pred, **fwd)
        z = y + (t_k - t_back) * v                                      # partial step from the re-noised state towards the estimate
        ys.append(y.clone())
    t_prev = t_grid[K - 1].item()                                              # final deterministic step (no re-noising) ...
    v, x_pred = _forward_sample(z=z, t_batch=torch.full((B,), t_prev, dtype=dtype, device=device), x_pred_prev=x_pred, **fwd)
    z = z + (1.0 - t_prev) * v
    logits = decode_logits(model, z, config)                                   # ... and the decoder head
    tokens = torch.distributions.Categorical(logits=logits).sample() if sample_tokens else logits.argmax(-1)
    cpu = lambda t: t.detach().cpu()
    return Trajectory(t_grid=cpu(t_grid), gamma=gamma, ys=cpu(torch.stack(ys)).to(torch.bfloat16),
                      x_prevs=cpu(torch.stack(x_prevs)).to(torch.bfloat16), tokens=cpu(tokens),
                      gen_mask=cpu(1.0 - cmask), cond=cpu(cond).to(torch.bfloat16), cmask=cpu(cmask))


def flow_logp(model, config, traj, ks, device, cfg_scale=2.0):
    """log p_theta(y_k | s_{k-1}) for the stored transitions k in `ks` (each in 2..K-1), with gradients.
    The denoiser is re-evaluated at the stored (y_{k-1}, t~_{k-1}, xhat_{k-2}) to rebuild the mean
    alpha_k z_{k-1}; the quadratic Gaussian term is summed over response positions (constants dropped).
    Returns (n_k, B)."""
    consts = step_constants(traj.t_grid.to(device), traj.gamma)
    dtype = next(model.parameters()).dtype
    n, B = ks.shape[0], traj.ys.shape[1]
    y_prev, y_cur = traj.ys[ks - 1].to(device, dtype), traj.ys[ks].to(device, dtype)
    x_prev = traj.x_prevs[ks - 2].to(device, dtype)
    cond, cmask = traj.cond.to(device, dtype), traj.cmask.to(device, dtype)
    flat = lambda t: t.reshape(n * B, *t.shape[2:])
    cond_f = cond.unsqueeze(0).expand(n, -1, -1, -1).reshape(n * B, *cond.shape[1:])
    cmask_f = cmask.unsqueeze(0).expand(n, -1, -1).reshape(n * B, -1)
    t_back_prev, t_at_prev = consts["t_back"][ks - 2].to(dtype), consts["t_k"][ks - 2].to(dtype)
    alpha_k = consts["alpha"][ks - 1].to(dtype)
    sigma_k = ((1.0 - alpha_k) * config.denoiser_noise_scale).float()
    # one batched denoiser call for all (k, rollout) pairs at the stored (y_{k-1}, t~_{k-1}, xhat_{k-2}) -> z_{k-1} under the current theta
    v, _ = _forward_sample(model=model, z=flat(y_prev), t_batch=t_back_prev.repeat_interleave(B).to(device), x_pred_prev=flat(x_prev),
                           config=config, cfg_scale=cfg_scale, self_cond_cfg_scale=1.0, cond_seq=cond_f, cond_seq_mask=cmask_f)
    z_prev = flat(y_prev) + (t_at_prev - t_back_prev).repeat_interleave(B).to(device).reshape(n * B, 1, 1) * v
    mu = alpha_k.repeat_interleave(B).reshape(n * B, 1, 1).to(device) * z_prev          # mean of the Gaussian that produced y_k
    # log N(y_k; mu, sigma_k^2 I) up to constants: -||y_k - mu||^2 / (2 sigma_k^2), per position, summed over response positions
    q = -((flat(y_cur).float() - mu.float()) ** 2).sum(-1) / (2.0 * sigma_k.repeat_interleave(B).reshape(-1, 1).to(device) ** 2)
    return (q.reshape(n, B, -1) * traj.gen_mask.to(device).unsqueeze(0)).sum(-1)


def decoder_logp(model, config, traj, device, cfg_scale=2.0):
    """log pi_theta(w_i | s_K) of the sampled tokens, with gradients: replay the last stochastic state through
    the final denoiser call, the deterministic last step and the decoder head. Returns (B, L), 0 off the response."""
    consts = step_constants(traj.t_grid.to(device), traj.gamma)
    dtype = next(model.parameters()).dtype
    K = traj.t_grid.shape[0] - 1
    y, x_prev = traj.ys[K - 1].to(device, dtype), traj.x_prevs[K - 2].to(device, dtype)
    cond, cmask = traj.cond.to(device, dtype), traj.cmask.to(device, dtype)
    B = y.shape[0]
    fwd = dict(model=model, config=config, cfg_scale=cfg_scale, self_cond_cfg_scale=1.0, cond_seq=cond, cond_seq_mask=cmask)
    t_back, t_km1 = consts["t_back"][K - 2].item(), consts["t_k"][K - 2].item()
    v, x_pred = _forward_sample(z=y, t_batch=torch.full((B,), t_back, dtype=dtype, device=device), x_pred_prev=x_prev, **fwd)   # call at s_{K-1}
    z = y + (t_km1 - t_back) * v                                                                                           # z_{K-1}
    v, _ = _forward_sample(z=z, t_batch=torch.full((B,), t_km1, dtype=dtype, device=device), x_pred_prev=x_pred, **fwd)   # deterministic last step
    z = z + (1.0 - t_km1) * v                                                                                              # z_K
    logp = F.log_softmax(decode_logits(model, z, config), dim=-1)
    return logp.gather(-1, traj.tokens.to(device).unsqueeze(-1)).squeeze(-1) * traj.gen_mask.to(device)
