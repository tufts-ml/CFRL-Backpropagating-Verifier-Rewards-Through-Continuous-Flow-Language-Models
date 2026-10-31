"""The critic V_phi of CFRL-SVG: a copy of the ELF denoiser as feature extractor plus a small MLP head.

The copy reads the same input as the denoiser call at step k, (y_k, t~_k, xhat_{k-1}, c), and returns one
feature vector h_i per position. The head f_phi (d+1 -> 256 -> 64 -> 1, GELU; the extra input is the time)
turns features into logits of the success probability:
    2D critic: one reading r_{k,i} = f_phi(h_i, t) per position, pooled by the mean over response positions
    1D critic: the head is applied once, to the mean of the features over response positions
Both are trained with binary cross-entropy (BCE) against the 0/1 reward of the trajectory the state came from:
    pre-training (pretrain_critic.py): BCE of the pooled logit only (the first term of the paper's critic loss);
    on-line refit during RL (train_svg.py): for the 2D critic, the mean of the pooled-logit BCE and the per-position
    BCE averaged over response positions, i.e. every reading r_{k,i} is also fitted to the trajectory's outcome
    (both terms of the paper's critic loss). For the 1D critic all readings equal the pooled logit, so the two
    coincide and the refit is the plain pooled BCE.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Critic(nn.Module):
    """trunk: an ELF model (a copy of the task-SFT denoiser); d_emb: its output dimension d; mode: "2d" or "1d".
    Gradients w.r.t. the INPUT state flow through the trunk even when its parameters are frozen, which is what the
    actor of CFRL-SVG needs; during RL only the head's parameters are updated."""
    def __init__(self, trunk, d_emb, mode="2d"):
        super().__init__()
        assert mode in ("1d", "2d")
        self.trunk, self.mode = trunk, mode
        self.head = nn.Sequential(nn.Linear(d_emb + 1, 256), nn.GELU(), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))

    def features(self, y, t, xh):
        """Position features h (B, L, D) of the denoiser copy at (y, t) with self-conditioning input xh."""
        z_in = torch.cat([y, xh], dim=-1)                                   # ELF's input: state and self-conditioning estimate, concatenated
        sc = torch.ones(y.shape[0], device=y.device, dtype=y.dtype)           # self-conditioning guidance scale 1 (as in sampling)
        feats, _ = self.trunk(z_in, t, deterministic=True, self_cond_cfg_scale=sc)   # the copy's output embeddings (B, L, D); decoder logits unused
        return feats

    def readings(self, y, t, gen_mask, xh):
        """Per-position logits (B, L). For the 1D critic every position carries the same scalar."""
        h = self.features(y, t, xh)
        gm = gen_mask.to(h.dtype).unsqueeze(-1)
        if self.mode == "1d":
            pooled = (h * gm).sum(1) / gm.sum(1).clamp(min=1)
            return self.head(torch.cat([pooled, t.view(-1, 1)], -1)).expand(-1, h.shape[1])
        tt = t.view(-1, 1, 1).expand(-1, h.shape[1], 1)
        return self.head(torch.cat([h, tt], -1)).squeeze(-1)

    def forward(self, y, t, gen_mask, xh):
        """Pooled logit V_phi(s_k) (B,): mean of the readings over response positions."""
        r = self.readings(y, t, gen_mask, xh)
        return (r * gen_mask).sum(1) / gen_mask.sum(1).clamp(min=1)

    def loss(self, y, t, gen_mask, xh, reward, per_position=False):
        """Critic loss on a batch of states with the 0/1 rewards of their trajectories.
        per_position=False: BCE of the pooled logit (critic pre-training).
        per_position=True:  mean of that pooled BCE and the BCE of every per-position reading against the same
                            reward, averaged over response positions (on-line refit of the 2D critic during RL).
                            For the 1D critic the readings are the pooled logit, so this is the pooled BCE again."""
        r = self.readings(y, t, gen_mask, xh)                                                  # (B, L)
        pooled = (r * gen_mask).sum(1) / gen_mask.sum(1).clamp(min=1)                         # V_phi(s_k)
        loss_pooled = F.binary_cross_entropy_with_logits(pooled, reward)
        if not per_position or self.mode == "1d":
            return loss_pooled
        target = reward.unsqueeze(1).expand_as(r)
        loss_pos = (F.binary_cross_entropy_with_logits(r, target, reduction="none") * gen_mask).sum() / gen_mask.sum().clamp(min=1)
        return 0.5 * (loss_pooled + loss_pos)


def save_critic(critic, path):
    torch.save({"head": critic.head.state_dict(), "trunk": critic.trunk.state_dict(), "mode": critic.mode}, path)


def load_critic(path, trunk, d_emb, device):
    """Load a critic saved by save_critic (or by the research code: pool_first=True means the 1D critic)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    mode = ck.get("mode") or ("1d" if ck.get("pool_first", False) else "2d")
    critic = Critic(trunk, d_emb, mode=mode).to(device)
    critic.trunk.load_state_dict(ck["trunk"])
    critic.head.load_state_dict(ck["head"])
    return critic


def auc(scores, labels):
    """Area under the ROC curve of `scores` for the binary `labels` (probability that a random positive
    scores above a random negative); NaN if one class is missing."""
    pos, neg = scores[labels > 0.5], scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    d = pos.unsqueeze(1) - neg.unsqueeze(0)
    return ((d > 0).float().mean() + 0.5 * (d == 0).float().mean()).item()
