"""Shared helpers for CFRL: configuration, tokenizer and T5 encoder, the ELF denoiser, checkpoint I/O,
prompt encoding, response decoding and the task verifiers (rewards).

Every script in this package starts with `from cfrl.common import Runtime` and builds one Runtime from a
task config.  The ELF port lives in ../elf and uses top-level imports (modules.*, utils.*, configs.*),
so its directory is put on sys.path here once.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "elf"))

import torch                                            # noqa: E402
import numpy as np                                      # noqa: E402
from transformers import AutoTokenizer                  # noqa: E402
from configs.config import load_config_from_yaml        # noqa: E402  (ELF port)
from modules.t5_encoder import get_encoder              # noqa: E402
from modules.model import ELF_models                    # noqa: E402
from utils.data_utils import load_dataset_split, get_dataloader, get_pad_token_id  # noqa: E402
from utils.encoder_utils import encode_text             # noqa: E402
from utils.generation_utils import shift_left, mask_after_eos  # noqa: E402

TASKS = ("countdown", "game24", "sudoku", "kk")


# ----------------------------------------------------------------------------- config / runtime
def load_config(path):
    """Load an ELF task config (configs/*.yml). Relative data paths are resolved from the release root."""
    cfg = load_config_from_yaml(path if os.path.isabs(path) else os.path.join(ROOT, path))
    for key in ("data_path", "eval_data_path"):
        v = getattr(cfg, key, None)
        if v and not os.path.isabs(v):
            setattr(cfg, key, os.path.join(ROOT, v))
    return cfg


class Runtime:
    """Tokenizer, frozen T5 encoder and the constants every script needs."""

    def __init__(self, config, device=None):
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name or config.encoder_model_name)
        self.pad_id = get_pad_token_id(self.tokenizer, config.pad_token)
        self.eos_id = self.tokenizer.eos_token_id
        self.enc_cfg, self.encoder = get_encoder(config.encoder_model_name, torch.float32)
        self.encoder = self.encoder.to(self.device).eval().requires_grad_(False)
        self.D = self.enc_cfg.d_model                     # embedding dimension d (512 for t5-small)
        self.L = config.max_length                        # sequence length (prompt + response)
        self.gen_len = config.max_length - config.max_input_length
        self.c_sig = config.denoiser_noise_scale          # noise scale c_sigma of ELF

    def build_model(self, gradient_checkpointing=False):
        """A fresh ELF denoiser with the architecture of the config (weights random until load_weights)."""
        cfg = self.config
        return ELF_models[cfg.model](
            text_encoder_dim=self.D, max_length=cfg.max_length, attn_drop=0.0, proj_drop=0.0,
            num_time_tokens=cfg.num_time_tokens, num_self_cond_cfg_tokens=cfg.num_self_cond_cfg_tokens,
            vocab_size=self.tokenizer.vocab_size, num_model_mode_tokens=cfg.num_model_mode_tokens,
            bottleneck_dim=cfg.bottleneck_dim, gradient_checkpointing=gradient_checkpointing).to(self.device)

    def loader(self, path, batch_size, shuffle, drop_last=True, num_workers=2):
        ds = load_dataset_split(path)
        return get_dataloader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, drop_last=drop_last,
                              max_seq_length=self.config.max_length, pad_token_id=self.pad_id,
                              max_input_seq_length=self.config.max_input_length, distributed=False)

    @torch.no_grad()
    def encode_batch(self, batch):
        """Prompt embeddings. Returns input_ids (B, L) long, cond (B, L, D) and cond_mask (B, L) with 1 on prompt positions."""
        ids = torch.from_numpy(np.array(batch["input_ids"])).to(self.device).long()
        enc_mask = torch.from_numpy(np.array(batch["encoder_attention_mask"])).to(self.device).float()
        cmask = torch.from_numpy(np.array(batch["cond_seq_mask"])).to(self.device).float()
        cond = encode_text(input_ids=ids, attention_mask=enc_mask, encoder=self.encoder,
                           latent_mean=self.config.latent_mean, latent_std=self.config.latent_std)
        return ids, cond, cmask

    def prompt_texts(self, input_ids, cmask):
        cl = cmask.to(torch.int32).sum(1)
        return [self.tokenizer.decode(input_ids[i, :int(cl[i])].cpu().numpy(), skip_special_tokens=True) for i in range(input_ids.shape[0])]

    def response_texts(self, tokens, cmask):
        """Decoded token ids (B, L) -> response strings: drop the prompt prefix, cut at the first EOS."""
        cl = cmask.to(torch.int32).sum(1)                                   # prompt length of each sample
        ids = shift_left(tokens.to(cmask.device), cl, 0)[:, :self.gen_len]  # keep the response positions only
        ids = mask_after_eos(ids, eos_token_id=self.eos_id, pad_token_id=self.pad_id)
        return [self.tokenizer.decode(ids[i].cpu().numpy(), skip_special_tokens=True) for i in range(ids.shape[0])]


# ----------------------------------------------------------------------------- checkpoints
def load_weights(model, path):
    """Load ELF weights from a checkpoint saved by ELF (TrainState dict with params/ema_params1) or by this
    package (weights only). EMA weights are preferred when present. Returns the stored step, if any."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "ema_params1" in ckpt and ckpt["ema_params1"]:
        sd = ckpt["ema_params1"]
    elif "params" in ckpt:
        sd = ckpt["params"]
    else:
        sd = ckpt
    model.load_state_dict(sd)
    return ckpt.get("step") if isinstance(ckpt, dict) else None


def save_weights(model, out_dir, step):
    """Weights-only checkpoint, readable by load_weights and by ELF's `init_params_from`."""
    os.makedirs(out_dir, exist_ok=True)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    path = os.path.join(out_dir, f"checkpoint_{step}")
    torch.save({"params": sd, "ema_params1": sd, "step": step}, path)
    return path


# ----------------------------------------------------------------------------- rewards (verifiers)
def task_rewards(task, prompts, responses):
    """Exact 0/1 reward of each response, computed by the task's program verifier from the prompt text.
    Game24 uses the Countdown verifier with its target 24."""
    out = []
    if task in ("countdown", "game24"):
        from cfrl.tasks.countdown import step_rewards
        for c, h in zip(prompts, responses):
            try:
                lhs, t = c.split("->"); nums = [int(x) for x in lhs.split()]; tgt = int(t.strip())
                out.append(step_rewards(nums, tgt, h)[1]["correct"])
            except Exception:
                out.append(0.0)
    elif task == "sudoku":
        from cfrl.tasks.sudoku import from_spaced, verifier_reward
        for c, h in zip(prompts, responses):
            out.append(verifier_reward(from_spaced(c), from_spaced(h))["valid"])
    elif task == "kk":
        from cfrl.tasks.kk import sts_from_condition, verify
        for c, h in zip(prompts, responses):
            try:
                n, sts = sts_from_condition(c); out.append(verify(n, sts, h))
            except Exception:
                out.append(0.0)
    else:
        raise ValueError(f"unknown task {task}")
    return torch.tensor(out, dtype=torch.float32)
