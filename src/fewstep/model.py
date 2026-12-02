"""Loading the official CIFAR-10 DDPM (EMA) U-Net and counting U-Net forward calls."""
import argparse
import hashlib

import numpy as np
import torch
import yaml

from . import paths

paths.add_upstream()


def dict2namespace(config):
    ns = argparse.Namespace()
    for k, v in config.items():
        setattr(ns, k, dict2namespace(v) if isinstance(v, dict) else v)
    return ns


def load_config():
    with open(paths.UPSTREAM / "configs" / "cifar10.yml") as f:
        return dict2namespace(yaml.safe_load(f))


def file_hash(path, algo="sha256"):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def official_betas(config, device):
    """Exactly as runners/diffusion.py: float64 linspace -> float32 tensor on device."""
    from runners.diffusion import get_beta_schedule  # upstream

    betas = get_beta_schedule(
        beta_schedule=config.diffusion.beta_schedule,
        beta_start=config.diffusion.beta_start,
        beta_end=config.diffusion.beta_end,
        num_diffusion_timesteps=config.diffusion.num_diffusion_timesteps,
    )
    return torch.from_numpy(betas).float().to(device)


def load_model(device="cuda", ckpt=None, check_md5=True):
    """Official path for CIFAR-10: models.diffusion.Model + EMA state dict from get_ckpt_path('ema_cifar10')."""
    from models.diffusion import Model  # upstream

    ckpt = paths.CKPT_PATH if ckpt is None else ckpt
    if check_md5:
        md5 = file_hash(ckpt, "md5")
        if md5 != paths.CKPT_MD5:
            raise RuntimeError(f"checkpoint MD5 mismatch: {md5} != {paths.CKPT_MD5}")
    config = load_config()
    model = Model(config)
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()
    for m in model.modules():
        assert not m.training
    return model, config


class CallCounter:
    """Counts sequential (batched) U-Net calls and calls x batch_size."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.calls = 0
        self.image_evals = 0

    def state(self):
        return {"calls": self.calls, "image_evals": self.image_evals}


def make_noise_model_fn(model, counter: CallCounter, autocast_dtype=None):
    """Mirror of the official `model_fn` in runners/diffusion.py (out_channels==3 -> no split), plus counting."""

    def model_fn(x, t, **kwargs):
        counter.calls += 1
        counter.image_evals += x.shape[0]
        if autocast_dtype is not None:
            with torch.autocast("cuda", dtype=autocast_dtype):
                out = model(x, t, **kwargs)
            return out.float()
        return model(x, t, **kwargs)

    return model_fn


def to_uint8(x):
    """Official pipeline: inverse_data_transform (clamp((x+1)/2,0,1)) then torchvision save_image
    quantisation (mul(255).add_(0.5).clamp_(0,255).to(uint8)). Returns NHWC uint8 numpy."""
    x = torch.clamp((x + 1.0) / 2.0, 0.0, 1.0)
    x = x.mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8)
    return x.permute(0, 2, 3, 1).contiguous().cpu().numpy()
