"""Distributed setup, EMA, checkpoints and image grids."""
import datetime
import glob
import os

import torch
import torch.distributed as dist
from torchvision.utils import save_image

from src.config import config_from_dict
from src.gan import build_gan
from src.network import UNet


def setup_distributed():
    """Works both under `torchrun` and as a plain `python` process."""
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
        torch.backends.cudnn.benchmark = True      # input shapes never change
        torch.set_float32_matmul_precision('high')
    elif torch.backends.mps.is_available() and world == 1:
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo',
                                timeout=datetime.timedelta(minutes=60))
    return rank, world, device


def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


@torch.no_grad()
def update_ema(ema_model, model, decay):
    torch._foreach_lerp_([p.data for p in ema_model.parameters()],
                         [p.data for p in model.parameters()], 1 - decay)
    for eb, mb in zip(ema_model.buffers(), model.buffers()):
        eb.copy_(mb)


def save_atomic(obj, path):
    """Never leave a half-written checkpoint if the session is killed."""
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


def find_checkpoint(run_name, out_dir):
    """Newest latest.pt for this run: local output first, then attached Kaggle notebook outputs."""
    paths = glob.glob(os.path.join(out_dir, run_name, 'latest.pt'))
    for depth in range(1, 5):
        pattern = os.path.join('/kaggle/input', *['*'] * depth, run_name, 'latest.pt')
        paths += glob.glob(pattern)
    if not paths:
        return None
    return max(paths, key=lambda p: torch.load(p, map_location='cpu', mmap=True)['step'])


def load_ema_model(checkpoint_path, device):
    """Load the EMA weights (use these for sampling) from latest.pt or an ema_*.pt file."""
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    cfg = config_from_dict(ckpt['config'])
    model = UNet(cfg) if cfg.model_type == 'ddpm' else build_gan(cfg)[0]
    model.load_state_dict(ckpt['ema'])
    return model.to(device).eval(), cfg, ckpt['step']


def save_grid(images, path, nrow=8):
    save_image((images.clamp(-1, 1) + 1) / 2, path, nrow=nrow)
