"""Dataset auto-download, paper-faithful preprocessing, and fast cached batch loading.

Small/medium datasets (<= 16 GB uncompressed) are stored as uint8 .npy arrays and memory-mapped
(or preloaded to GPU VRAM). Large 256x256 datasets like LSUN Bedroom are stored as resized JPEGs
to stay within disk limits.
"""
from concurrent.futures import ThreadPoolExecutor
import glob
from multiprocessing import Pool
import os

import numpy as np
from PIL import Image
import torch

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.webp')
KAGGLE_HINTS = {
    'celeba': ('celeba',),
    'celeba_hq': ('celeba-hq', 'celebahq', 'celeba_hq'),
    'bedroom': ('bedroom', 'lsun'),
    'cifar10': ('cifar',),
    'mnist': ('mnist',),
    'fashionmnist': ('fashion',),
}
HF_SOURCES = {
    'celeba': (('flwrlabs/celeba', None), ('nielsr/CelebA-faces', None)),
    'celeba_hq': (('korexyz/celeba-hq-256x256', None), ('mattymchen/celeba-hq', None)),
    'bedroom': (('pcuenq/lsun-bedrooms', None),),
}
MAX_NPY_BYTES = 16 * 1024 ** 3


def default_cache_dir():
    if os.path.isdir('/kaggle'):
        return '/kaggle/temp/ddpm_cache'
    return os.path.join('data', 'cache')


def cache_path(cfg, cache_dir=None, split='train'):
    base_dir = cache_dir or default_cache_dir()
    suffix = f'_{cfg.max_images}' if (cfg.max_images and split == 'train') else ''
    split_tag = '' if split == 'train' else f'_{split}'
    return os.path.join(base_dir, f'{cfg.dataset}_{cfg.image_size}{suffix}{split_tag}.npy')


def jpg_cache_dir(cfg, cache_dir=None, split='train'):
    return cache_path(cfg, cache_dir, split=split)[:-4] + '_jpg'


def resolve_cache(cfg, cache_dir=None, split='train'):
    npy = cache_path(cfg, cache_dir, split=split)
    if os.path.exists(npy):
        return 'npy', npy
    jdir = jpg_cache_dir(cfg, cache_dir, split=split)
    if os.path.isdir(jdir):
        return 'jpg', jdir
    return None, npy


def _has_images(path, minimum):
    count = 0
    for _, _, names in os.walk(path):
        count += sum(n.lower().endswith(IMAGE_EXTS) for n in names)
        if count >= minimum:
            return True
    return False


def find_kaggle_source(dataset, root='/kaggle/input', max_depth=3):
    hints = KAGGLE_HINTS.get(dataset, (dataset,))
    for depth in range(1, max_depth + 1):
        for path in sorted(glob.glob(os.path.join(root, *['*'] * depth))):
            if not os.path.isdir(path) or not any(h in os.path.basename(path).lower() for h in hints):
                continue
            if dataset in ('cifar10', 'mnist', 'fashionmnist') or _has_images(path, 1000):
                return path
    return None


def _list_images(source):
    files = []
    for dirpath, _, names in os.walk(source):
        files += [os.path.join(dirpath, n) for n in names if n.lower().endswith(IMAGE_EXTS)]
    return sorted(files)


def _process_pil(img, dataset, size):
    img = img.convert('RGB')
    if dataset == 'celeba' and img.size == (178, 218):
        # StyleGAN CelebA face crop around (cx=89, cy=121)
        img = img.crop((25, 57, 153, 185))
    elif img.width != img.height:
        side = min(img.size)
        left, top = (img.width - side) // 2, (img.height - side) // 2
        img = img.crop((left, top, left + side, top + side))
    if img.size != (size, size):
        img = img.resize((size, size), Image.LANCZOS)
    return img


def _load_image_chw(job):
    path, dataset, size = job
    try:
        with Image.open(path) as img:
            img = _process_pil(img, dataset, size)
            return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)
    except OSError:
        return None


def _save_jpg_job(job):
    src, dst, dataset, size = job
    try:
        with Image.open(src) as img:
            img = _process_pil(img, dataset, size)
            img.save(dst, format='JPEG', quality=95)
        return True
    except OSError:
        return False


def _build_from_folder(cfg, source, out, workers):
    files = _list_images(source)
    if not files:
        raise FileNotFoundError(f'No images found under {source}')
    if cfg.max_images and len(files) > cfg.max_images:
        keep = np.random.RandomState(cfg.seed).choice(len(files), cfg.max_images, replace=False)
        files = [files[i] for i in np.sort(keep)]
    print(f'[data] {len(files)} images from {source}', flush=True)

    est_bytes = len(files) * 3 * cfg.image_size * cfg.image_size
    if est_bytes > MAX_NPY_BYTES:
        jdir = out[:-4] + '_jpg'
        tmp_dir = jdir + '.tmp'
        os.makedirs(tmp_dir, exist_ok=True)
        jobs = ((f, os.path.join(tmp_dir, f'{i:07d}.jpg'), cfg.dataset, cfg.image_size) for i, f in enumerate(files))
        with Pool(workers) as pool:
            for i, _ in enumerate(pool.imap(_save_jpg_job, jobs, chunksize=64)):
                if (i + 1) % 20000 == 0:
                    print(f'[data] {i + 1}/{len(files)}', flush=True)
        os.replace(tmp_dir, jdir)
        return jdir

    tmp = out + '.tmp'
    shape = (len(files), 3, cfg.image_size, cfg.image_size)
    array = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.uint8, shape=shape)
    n = 0
    jobs = ((f, cfg.dataset, cfg.image_size) for f in files)
    with Pool(workers) as pool:
        for i, img in enumerate(pool.imap(_load_image_chw, jobs, chunksize=64)):
            if img is not None:
                array[n] = img
                n += 1
            if (i + 1) % 20000 == 0:
                print(f'[data] {i + 1}/{len(files)}', flush=True)
    array.flush()
    if n == len(files):
        os.replace(tmp, out)
    else:
        print(f'[data] skipped {len(files) - n} unreadable files')
        with open(out + '.part', 'wb') as f:
            np.save(f, array[:n])
        os.replace(out + '.part', out)
        os.remove(tmp)
    return out


def _build_from_hf(cfg, cache_dir):
    """Auto-download CelebA / CelebA-HQ / LSUN Bedroom from Hugging Face Hub."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            f"Auto-downloading '{cfg.dataset}' requires `datasets`. Install with: pip install datasets"
        ) from exc

    ds_dict = None
    last_err = None
    for repo_id, config_name in HF_SOURCES[cfg.dataset]:
        try:
            print(f'[data] downloading {repo_id} from Hugging Face...', flush=True)
            ds_dict = load_dataset(repo_id, config_name)
            break
        except Exception as err:
            last_err = err
            print(f'[data] failed {repo_id}: {err}', flush=True)
    if ds_dict is None:
        raise RuntimeError(f"Could not download dataset '{cfg.dataset}'") from last_err

    train_split = 'train' if 'train' in ds_dict else next(iter(ds_dict))
    test_split = 'test' if 'test' in ds_dict else ('validation' if 'validation' in ds_dict else None)

    def write_hf_split(ds, out_path, limit=0):
        n_total = len(ds) if not limit else min(len(ds), limit)
        img_col = 'image' if 'image' in ds.column_names else next(
            c for c in ds.column_names if 'img' in c.lower() or 'image' in c.lower()
        )
        est_bytes = n_total * 3 * cfg.image_size * cfg.image_size
        if est_bytes > MAX_NPY_BYTES:
            jdir = out_path[:-4] + '_jpg'
            tmp_dir = jdir + '.tmp'
            os.makedirs(tmp_dir, exist_ok=True)
            for i in range(n_total):
                pil = _process_pil(ds[i][img_col], cfg.dataset, cfg.image_size)
                pil.save(os.path.join(tmp_dir, f'{i:07d}.jpg'), format='JPEG', quality=95)
                if (i + 1) % 20000 == 0:
                    print(f'[data] {i + 1}/{n_total}', flush=True)
            os.replace(tmp_dir, jdir)
            return jdir

        tmp = out_path + '.tmp'
        array = np.lib.format.open_memmap(
            tmp, mode='w+', dtype=np.uint8, shape=(n_total, 3, cfg.image_size, cfg.image_size)
        )
        for i in range(n_total):
            pil = _process_pil(ds[i][img_col], cfg.dataset, cfg.image_size)
            array[i] = np.asarray(pil, dtype=np.uint8).transpose(2, 0, 1)
            if (i + 1) % 20000 == 0:
                print(f'[data] {i + 1}/{n_total}', flush=True)
        array.flush()
        os.replace(tmp, out_path)
        return out_path

    train_out = write_hf_split(ds_dict[train_split], cache_path(cfg, cache_dir, 'train'), cfg.max_images)
    if test_split is not None:
        write_hf_split(ds_dict[test_split], cache_path(cfg, cache_dir, 'test'), limit=5000)
    return train_out


def _build_from_torchvision(cfg, source, out, split='train'):
    from torchvision import datasets
    cls = {
        'cifar10': datasets.CIFAR10,
        'mnist': datasets.MNIST,
        'fashionmnist': datasets.FashionMNIST,
    }[cfg.dataset]
    root = source or 'data'
    is_train = (split == 'train')
    try:
        ds = cls(root=root, train=is_train, download=False)
    except RuntimeError:
        ds = cls(root='data', train=is_train, download=True)
    if cfg.dataset == 'cifar10':
        array = np.asarray(ds.data, dtype=np.uint8).transpose(0, 3, 1, 2)
    else:
        array = np.pad(ds.data.numpy(), ((0, 0), (2, 2), (2, 2)))[:, None]
    with open(out + '.tmp', 'wb') as f:
        np.save(f, array)
    os.replace(out + '.tmp', out)


def prepare(cfg, source=None, cache_dir=None, workers=None):
    kind, existing = resolve_cache(cfg, cache_dir, 'train')
    if kind is not None:
        print(f'[data] cache already exists: {existing}', flush=True)
        if cfg.dataset in ('cifar10', 'mnist', 'fashionmnist'):
            test_kind, test_out = resolve_cache(cfg, cache_dir, 'test')
            if test_kind is None:
                _build_from_torchvision(cfg, source, test_out, split='test')
        return existing

    os.makedirs(os.path.dirname(existing), exist_ok=True)
    if source is None and os.path.isdir('/kaggle/input'):
        source = find_kaggle_source(cfg.dataset)

    if cfg.dataset in ('cifar10', 'mnist', 'fashionmnist'):
        _build_from_torchvision(cfg, source, existing, split='train')
        _build_from_torchvision(cfg, source, cache_path(cfg, cache_dir, 'test'), split='test')
        out = existing
    elif source is not None:
        out = _build_from_folder(cfg, source, existing, workers or os.cpu_count())
    elif cfg.dataset in HF_SOURCES:
        out = _build_from_hf(cfg, cache_dir)
    else:
        raise FileNotFoundError(f"Pass --source: no source found for dataset '{cfg.dataset}'")
    print(f'[data] wrote {out}', flush=True)
    return out


def _read_jpg_batch(paths):
    def one(p):
        with Image.open(p) as im:
            return np.asarray(im, dtype=np.uint8).transpose(2, 0, 1)
    with ThreadPoolExecutor(max_workers=min(8, len(paths))) as ex:
        return np.stack(list(ex.map(one, paths)), axis=0)


class ArrayData:
    """Random batches (with replacement) from cached .npy or JPEG folder, returned in [-1, 1]."""

    def __init__(self, cfg, batch_size, device, seed, cache_dir=None, split='train'):
        kind, path = resolve_cache(cfg, cache_dir, split=split)
        if kind is None:
            raise FileNotFoundError(f'{path} not found. Run: python run.py --run {cfg.name} --stage prepare')
        self.kind = kind
        self.batch_size, self.device, self.hflip = batch_size, device, cfg.hflip
        self.rng = np.random.default_rng(seed)
        self.on_device = None
        self.array = None
        self.files = None

        if kind == 'npy':
            self.array = np.load(path, mmap_mode='r')
            expected = (cfg.channels, cfg.image_size, cfg.image_size)
            assert self.array.shape[1:] == expected, f'cache shape {self.array.shape[1:]} != {expected}'
            if device.type == 'cuda' and self.array.nbytes < 4e9:
                self.on_device = torch.from_numpy(np.array(self.array)).to(device)
        else:
            self.files = sorted(glob.glob(os.path.join(path, '*.jpg')))
            assert self.files, f'no JPEGs in {path}'

    def __len__(self):
        return len(self.array) if self.kind == 'npy' else len(self.files)

    def get_batch_uint8(self, indices):
        if self.kind == 'npy':
            return self.array[indices]
        return _read_jpg_batch([self.files[i] for i in indices])

    def next(self):
        idx = np.sort(self.rng.integers(0, len(self), self.batch_size))
        if self.on_device is not None:
            x = self.on_device[torch.from_numpy(idx).to(self.device)]
        else:
            arr = self.get_batch_uint8(idx)
            x = torch.from_numpy(arr).to(self.device, non_blocking=True)
        x = x.float() / 127.5 - 1.0
        if self.hflip:
            flip = torch.rand(x.shape[0], device=self.device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        return x
