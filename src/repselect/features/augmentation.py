"""PCA-only rotation matching torchvision RandomRotation(degrees=(0,345)).
Source SubspaceAD uses T.RandomRotation on original PIL before A1 resize.
Deterministic per image/rotation avoids re-randomizing other training features
when the greedy selector evaluates a new candidate.
"""
import hashlib
from pathlib import Path
import numpy as np


def stable_rotation_seed(image_digest, repeat_index, base_seed):
    text = f'{image_digest}:{repeat_index}:{base_seed}'.encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], 'little') % (2**31)


def rotated_pil(path, image_digest, repeat_index, base_seed=42):
    import torch
    from PIL import Image
    from torchvision.transforms import RandomRotation
    with Image.open(path) as im:
        rgb = im.convert('RGB')
        # Torch's own RandomRotation samples uniform angle (0,345), resamples PIL nearest,
        # PIL fill=0; matching 3rd-stage transformation implementation, not its RNG order.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(stable_rotation_seed(image_digest, repeat_index, base_seed))
            out = RandomRotation(degrees=(0, 345))(rgb)
    return out


class AugmentedFeatureCache:
    """Only called by PCA StatsRepository; original FeatureCache stays unchanged."""
    def __init__(self, base_cache, config):
        self.base_cache = base_cache
        self.config = config
        self.memo_path = base_cache.root / ('pca_rotate_' + _aug_key(config))
        self.memo_path.mkdir(parents=True, exist_ok=True)

    def get(self, record):
        return self.base_cache.get(record)

    def get_rotation(self, record, repeat_index):
        import os
        import numpy as np
        p = self.memo_path / f'{record.digest}_rot{repeat_index:03}.npy'
        if not p.is_file():
            if self.base_cache.extractor is None:
                from .extractor import OfflineFeatureExtractor
                self.base_cache.extractor = OfflineFeatureExtractor(self.config)
            pil = rotated_pil(record.path, record.digest, repeat_index,
                              int(self.config['augmentation'].get('seed',42)))
            a = np.asarray(self.base_cache.extractor.extract_pil(pil), dtype=np.float32)
            if a.ndim != 2 or a.shape[1] != 1024 or not np.isfinite(a).all():
                raise ValueError(f'Invalid rotated DINO output {a.shape} for {record.id}')
            tmp = p.with_suffix('.partial.npy')
            np.save(tmp, a)
            os.replace(tmp, p)
        return np.load(p, mmap_mode='r', allow_pickle=False)

    def prune_if_unaccepted(self, record):
        """Bound disk use for many rejected Trial PCA candidates."""
        if self.config['augmentation'].get('cache_policy', 'accepted_only') != 'accepted_only':
            return
        for p in self.memo_path.glob(record.digest + '_rot*.npy'):
            p.unlink(missing_ok=True)



def _aug_key(config):
    aug = config['augmentation']
    code_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    data = f"{aug.get('method')}:{aug.get('count')}:{aug.get('seed')}:torchvision_RandomRotation_0_345:{code_digest}"
    return hashlib.sha256(data.encode()).hexdigest()[:14]
