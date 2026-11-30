"""Class-wise MVTec-style initial/validation/reference and flat class-wise candidates.
No image is modified. All splits are checked for byte-identical overlaps.
"""
import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
GOOD_LABELS = {'verified_good', 'dataset_good'}

@dataclass(frozen=True)
class ImageRecord:
    id: str
    class_name: str
    path: str
    split: str
    label: str
    source: str
    digest: str


def images_at(root):
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted((p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXTS
                   and '.ipynb_checkpoints' not in p.parts), key=lambda p: str(p))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def discover_classes(c):
    root = Path(c['data']['candidate_root']).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f'Candidate root missing: {root}')
    requested = c['data'].get('classes', 'auto')
    classes = sorted(p.name for p in root.iterdir() if p.is_dir()) if requested == 'auto' else list(requested)
    if not classes:
        raise ValueError(f'No candidate classes under {root}')
    return classes


def load_label_manifest(path):
    if not path:
        return {}
    if not Path(path).is_file():
        raise FileNotFoundError(f'Label manifest missing: {path}')
    labels = {}
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            rel = (row.get('image_path') or '').replace('\\', '/').lstrip('./')
            if not rel or rel in labels:
                raise ValueError(f'Manifest image_path missing or duplicated: {rel}')
            label = (row.get('label_status') or 'unknown').strip()
            if label not in GOOD_LABELS | {'unknown', 'confirmed_abnormal'}:
                raise ValueError(f'Invalid label_status={label} for {rel}')
            labels[rel] = {'label': label, 'source': row.get('source', 'manifest')}
    return labels


def build_class_records(c, cls, manifest=None):
    manifest = manifest if manifest is not None else load_label_manifest(c['data'].get('label_manifest'))
    data = c['data']
    paths = {
        'initial': Path(data['initial_train_root']) / cls / data.get('initial_subdir', 'train/good'),
        'candidate': Path(data['candidate_root']) / cls,
    }
    if data.get('reference_good_root'):
        paths['reference'] = Path(data['reference_good_root']) / cls / data.get('reference_subdir', 'good')
    if data.get('validation_good_root'):
        paths['validation'] = Path(data['validation_good_root']) / cls / data.get('validation_good_subdir', 'val/good')
    mode = c.get('selection',{}).get('mode', 'coverage_gate')
    needs_rgood = mode in ('two_stage','coverage_gate','random_gate')
    if needs_rgood and ('reference' not in paths or not paths['reference'].is_dir()):
        raise FileNotFoundError(f'{cls}: PCA Improvement Gate needs independent R_good under {paths.get("reference")}')
    if not paths['candidate'].is_dir():
        raise FileNotFoundError(f'Candidate directory missing: {paths["candidate"]}')
    records = {'initial': [], 'candidate': [], 'reference': [], 'validation': []}
    global_digests = {}
    for split, root in paths.items():
        rows = []
        for p in images_at(root):
            rel = p.relative_to(root).as_posix()
            image_id = f'{split}:{cls}/{rel}'
            digest = sha256_file(p)
            if digest in global_digests:
                previous = global_digests[digest]
                if previous.split != split:
                    raise ValueError(f'DATA LEAKAGE: duplicate image across {previous.split} and {split}: '
                                     f'{previous.path} / {p}')
                continue
            if split == 'candidate':
                meta = manifest.get(f'{cls}/{rel}', {})
                label = meta.get('label', 'verified_good' if data.get('assume_candidates_verified_good', False) else 'unknown')
                source = meta.get('source', 'candidate_folder')
            else:
                label, source = 'dataset_good', split
            rec = ImageRecord(image_id, cls, str(p.resolve()), split, label, source, digest)
            rows.append(rec)
            global_digests[digest] = rec
        records[split] = rows
    if not records['candidate']:
        raise ValueError(f'No candidate images for class={cls}')
    if needs_rgood and len(records['reference']) < int(c.get('stage2',{}).get('min_reference_images', 1)):
        raise ValueError(f'{cls}: R_good has fewer than min_reference_images')
    return records
