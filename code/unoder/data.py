"""Paired slices; no intensity normalization or clipping is applied here."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

class PairedSlices(Dataset):
    def __init__(self, root, manifest, allow_legacy_pickle=False):
        self.root = Path(root).resolve()
        self.files = []
        self.allow_legacy_pickle = allow_legacy_pickle
        for line in Path(manifest).read_text().splitlines():
            if not line.strip():
                continue
            path = (self.root / line.strip()).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError("Manifest paths must remain under data root")
            if path.suffix not in (".npz", ".npy") or not path.is_file():
                raise ValueError(f"Missing or unsupported sample: {path.name}")
            self.files.append(path)
        if not self.files:
            raise ValueError("Empty manifest")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        if path.suffix == ".npy":
            if not self.allow_legacy_pickle:
                raise ValueError("Legacy object NPY needs --allow-legacy-pickle; use trusted data only")
            pair = np.load(path, allow_pickle=True).item()
        else:
            with np.load(path, allow_pickle=False) as data:
                pair = {k: data[k] for k in ("in_img", "out_img")}
        result = []
        for key in ("in_img", "out_img"):
            image = np.asarray(pair[key], dtype=np.float32)
            if image.ndim != 2 or not np.isfinite(image).all():
                raise ValueError("Each slice must be a finite 2D array")
            if image.shape != (256, 256):
                image = np.asarray(Image.fromarray(image).resize((256, 256), Image.Resampling.LANCZOS))
            result.append(torch.from_numpy(np.array(image, copy=True)).unsqueeze(0))
        return tuple(result)
