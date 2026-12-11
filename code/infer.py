"""Apply trained encoder/ODE/decoder weights to one finite 2D NPY slice."""
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from unoder.models import UNODER


def load_components(model, directory, device):
    for name in ('encoder', 'odefunc', 'decoder'):
        state = torch.load(directory/f'best_{name}.pth', map_location=device, weights_only=True)
        state = {k.removeprefix('module.'): v for k, v in state.items()}
        getattr(model, name).load_state_dict(state, strict=True)
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    if a.output.exists():
        p.error('Output already exists')
    image = np.load(a.input, allow_pickle=False).astype(np.float32)
    if image.ndim != 2 or not np.isfinite(image).all():
        p.error('Expected a finite 2D numeric NPY array')
    if image.shape != (256, 256):
        image = np.array(Image.fromarray(image).resize((256, 256), Image.Resampling.LANCZOS), copy=True)
    model = load_components(UNODER().to(a.device), a.weights, a.device).eval()
    with torch.no_grad():
        output = model(torch.from_numpy(image)[None, None].to(a.device))[0, 0].cpu().numpy()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('wb') as f:
        np.save(f, output)

if __name__ == '__main__':
    main()
