"""Portable single-device training entry point extracted from the experiment notebook."""
import argparse
import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from unoder.models import UNODER, MultiScaleDiscriminator
from unoder.data import PairedSlices
from unoder.losses import reconstruction_loss, adversarial_loss, discriminator_loss


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--train-list', type=Path, required=True)
    p.add_argument('--val-list', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--allow-legacy-pickle', action='store_true')
    a = p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        p.error('Output must be new or empty; prevents overwriting a previous run')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    train = PairedSlices(a.data_root, a.train_list, a.allow_legacy_pickle)
    val = PairedSlices(a.data_root, a.val_list, a.allow_legacy_pickle)
    # Manifests use case/scan/slice.npz; case identity is the first path component.
    train_cases = {f.relative_to(train.root).parts[0] for f in train.files}
    val_cases = {f.relative_to(val.root).parts[0] for f in val.files}
    if train_cases & val_cases:
        p.error('Training and validation cases must be disjoint')
    train_loader = DataLoader(train, batch_size=a.batch_size, shuffle=True, num_workers=a.workers)
    val_loader = DataLoader(val, batch_size=a.batch_size, num_workers=a.workers)
    model = UNODER().to(a.device)
    discriminator = MultiScaleDiscriminator().to(a.device)
    opt_g = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(.5, .999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=1e-4, betas=(.5, .999))
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / 'config.json').write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, indent=2))
    best_psnr = -float('inf')
    with (a.output / 'history.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'train_generator_loss', 'train_discriminator_loss', 'val_loss', 'val_psnr_dB'])
        writer.writeheader()
        for epoch in range(1, a.epochs + 1):
            model.train(); discriminator.train()
            g_total = d_total = 0.
            for x, y in train_loader:
                x, y = x.to(a.device), y.to(a.device)
                opt_d.zero_grad(set_to_none=True)
                with torch.no_grad():
                    fake = model(x)
                d_loss = discriminator_loss(discriminator, y, fake)
                d_loss.backward(); opt_d.step()
                opt_g.zero_grad(set_to_none=True)
                # Keep the separate decoder call used in the original training loop.
                from torchdiffeq import odeint
                z = odeint(model.odefunc, model.encoder(x), x.new_tensor([0., 1.]), method='rk4')[-1]
                pred = model.decoder(z)
                loss = reconstruction_loss(pred, y) + .05 * adversarial_loss(discriminator, model.decoder(z))
                loss.backward(); opt_g.step()
                g_total += loss.item(); d_total += d_loss.item()
            row = dict(epoch=epoch, train_generator_loss=g_total/len(train_loader), train_discriminator_loss=d_total/len(train_loader), val_loss='', val_psnr_dB='')
            if epoch % 2 == 0 or epoch == a.epochs:
                model.eval(); discriminator.eval()
                val_loss = val_psnr = 0.
                with torch.no_grad():
                    for x, y in val_loader:
                        x, y = x.to(a.device), y.to(a.device)
                        prediction = model(x)
                        val_loss += reconstruction_loss(prediction, y).item()
                        mse = (prediction-y).square().flatten(1).mean(1)
                        val_psnr += (10*torch.log10(1./(mse+1e-8))).mean().item()
                row.update(val_loss=val_loss/len(val_loader), val_psnr_dB=val_psnr/len(val_loader))
                if row['val_psnr_dB'] >= best_psnr:
                    best_psnr = row['val_psnr_dB']
                    for name in ['encoder', 'odefunc', 'decoder']:
                        torch.save(getattr(model, name).state_dict(), a.output/f'best_{name}.pth')
            torch.save({'epoch': epoch, 'model': model.state_dict(), 'discriminator': discriminator.state_dict(), 'optimizer_G': opt_g.state_dict(), 'optimizer_D': opt_d.state_dict()}, a.output/'last.pt')
            writer.writerow(row); f.flush()
            print(row, flush=True)

if __name__ == '__main__':
    main()
