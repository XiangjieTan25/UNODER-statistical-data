import torch
import torch.nn.functional as F
import kornia

def reconstruction_loss(prediction, target):
    return 2. * F.l1_loss(prediction, target) + .1 * (1. - kornia.metrics.ssim(prediction, target, 11).mean())

def discriminator_loss(discriminator, real, fake):
    real_outputs, fake_outputs = discriminator(real), discriminator(fake)
    return sum(F.mse_loss(r, torch.ones_like(r)) + F.mse_loss(f, torch.zeros_like(f))
               for r, f in zip(real_outputs, fake_outputs)) / len(real_outputs)

def adversarial_loss(discriminator, fake):
    outputs = discriminator(fake)
    return sum(F.mse_loss(f, torch.ones_like(f)) for f in outputs) / len(outputs)
