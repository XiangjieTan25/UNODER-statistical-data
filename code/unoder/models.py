"""UNODER architecture; original module names retain checkpoint compatibility."""
import torch
from torch import nn
from torchdiffeq import odeint

class ImprovedEncoder(nn.Module):

    def __init__(self, in_channels=1):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1), nn.ReLU(), nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU())

    def forward(self, x):
        return self.encoder(x)

class ConvLatentODEFunc(nn.Module):

    def __init__(self, channels=256):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(channels + 1, channels, 3, padding=1), nn.BatchNorm2d(channels), nn.ReLU(), nn.Conv2d(channels, channels, 3, padding=1), nn.BatchNorm2d(channels), nn.ReLU(), nn.Conv2d(channels, channels, 1))
        self.res_scale = 0.1

    def forward(self, t, z):
        if isinstance(t, torch.Tensor):
            t_val = t.detach()
        else:
            t_val = torch.tensor(t, device=z.device, dtype=z.dtype)
        t_chan = t_val.view(1, 1, 1, 1).expand(z.size(0), 1, z.size(2), z.size(3))
        inp = torch.cat([z, t_chan], dim=1)
        dz = self.net(inp)
        return self.res_scale * dz

class ResidualBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(channels, channels, kernel_size=3, padding=1), nn.BatchNorm2d(channels), nn.PReLU(), nn.Conv2d(channels, channels, kernel_size=3, padding=1), nn.BatchNorm2d(channels))

    def forward(self, x):
        return x + self.block(x)

class ImprovedDecoder(nn.Module):

    def __init__(self, out_channels=1, base_channels=256, num_res_blocks=8):
        super().__init__()
        self.res_blocks = nn.Sequential(*[ResidualBlock(base_channels) for _ in range(num_res_blocks)])
        self.upsample = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1), nn.ReLU(), nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1), nn.ReLU(), nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1), nn.ReLU())
        self.tail = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        res = self.res_blocks(x)
        x = x + res
        x = self.upsample(x)
        out = torch.sigmoid(self.tail(x))
        return out

class UNODER(nn.Module):
    """Single-channel 2D image translation, RK4 integration from t=0 to t=1."""
    def __init__(self):
        super().__init__()
        self.encoder = ImprovedEncoder()
        self.odefunc = ConvLatentODEFunc()
        self.decoder = ImprovedDecoder()

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 1 or any(n % 8 for n in x.shape[-2:]):
            raise ValueError("Expected [batch, 1, height, width], height/width divisible by 8")
        t = x.new_tensor([0., 1.])
        return self.decoder(odeint(self.odefunc, self.encoder(x), t, method="rk4")[-1])


class NLayerDiscriminator(nn.Module):
    """基础 PatchGAN 单尺度判别器（来自 pix2pix 风格）"""

    def __init__(self, in_channels=1, ndf=64, n_layers=3):
        super().__init__()
        kw = 4
        padw = 1
        sequence = [nn.Conv2d(in_channels, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, inplace=True)]
        nf = ndf
        for n in range(1, n_layers):
            nf_prev = nf
            nf = min(nf_prev * 2, 512)
            stride = 2 if n < n_layers - 1 else 1
            sequence += [nn.Conv2d(nf_prev, nf, kernel_size=kw, stride=stride, padding=padw, bias=False), nn.BatchNorm2d(nf), nn.LeakyReLU(0.2, inplace=True)]
        sequence += [nn.Conv2d(nf, 1, kernel_size=kw, stride=1, padding=padw)]
        self.model = nn.Sequential(*sequence)

    def forward(self, x):
        return self.model(x)

class MultiScaleDiscriminator(nn.Module):
    """三个尺度的 PatchGAN（输入在不同尺度下判别）"""

    def __init__(self, in_channels=1, ndf=64, n_layers=3, num_D=3):
        super().__init__()
        self.num_D = num_D
        self.downsample = nn.AvgPool2d(kernel_size=3, stride=2, padding=1, count_include_pad=False)
        for i in range(num_D):
            netD = NLayerDiscriminator(in_channels, ndf, n_layers)
            setattr(self, 'scale' + str(i), netD)

    def singleD_forward(self, model, x):
        return model(x)

    def forward(self, x):
        results = []
        input_downsampled = x
        for i in range(self.num_D):
            model = getattr(self, 'scale' + str(i))
            results.append(self.singleD_forward(model, input_downsampled))
            input_downsampled = self.downsample(input_downsampled)
        return results
