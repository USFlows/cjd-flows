"""Trains a small TarFlow-like transformer flow with Gaussian noise augmentation.

The data are random smooth images, only there to make the script self-contained;
replace ``images`` by your own tensor of shape ``(N, C, H, W)`` scaled to
``[-1, 1]``. Run with ``python examples/transformer_flow.py``.
"""

import torch

from cjd_flows import TransformerFlow, fit
from cjd_flows.train import NoiseAugmentation, tweedie_denoise

torch.manual_seed(0)

# toy images: smooth random fields in [-1, 1]
images = torch.nn.functional.avg_pool2d(torch.randn(512, 1, 18, 18), 3, stride=1)[..., :16, :16]
images = (images / images.abs().max()).clamp(-1, 1)

flow = TransformerFlow(
    (1, 16, 16),
    patch_size=4,  # 4 x 4 = 16 tokens of 16 features
    blocks=4,  # alternating autoregression direction
    embed_dim=64,
    depth=2,
    scale=True,  # zero-sum (volume preserving) per-token log-scales
)

# TarFlow trains on noisy data (sigma ~ 0.05 for pixels in [-1, 1]) ...
sigma = 0.05
fit(flow, images, epochs=2, batch_size=64, lr=1e-3, noise=NoiseAugmentation("gaussian", sigma=sigma))

# ... and denoises samples with one score-based (Tweedie) step.
flow.eval()
with torch.no_grad():
    noisy = flow.sample((8,))
samples = tweedie_denoise(flow, noisy, sigma=sigma)
print(samples.shape)  # (8, 1, 16, 16)
print(flow.log_abs_det())  # one constant for all inputs: only GlobalScale changes the volume
