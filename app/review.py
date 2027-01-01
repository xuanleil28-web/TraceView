"""Independent Exp292-M review. Nothing here adjusts the primary verdict or masks."""
import numpy as np
import torch
from torch import nn
from PIL import Image
from safetensors.torch import load_file

from review_geometry import describe_peak


class PixelHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.BatchNorm2d(1152), nn.Conv2d(1152, 64, 1, bias=False),
            nn.BatchNorm2d(64), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Conv2d(128, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48), nn.GELU(), nn.Conv2d(48, 1, 1),
        )

    def forward(self, x):
        a = self.enc(x)
        norm = (a - a.mean((2, 3), keepdim=True)) / (a.var((2, 3), keepdim=True) + 0.03).sqrt()
        return self.head(torch.cat((a, norm), 1))[:, 0]


class Reviewer:
    def __init__(self, path):
        state = load_file(str(path))
        self.heads = []
        for seed in (292, 293):
            model = PixelHead()
            prefix = f"{seed}."
            model.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
            self.heads.append(model.cuda().eval())

    @torch.inference_mode()
    def predict(self, image, tokens):
        if min(image.size) < 64:
            return {"available": False, "reason": "too_small"}
        image392 = image.resize((392, 392), Image.Resampling.BICUBIC)
        # Match the reference NHWC batch stride before the mixed-precision patch embedding.
        batch = np.asarray(image392)[None].copy()
        x = torch.as_tensor(batch, device="cuda").permute(0, 3, 1, 2).float()
        a = tokens(x)
        # Replicate the quantized token bank used during training and calibration.
        peak = a.float().abs().amax(-1, keepdim=True).clamp_min(0.0001)
        q = (a * 127.0 / peak).round().clamp(-127, 127).to(torch.int8)
        v = (q.float() * (peak / 127).half().float()).transpose(1, 2).reshape(1, 1152, 28, 28)
        logits = torch.stack([model(v) for model in self.heads]).mean(0).flatten()
        if not torch.isfinite(logits).all():
            return {"available": False, "reason": "invalid_score"}
        return describe_peak(float(logits.topk(4).values.mean()), int(logits.argmax()), *image.size)
