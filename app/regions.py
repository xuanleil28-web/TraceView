"""Dual-scale object selection for TraceView. All masks use the 384 grid."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from safetensors.torch import load_file
from scipy.ndimage import maximum_filter, zoom
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
from assets import WEIGHTS, EXTERNAL


def describe(mask, features):
    ring = maximum_filter(mask, size=9) & ~mask
    if not ring.any():
        ring = ~mask
    if not ring.any():
        ring = mask
    inside = features[:, mask]
    mean = inside.mean(1)
    return np.r_[
        mean,
        inside.max(1),
        inside.std(1),
        mean - features[:, ring].mean(1),
        mean - features.mean((1, 2)),
    ]


def contextualize(x):
    return np.c_[x, x - x.mean(0), x - x.max(0)]


def predict_forest(x, nodes, roots):
    """Traverse all trees for each proposal. Leaves use feature index -2."""
    x = np.asarray(x, np.float32)
    positions = np.broadcast_to(roots, (len(x), len(roots))).copy()
    while True:
        branch = nodes[positions, 0] >= 0
        if not branch.any():
            break
        row, col = np.nonzero(branch)
        paths = nodes[positions[row, col]]
        right = x[row, paths[:, 0].astype(int)] > paths[:, 1]
        positions[row, col] = np.where(right, paths[:, 3], paths[:, 2]).astype(int)
    return nodes[positions, 4].mean(1)


def select(masks, scores, base, core):
    """Return a precise mask and its superset, with a conservative fallback."""
    if not base.any() or not len(masks):
        return base, base, "base"
    g = int(scores.argmax())
    obj = masks[g]
    if scores[g] <= 0.25:
        overlap = 2 * (masks & base).sum((1, 2)) / (masks.sum((1, 2)) + base.sum())
        h = (masks[overlap.argmax()] if overlap.max() > 0 else base) | core
        if h.sum() > 2 * base.sum():
            h = base
        return h, h, "overlap"
    dice = 2 * (masks & obj).sum((1, 2)) / (masks.sum((1, 2)) + obj.sum())
    rival = scores[dice < 0.1].max(initial=0)
    supported = (obj & core).sum() >= 0.1 * obj.sum()
    narrow = scores[g] >= 0.35 and scores[g] - rival >= 0.15 and supported
    wide = obj | core
    return (obj if narrow else wide), wide, ("contour" if narrow else "union")


class Localizer:
    def __init__(self):
        self.detector = maskrcnn_resnet50_fpn_v2(
            weights=None,
            weights_backbone=None,
            min_size=512,
            max_size=512,
            box_score_thresh=0.03,
            box_detections_per_img=25,
        )
        self.detector.load_state_dict(
            torch.load(
                EXTERNAL / "maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth",
                map_location="cpu",
                weights_only=True,
            )
        )
        self.detector.eval().cuda()
        self.w = torch.load(
            EXTERNAL / "dinov2_vits14_pretrain.pth",
            map_location="cuda",
            weights_only=True,
        )
        self.heads = []
        state = load_file(WEIGHTS / "visual.safetensors")
        for name in ("late", "all", "pair"):
            model = nn.Sequential(
                nn.Linear(1152, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(128, 1),
            )
            model.load_state_dict(
                {
                    k.split(".", 1)[1]: v
                    for k, v in state.items()
                    if k.startswith(name + ".")
                }
            )
            self.heads.append(model.cuda().eval())
        with np.load(WEIGHTS / "regions.npz", allow_pickle=False) as f:
            self.forest = dict(f)

    def tokens(self, x):
        """Frozen ViT-S/14. Preserve the training grid offset and intermediate normalization."""
        w = self.w

        def norm(t, name):
            return F.layer_norm(
                t.float(), (384,), w[name + ".weight"], w[name + ".bias"], 1e-6
            )

        def linear(t, name):
            return F.linear(t, w[name + ".weight"], w[name + ".bias"])

        x = (
            x / 255 - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        p = w["pos_embed"]
        g = x.shape[-1] // 14
        pos = F.interpolate(
            p[:, 1:].reshape(1, 37, 37, 384).permute(0, 3, 1, 2),
            scale_factor=(g + 0.1) / 37,
            mode="bicubic",
            align_corners=False,
        )
        with torch.autocast("cuda", dtype=torch.float16):
            x = (
                F.conv2d(
                    x,
                    w["patch_embed.proj.weight"],
                    w["patch_embed.proj.bias"],
                    stride=14,
                )
                .flatten(2)
                .transpose(1, 2)
            )
            x = torch.cat(
                [w["cls_token"] + p[:, :1], x + pos.flatten(2).transpose(1, 2)], 1
            )
            out = []
            for i in range(12):
                k = f"blocks.{i}."
                q, key, value = (
                    linear(norm(x, k + "norm1"), k + "attn.qkv")
                    .reshape(1, -1, 3, 6, 64)
                    .permute(2, 0, 3, 1, 4)
                )
                v = (
                    F.scaled_dot_product_attention(q, key, value)
                    .transpose(1, 2)
                    .reshape_as(x)
                )
                x = x + linear(v, k + "attn.proj") * w[k + "ls1.gamma"]
                x = (
                    x
                    + linear(
                        F.gelu(linear(norm(x, k + "norm2"), k + "mlp.fc1")),
                        k + "mlp.fc2",
                    )
                    * w[k + "ls2.gamma"]
                )
                if i in (2, 7, 11):
                    out.append(F.layer_norm(x[:, 1:], (384,)).half())
        return torch.cat(out, 2)

    def visual(self, img, n):
        b = self.tokens(self.tensor(img, n)[None])
        late = b.clone()
        late[..., :768] = 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = torch.stack(
                [model(late if i == 0 else b) for i, model in enumerate(self.heads)]
            )
        g = n // 14
        return zoom(
            logits.float().reshape(3, g, g).cpu().numpy(),
            (1, 128 / g, 128 / g),
            order=1,
        )

    @staticmethod
    def tensor(img, n):
        a = np.array(img.resize((n, n), Image.Resampling.BILINEAR))
        return torch.from_numpy(a).cuda().permute(2, 0, 1).float()

    @torch.inference_mode()
    def predict(self, img, maps, base, core):
        if not base.any():
            return base, base, "empty"
        raw = self.detector([self.tensor(img, 512) / 255])[0]["masks"]
        if not len(raw):
            return base, base, "base"
        masks = (
            F.interpolate(raw, size=384, mode="bilinear", align_corners=False)[:, 0]
            .cpu()
            .numpy()
            > 0.5
        )
        # Tiny proposals can still contribute to the overlap fallback.
        valid = masks[:, 1::3, 1::3].sum((1, 2)) >= 2
        if not valid.any():
            return select(masks, np.zeros(len(masks)), base, core)
        low = self.visual(img, 448)
        high = self.visual(img, 672)
        p = maps.clip(1e-5, 1 - 1e-5)
        forensic = np.log(p / (1 - p))
        context = []
        vision = []
        for mask in masks[valid, 1::3, 1::3]:
            ring = maximum_filter(mask, 9) & ~mask
            shape = [np.log1p(mask.sum()), ring.sum() / mask.sum()]
            lo = describe(mask, low)
            context.append(np.r_[shape, describe(mask, forensic), lo])
            vision.append(np.r_[lo, describe(mask, high)])
        score = np.zeros(valid.sum())
        for name, values in [("context", context), ("vision", vision)]:
            x = contextualize(np.stack(values))
            if not np.isfinite(x).all():
                raise ValueError("Non-finite region features")
            score += 0.5 * predict_forest(
                x, self.forest[name], self.forest[name + "_roots"]
            )
        if score.max() <= 0.25:
            return select(masks, np.zeros(len(masks)), base, core)
        return select(masks[valid], score, base, core)
