"""GPU worker. All model code runs in a separate, offline Python process."""

import sys, os, io, time, json, base64
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def offline(event, args):
    if event.startswith("socket.") and event != "socket.__new__":
        raise PermissionError("Network disabled in inference worker")


sys.addaudithook(offline)
os.environ.update(
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    DO_NOT_TRACK="1",
    TORCHDYNAMO_DISABLE="1",
)
from assets import WEIGHTS as S, check, LEGACY, REVIEW
from safetensors.torch import load_file
import backbone as fused
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from nets import Net, Trace, Print, Pool, norm, measure
from PIL import Image, ImageOps
from scipy.special import expit

config = json.loads((HERE / "config.json").read_text())


def load(m, file):
    m.load_state_dict(load_file(str(file)))
    return m.eval().cuda().to(memory_format=torch.channels_last)


def decode(raw):
    with Image.open(io.BytesIO(raw)) as im:
        if (
            im.format not in ("PNG", "JPEG", "WEBP", "BMP")
            or getattr(im, "n_frames", 1) != 1
        ):
            raise ValueError("请选择单帧 PNG、JPEG、WebP 或 BMP 图片。")
        if min(im.size) < 32 or max(im.size) > 16000 or im.width * im.height > 25000000:
            raise ValueError(
                "请使用短边至少 32 像素、最长边不超过 16000 像素且不超过 2500 万像素的图片。"
            )
        im = ImageOps.exif_transpose(im)
        if "A" in im.getbands() or "transparency" in im.info:
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
        return im.convert("RGB")


def png(im):
    stream = io.BytesIO()
    im.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def feat(p):
    x = p.clamp(1e-6, 1 - 1e-6).logit() / 6
    m = x.mean((2, 3), keepdim=True)
    peak = (
        x.flatten(2)
        .topk(max(1, round(x.size(2) * x.size(3) * 0.005)))
        .values.mean(-1)[..., None, None]
    )
    return torch.cat(
        [x, x - m, x - peak, x - F.avg_pool2d(x, 15, 1, 7, count_include_pad=False)], 1
    )


def head():
    return nn.Sequential(
        nn.Conv2d(24, 24, 1),
        nn.SiLU(),
        nn.Conv2d(24, 12, 1),
        nn.SiLU(),
        nn.Conv2d(12, 1, 1),
    )


def encode(p):
    x = p.clamp(1e-6, 1 - 1e-6).logit()
    z = (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 0.05)
    hi = z.flatten(2).topk(82).values.mean(-1)[..., None, None]
    return torch.cat(
        [
            x / 6,
            z.clamp(-6, 6) / 2,
            (z - hi).clip(-12, 6) / 4,
            F.avg_pool2d(z, 31, 1, 15, count_include_pad=False) / 2,
        ],
        1,
    )


def descriptor(m):
    x = m.reshape(6, -1).clip(1e-6, 1 - 1e-6)
    x = np.log(x / (1 - x))
    return np.stack(
        [x.mean(1), x.std(1), *np.percentile(x, [5, 50, 95, 99.5], axis=1)], 1
    ).flatten()


def refine(model, branch, external, residual, detail, witness):
    a, b = branch
    maps = torch.stack([a, b, external, residual, detail, witness])[
        :, ::3, ::3
    ].contiguous()
    vec = descriptor(maps.cpu().numpy())[:18]
    score = float(vec @ model.weight + model.bias)
    x = model.fuser(feat(maps[None]).half().float())
    if score > 0:
        x = (x + model.spatial(encode(maps[None]))) * 0.5
    else:
        x = x - 1.0
    z = F.interpolate(x, scale_factor=3, mode="bilinear", align_corners=False)[0, 0]
    z = F.pad(z[1:, 1:][None, None], (0, 1, 0, 1), "replicate")[0, 0].cpu().numpy()
    if not np.isfinite(z).all() or not np.isfinite(score):
        raise ValueError("Invalid maps")
    return score, z, maps.cpu().numpy()


class Engine:
    def __init__(self):
        check()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA-enabled PyTorch required")
        self.localizer = None
        self.reviewer = None
        if not LEGACY:
            from regions import Localizer

            self.localizer = Localizer()
            if REVIEW.is_file():
                from review import Reviewer
                self.reviewer = Reviewer(REVIEW)
        self.ext = fused.build()
        self.fuser = load(head(), S / "head.safetensors")
        self.spatial = load(head(), S / "spatial.safetensors")
        with np.load(S / "screen.npz") as d:
            self.weight = d["weight"]
            self.bias = float(d["bias"])
        self.aux = load(Net(2), S / "tune6.safetensors")
        self.a, self.b = [load(Net(k), S / f"arm{k}.safetensors") for k in [2, 3]]
        self.trace = load(Trace(), S / "exp27.safetensors")
        self.pr = load(Print(), S / "exp44_ce.safetensors")
        self.heads = [
            [load(Pool(12), S / (name + ".safetensors")) for name in names]
            for names in [
                ["exp41_aux_42", "exp50_full_aux_7", "exp50_full_aux_123"],
                ["exp42_cons_42", "exp50_cons_cons_7", "exp50_cons_cons_123"],
            ]
        ]
        self.gate = dict(np.load(S / "blockgate.npz"))

    @torch.inference_mode()
    def predict(self, img):
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        native = img.copy()
        native.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        if min(native.size) < 32:
            raise ValueError("长宽比过大，请先裁剪。")
        rgb = np.array(native)
        g = self.gate
        gate = float(
            expit(
                ((np.asarray(measure(rgb)) - g["mu"]) / g["sd"]) @ g["w"][:-1]
                + g["w"][-1]
            )
        )

        def size(n):
            return np.array(img.resize((n, n), Image.Resampling.BILINEAR))[None]

        def inp(n):
            return norm(torch.from_numpy(size(n)).cuda().permute(0, 3, 1, 2))

        ext = fused.forward(self.ext, fused.prepare(size(512)))[1][0]
        x = inp(384)
        a = self.a(x).softmax(1)[:, 1:2]
        b = self.b(x).softmax(1)
        hi = F.avg_pool2d(self.a(inp(768)).softmax(1)[:, 1:2], 2)[0, 0].half().float()
        h, w = rgb.shape[:2]
        x = torch.from_numpy(rgb).cuda().permute(2, 0, 1)[None]
        x = F.pad(x, (32, 32 + (-w) % 4, 32, 32 + (-h) % 4), "reflect").permute(
            0, 2, 3, 1
        )

        def up(z):
            z = F.interpolate(
                z[:, :, 8:-8, 8:-8],
                scale_factor=4,
                mode="bilinear",
                align_corners=False,
            )[:, :, :h, :w]
            return F.interpolate(
                z, (384, 384), mode="bilinear", align_corners=False, antialias=True
            )

        r = up(self.trace(x).sigmoid())
        witness = up(self.pr(x)[0].softmax(1)[:, 2:])[0, 0].half().float()
        v = (
            F.avg_pool2d(torch.cat([r, a, b[:, 2:3], b[:, 1:2]], 1), 8)
            .clamp(0.0001, 0.9999)
            .logit()
            / 5
        )
        v = torch.cat(
            [
                v,
                v - F.avg_pool2d(v, 5, 1, 2, count_include_pad=False),
                v - v.mean((2, 3), keepdim=True),
            ],
            1,
        )
        logits = [m(v, "aux")[0].item() for m in self.heads[int(gate <= 0.5)]]
        margin = float(
            np.median(logits) - config["full"]
            if gate > 0.5
            else np.median([(s - t) / d for s, (t, d) in zip(logits, config["stats"])])
            - config["cons"]
        )
        screen, z, maps = refine(self, (a[0, 0], b[0, 2]), ext, r[0, 0], hi, witness)
        strict, total = z > 2, z > 0
        added = np.zeros_like(total)
        if screen > 0:
            added = (self.aux(inp(384)).softmax(1)[0, 1].cpu().numpy() > 0.5) & ~total
            total |= added
        rule = "legacy"
        if self.localizer is not None:
            strict, total, rule = self.localizer.predict(img, maps, total, strict)
            added = None
        review = {"available": False, "reason": "legacy" if LEGACY else "not_installed"}
        if self.reviewer is not None:
            try:
                review = self.reviewer.predict(img, self.localizer.tokens)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                review = {"available": False, "reason": "out_of_memory"}
        meta = dict(
            version="TraceView SDXL 1.5",
            primaryEngine="legacy 1.1" if LEGACY else "regions 1.2",
            review=review,
            localization=rule,
            peakMiB=round(torch.cuda.max_memory_allocated() / 2**20),
            width=img.width,
            height=img.height,
            device=torch.cuda.get_device_name(),
            scaled=native.size != img.size,
            route="全特征" if gate > 0.5 else "压缩一致性",
            gate=gate,
            screen=screen,
            threshold=0.0,
            alert=screen > 0,
            margin=margin,
            confirm=margin > 0,
            core=float(strict.mean()),
            extra=float((total & ~strict).mean()),
            seconds=round(time.perf_counter() - start, 3),
        )
        return meta, strict, total, added


def analyze(model, raw, mirror=False):
    img = decode(raw)
    if mirror:
        img = ImageOps.mirror(img)
    meta, core, total, added = model.predict(img)
    mask = lambda m: png(Image.fromarray(m.astype("uint8") * 255))
    img.thumbnail((2000, 2000), Image.Resampling.LANCZOS)
    return dict(
        meta=meta,
        photo=png(img),
        added=mask(added) if added is not None else None,
        core=mask(core),
        extra=mask(total & ~core),
    )


if __name__ == "__main__":
    import traceback

    engine = Engine()
    print("@ready", flush=True)
    for line in sys.stdin.buffer:
        try:
            mirror = line.startswith(b"!")
            payload = analyze(engine, base64.b64decode(line[1:] if mirror else line), mirror)
        except Exception as e:
            traceback.print_exc()
            torch.cuda.empty_cache()
            payload = dict(
                error=(
                    str(e)
                    if isinstance(e, ValueError)
                    else "图像解码或推理失败，请检查文件与可用显存。"
                )
            )
        print("@" + json.dumps(payload, allow_nan=False), flush=True)
