import inspect, sys
from assets import EXTERNAL as ASSET, MANIFEST
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def build():
    from unittest.mock import patch
    from safetensors import safe_open
    import timm

    assert torch.cuda.is_available()
    assert timm.__version__ == "1.0.24"
    torch.set_num_threads(4)
    libpath = str(ASSET / "src.zip") + "/FUSED-" + MANIFEST["commit"]
    sys.path.insert(0, libpath)
    from fused.model.model import FUSED

    assert "src.zip" in str(sys.modules["fused.model.model"].__file__)
    ck = torch.load(
        ASSET / "fused_opensdi.pth", map_location="cpu", mmap=True, weights_only=True
    )
    cfg = {
        k: v
        for k, v in ck["cfg"]["model"].items()
        if k in inspect.signature(FUSED.__init__).parameters
    }
    assert cfg["pretrained_path"] is None and cfg["img_size"] == 512
    create = timm.create_model

    def backbone(name, pretrained, num_classes):
        assert (
            name == "convnext_xxlarge.clip_laion2b_soup"
            and pretrained
            and num_classes == 0
        )
        with torch.device("meta"):
            net = create(name, pretrained=False, num_classes=0)
        with safe_open(
            str(ASSET / "model.safetensors"), framework="pt", device="cpu"
        ) as archive:
            assert set(archive.keys()) - set(net.state_dict()) == {
                "head.fc.weight",
                "head.fc.bias",
            }
            values = {k: archive.get_tensor(k).to("cuda") for k in net.state_dict()}
            net.load_state_dict(values, strict=True, assign=True)
        return net

    # Only redirect the constructor's weight fetch to the already verified local file.
    with patch.object(timm, "create_model", side_effect=backbone):
        model = FUSED(**cfg)
    state = {k.removeprefix("module."): v for k, v in ck["state_dict"].items()}
    for name in ("clip_mean", "clip_std"):
        if name in state:
            assert torch.allclose(state[name], getattr(model, name))
    ret = model.load_state_dict(state, strict=False)
    # See pinned fused/checkpoint.py: extras ignored there. Permit only the four verified unused entries.
    assert set(ret.unexpected_keys) == {
        "dinov2_mean",
        "dinov2_std",
        "seg_bridge.weight",
        "seg_bridge.bias",
    }, ret.unexpected_keys
    print("Unused by official architecture:", ret.unexpected_keys)
    assert len(ret.missing_keys) == 378
    assert all(
        k.startswith("convnext.") or k.endswith("num_batches_tracked")
        for k in ret.missing_keys
    ), ret.missing_keys[:8]
    print(
        "loaded",
        len(state) - len(ret.unexpected_keys),
        "tensors and",
        len(ret.missing_keys),
        "backbone tensors",
        flush=True,
    )
    return model.eval().requires_grad_(False).cuda()


def prepare(raw):
    x = (
        torch.from_numpy(raw)
        .to("cuda")
        .permute(0, 3, 1, 2)
        .contiguous()
        .float()
        .div_(255)
    )
    return (
        x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]


@torch.inference_mode()
def forward(net, x):
    with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
        res = net(x)
    logits = res["cls_logits"].float()
    scores = logits[:, 1] - logits[:, 0]
    raw = res["logits"].float().sigmoid()
    masks = F.interpolate(
        raw, size=(384, 384), mode="bilinear", align_corners=False, antialias=True
    )[:, 0]
    return scores, masks
