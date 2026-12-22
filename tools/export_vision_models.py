"""Fetch and convert Vision Match's models into models/.

Needs ultralytics, onnx and onnxconverter-common, which the service never
does. Run it once per model release:

    pip install ultralytics onnx onnxconverter-common
    python tools/export_vision_models.py WORK_DIR

- SCRFD 2.5G and 10G: copied unchanged from InsightFace's v0.7 model packs
  (``det_2.5g.onnx`` from buffalo_m, ``det_10g.onnx`` from buffalo_l).
- ArcFace MobileFaceNet and R50: ``w600k_mbf.onnx`` from buffalo_s unchanged,
  ``w600k_r50.onnx`` from buffalo_l with 16-bit weights (under 100 MB, the
  same embeddings).
- YOLOv10n and YOLOv10x gestures: HaGRIDv2's checkpoints, exported to ONNX at
  480x640 with opset 17. YOLOv10x then gets 16-bit weights, so it stays under
  GitHub's 100 MB file limit. It only runs on a GPU, where 16 bits is also faster.
- Online TSM MobileNetV2 (Air Swipes): MIT HAN Lab's causal Jester checkpoint,
  with BatchNorm2d folded into Conv2d and exported to ONNX at 224x288 (full 4:3)
  with opset 17 and 10 explicit causal shift buffers.

Loading a ``.pt`` checkpoint runs code from it. Run the export step in a
container with no network and only WORK_DIR mounted.

Prints each file's sha256 for ground_control/models.py.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models"
INSIGHTFACE = "https://github.com/deepinsight/insightface/releases/download/v0.7/{}.zip"
HAGRID = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/models/{}.pt"
TSM = "https://hanlab18.mit.edu/projects/tsm/models/mobilenetv2_jester_online.pth.tar"


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, dest)
    return dest


def scrfd(work: Path) -> None:
    for pack, member, out in (("buffalo_m", "det_2.5g.onnx", "scrfd_2.5g.onnx"),
                              ("buffalo_l", "det_10g.onnx", "scrfd_10g.onnx")):
        with zipfile.ZipFile(fetch(INSIGHTFACE.format(pack), work / f"{pack}.zip")) as z:
            name = next(n for n in z.namelist() if n.endswith(member))
            with z.open(name) as src, (OUT / out).open("wb") as dst:
                shutil.copyfileobj(src, dst)


def recognition(work: Path) -> None:
    import onnx
    from onnxconverter_common import float16

    for pack, member, out, half in (("buffalo_s", "w600k_mbf.onnx", "arcface_w600k_mbf.onnx", False),
                                    ("buffalo_l", "w600k_r50.onnx", "arcface_w600k_r50.onnx", True)):
        with zipfile.ZipFile(fetch(INSIGHTFACE.format(pack), work / f"{pack}.zip")) as z:
            name = next(n for n in z.namelist() if n.endswith(member))
            with z.open(name) as src, (work / member).open("wb") as dst:
                shutil.copyfileobj(src, dst)
        if half:
            onnx.save(float16.convert_float_to_float16(onnx.load(str(work / member)), keep_io_types=True), str(OUT / out))
        else:
            shutil.copyfile(work / member, OUT / out)


def gestures(work: Path) -> None:
    import onnx
    from onnxconverter_common import float16
    from ultralytics import YOLO

    for size in ("n", "x"):
        pt = fetch(HAGRID.format(f"YOLOv10{size}_gestures"), work / f"YOLOv10{size}_gestures.pt")
        exported = Path(YOLO(str(pt)).export(format="onnx", imgsz=[480, 640], opset=17, simplify=False,
                                             dynamic=False))
        out = OUT / f"yolov10{size}_gestures.onnx"
        if size == "x":
            onnx.save(float16.convert_float_to_float16(onnx.load(str(exported)), keep_io_types=True), str(out))
        else:
            shutil.copyfile(exported, out)


def swipes(work: Path) -> None:
    import math
    import onnx
    import torch
    import torch.nn as nn

    def conv_bn(inp: int, oup: int, stride: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(inp, oup, 3, stride, 1, bias=False), nn.BatchNorm2d(oup), nn.ReLU6(inplace=True))

    def conv_1x1_bn(inp: int, oup: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(inp, oup, 1, 1, 0, bias=False), nn.BatchNorm2d(oup), nn.ReLU6(inplace=True))

    class InvertedResidual(nn.Module):
        def __init__(self, inp: int, oup: int, stride: int, expand_ratio: int) -> None:
            super().__init__()
            hidden = int(inp * expand_ratio)
            self.use_res_connect = stride == 1 and inp == oup
            layers: list[nn.Module] = []
            if expand_ratio != 1:
                layers += [nn.Conv2d(inp, hidden, 1, 1, 0, bias=False), nn.BatchNorm2d(hidden), nn.ReLU6(inplace=True)]
            layers += [
                nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden, bias=False),
                nn.BatchNorm2d(hidden),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            ]
            self.conv = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.conv(x) if self.use_res_connect else self.conv(x)

    class InvertedResidualWithShift(nn.Module):
        def __init__(self, inp: int, oup: int, stride: int, expand_ratio: int) -> None:
            super().__init__()
            hidden = int(inp * expand_ratio)
            self.conv = nn.Sequential(
                nn.Conv2d(inp, hidden, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden, bias=False),
                nn.BatchNorm2d(hidden),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )

        def forward(self, x: torch.Tensor, shift: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            c = x.size(1)
            return x + self.conv(torch.cat((shift, x[:, c // 8:]), dim=1)), x[:, :c // 8]

    class OnlineTsmMobileNetV2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            in_c = 32
            cfg = [[1, 16, 1, 1], [6, 24, 2, 2], [6, 32, 3, 2], [6, 64, 4, 2],
                   [6, 96, 3, 1], [6, 160, 3, 2], [6, 320, 1, 1]]
            shift_idx = {2, 4, 5, 7, 8, 9, 11, 12, 14, 15}
            layers: list[nn.Module] = [conv_bn(3, in_c, 2)]
            idx = 0
            for t, c, n, s in cfg:
                out_c = int(math.ceil(c / 8) * 8) if t > 1 else c
                for i in range(n):
                    cls = InvertedResidualWithShift if idx in shift_idx else InvertedResidual
                    layers.append(cls(in_c, out_c, s if i == 0 else 1, t))
                    idx += 1
                    in_c = out_c
            layers.append(conv_1x1_bn(in_c, 1280))
            self.features = nn.ModuleList(layers)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.classifier = nn.Linear(1280, 27)

        def forward(self, x: torch.Tensor, *shifts: torch.Tensor):
            at = 0
            outs = []
            for layer in self.features:
                if isinstance(layer, InvertedResidualWithShift):
                    x, s = layer(x, shifts[at])
                    at += 1
                    outs.append(s)
                else:
                    x = layer(x)
            return (self.classifier(self.pool(x).flatten(1)), *outs)

    def fuse_seq(seq: nn.Sequential) -> nn.Sequential:
        out: list[nn.Module] = []
        kids = list(seq.children())
        i = 0
        while i < len(kids):
            if i + 1 < len(kids) and isinstance(kids[i], nn.Conv2d) and isinstance(kids[i + 1], nn.BatchNorm2d):
                out.append(torch.nn.utils.fusion.fuse_conv_bn_eval(kids[i], kids[i + 1]))
                i += 2
            else:
                out.append(kids[i])
                i += 1
        return nn.Sequential(*out)

    ckpt = fetch(TSM, work / "mobilenetv2_jester_online.pth.tar")
    model = OnlineTsmMobileNetV2().eval()
    raw = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    state = raw.get("state_dict", raw)
    model.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}, strict=True)
    for i, layer in enumerate(model.features):
        if isinstance(layer, nn.Sequential):
            model.features[i] = fuse_seq(layer)
        elif hasattr(layer, "conv") and isinstance(layer.conv, nn.Sequential):
            layer.conv = fuse_seq(layer.conv)

    shift_shapes = [(1, c, 224 // st, 288 // st) for c, st in zip(
        (3, 4, 4, 8, 8, 8, 12, 12, 20, 20), (4, 8, 8, 16, 16, 16, 16, 16, 32, 32))]
    dummy = (torch.zeros(1, 3, 224, 288), *(torch.zeros(*sh) for sh in shift_shapes))
    out = OUT / "air_swipe_tsm.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model, dummy, str(out),
            input_names=["input", *(f"s_in_{i}" for i in range(10))],
            output_names=["logits", *(f"s_out_{i}" for i in range(10))],
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
    loaded = onnx.load(str(out))
    loaded.ir_version = min(loaded.ir_version, 8)
    onnx.save(loaded, str(out))


def main() -> None:
    work = Path(sys.argv[1] if len(sys.argv) > 1 else "vision-models")
    work.mkdir(parents=True, exist_ok=True)
    scrfd(work)
    recognition(work)
    gestures(work)
    swipes(work)
    for f in ("scrfd_2.5g.onnx", "scrfd_10g.onnx", "arcface_w600k_mbf.onnx", "arcface_w600k_r50.onnx",
              "yolov10n_gestures.onnx", "yolov10x_gestures.onnx", "air_swipe_tsm.onnx"):
        print(f, hashlib.sha256((OUT / f).read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
