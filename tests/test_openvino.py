"""OpenVINO inference for vision and one-second Accurate speaker checks.

These run OpenVINO on its CPU device, which every machine has. The code path
is the one the GPU takes: a model compiled for each input shape.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("openvino")

from ground_control import config, ov  # noqa: E402
from ground_control.models import VISION_FEATURES  # noqa: E402
from ground_control.service import GroundControl  # noqa: E402
from ground_control.vision import Vision  # noqa: E402

from .conftest import MODELS  # noqa: E402
from .test_vision import jpeg  # noqa: E402


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


@pytest.fixture(scope="module")
def device(tmp_path_factory) -> ov.Gpu:
    return ov.Gpu("CPU", tmp_path_factory.mktemp("openvino"))


@pytest.fixture(scope="module")
def both(device):
    """The Light vision models through OpenVINO and through ONNX Runtime."""
    keys = {f: "light" for f in VISION_FEATURES}
    there, here = Vision(MODELS, keys, threads=2, openvino=device), Vision(MODELS, keys, threads=2)
    yield there, here
    there.close()
    here.close()


def test_a_device_that_isnt_there_says_why():
    with pytest.raises(ov.Unavailable, match="OpenVINO can't start: .*The OpenVINO image needs an Intel GPU"):
        ov.gpu_name("GPU.9")


def test_the_vision_models_give_what_they_give_on_the_cpu(both):
    there, here = both
    assert there.on_gpu and not there.keeps_memory and not here.on_gpu
    assert there.hand.names == here.hand.names
    rng = np.random.default_rng(0)
    # The face model in a landscape frame and in a portrait one: a model compiled for each.
    for shape in ((1, 3, 480, 640), (1, 3, 640, 480)):
        x = ((rng.integers(0, 256, shape) - 127.5) / 128.0).astype(np.float32)
        got, want = there.face._run(x), here.face._run(x)
        assert len(got) == len(want) == 9
        assert all(a.shape == b.shape and cosine(a, b) > 0.999 for a, b in zip(got, want, strict=True))
    x = (rng.integers(0, 256, (1, 3, 480, 640)) / 255.0).astype(np.float32)
    assert cosine(there.hand._ov.run({there.hand._input: x})[0], here.hand.session.run(None, {here.hand._input: x})[0]) > 0.999
    crop = rng.integers(0, 256, (112, 112, 3)).astype(np.uint8)
    assert cosine(there.recognizer(crop), here.recognizer(crop)) > 0.999
    from ground_control.air_swipes import INPUT_H, INPUT_W

    swipe_x = rng.standard_normal((1, 3, INPUT_H, INPUT_W)).astype(np.float32)
    got_logits, _ = there.swipes.step(swipe_x, there.swipes.zero_shifts())
    want_logits, _ = here.swipes.step(swipe_x, here.swipes.zero_shifts())
    assert cosine(got_logits, want_logits) > 0.999


def test_a_look_through_openvino(both):
    there, _ = both
    look = there.look(jpeg(np.full((480, 640, 3), 128, np.uint8)))
    assert look.faces == [] and look.hand is None
    assert set(look.ms) == {"decode", "face", "hands", "total"}
    assert set(there.ms) == {"face", "hands", "recognition", "swipes"}


def test_only_so_many_shapes_stay_compiled(device):
    from ground_control.models import VISION_MODELS

    model = device.model(MODELS / VISION_MODELS["face"]["light"].file, shapes=2)
    name = model.inputs[0]
    for h, w in ((480, 640), (640, 480), (384, 640), (480, 640)):
        model.run({name: np.zeros((1, 3, h, w), np.float32)})
    assert list(model._compiled) == [((1, 3, 384, 640),), ((1, 3, 480, 640),)]


def test_openvino_settings_come_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("OPTIONS_FILE", str(tmp_path / "none.json"))
    monkeypatch.setenv("OPENVINO", "true")
    cfg = config.load()
    assert cfg.openvino and cfg.openvino_device == "GPU" and not cfg.cuda
    monkeypatch.setenv("OPENVINO_DEVICE", "GPU.1")
    assert config.load().openvino_device == "GPU.1"
    monkeypatch.setenv("CUDA", "true")
    with pytest.raises(ValueError, match="can't both be on"):
        config.load()


def test_the_service_with_openvino(cfg):
    cfg.openvino, cfg.openvino_device = True, "CPU"
    vm = GroundControl(cfg)
    # Voices are checked on the CPU there and Isolation runs the model made for it.
    assert vm.settings()["openvino"] and not vm.active.on_gpu
    assert [gpu for _, _, gpu in vm._isolator_files()] == [False, False]


def test_without_a_gpu_the_openvino_image_stops_with_the_reason(cfg):
    cfg.openvino, cfg.openvino_device = True, "GPU.9"
    with pytest.raises(ov.Unavailable, match="OpenVINO can't start"):
        GroundControl(cfg)


def test_accurate_uses_one_full_precision_request_only_for_exact_seconds(cfg):
    from concurrent.futures import ThreadPoolExecutor

    from ground_control.engine import Embedder
    from ground_control.models import SPEAKER_MODELS

    cfg.openvino, cfg.openvino_voice, cfg.openvino_device = True, True, "CPU"
    vm = GroundControl(cfg)
    path = MODELS / SPEAKER_MODELS["accurate"].file
    cpu = Embedder(path, threads=cfg.threads)
    try:
        model = vm.active._ov
        assert model._config["INFERENCE_PRECISION_HINT"] == "f32"
        vision = vm._openvino.model(path)
        shape = {"waveform": (1, 16000)}
        assert vision._config["INFERENCE_PRECISION_HINT"] == "f16"
        assert model._marker(shape) != vision._marker(shape)
        assert vm._load("light")._ov is None
        rng = np.random.default_rng(42)
        clips = [rng.normal(0, 0.1, n).astype(np.float32) for n in (16000, 16000, 16000, 18000, 24000)]
        with ThreadPoolExecutor(3) as pool:
            values = list(pool.map(vm.active.embed, clips))
        for x, value in zip(clips, values, strict=True):
            if len(x) == 16000:
                np.testing.assert_allclose(value, cpu.embed(x), rtol=0, atol=1e-5)
            else:
                np.testing.assert_array_equal(value, cpu.embed(x))
        assert list(model._compiled) == [((1, 16000),)]
    finally:
        cpu.close()
        vm.close()
