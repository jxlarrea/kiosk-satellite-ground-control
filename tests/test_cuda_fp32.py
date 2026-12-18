"""Pascal (compute capability < 7.0) FP16-to-FP32 ONNX upcasting tests."""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
import pytest

from ground_control import cuda_fp32, engine
from ground_control.cuda_fp32 import model_for_cuda, needs_cuda_fp32, upcast_fp16_to_fp32
from ground_control.isolator import Isolator

from .conftest import MODELS


@pytest.fixture(autouse=True)
def _reset_cuda_fp32_state(monkeypatch):
    monkeypatch.delenv("CUDA_FP32", raising=False)
    monkeypatch.setattr(cuda_fp32, "_cc_checked", False)
    monkeypatch.setattr(cuda_fp32, "_cc_cached", None)
    monkeypatch.setattr(cuda_fp32, "_logged_mode", False)
    cuda_fp32._fp32_only_files.clear()


@pytest.mark.parametrize(
    ("cc", "expected"),
    [
        ((6, 1), True),   # GTX 10-series / Pascal
        ((6, 0), True),   # Pascal P100
        ((5, 2), True),   # Maxwell
        ((7, 0), False),  # Volta
        ((7, 5), False),  # Turing (GTX 16-series and RTX 20-series)
        ((8, 6), False),  # Ampere (RTX 30-series)
        ((8, 9), False),  # Ada (RTX 40-series)
        ((12, 0), False), # Blackwell (RTX 50-series / GB10)
        (None, False),
    ],
)
def test_compute_capability_threshold(monkeypatch, cc, expected):
    monkeypatch.setattr(cuda_fp32, "cuda_compute_capability", lambda device=0: cc)
    assert needs_cuda_fp32() is expected


def test_cuda_fp32_env_override(monkeypatch):
    monkeypatch.setattr(cuda_fp32, "cuda_compute_capability", lambda device=0: (8, 9))
    monkeypatch.setenv("CUDA_FP32", "true")
    assert needs_cuda_fp32() is True

    monkeypatch.setattr(cuda_fp32, "cuda_compute_capability", lambda device=0: (6, 1))
    monkeypatch.setenv("CUDA_FP32", "false")
    assert needs_cuda_fp32() is False


def test_fp32_models_return_none_and_cache_path(monkeypatch):
    monkeypatch.setattr(cuda_fp32, "cuda_compute_capability", lambda device=0: (6, 1))
    p = MODELS / "redimnet2_b1.onnx"
    assert upcast_fp16_to_fp32(p.read_bytes()) is None
    out1 = model_for_cuda(p)
    assert out1 == str(p)
    assert len(cuda_fp32._fp32_only_files) == 1
    # Cached hit skips reading bytes on repeat session opens
    monkeypatch.setattr(type(p), "read_bytes", lambda self: (_ for _ in ()).throw(AssertionError("re-read")))
    assert model_for_cuda(p) == str(p)


@pytest.mark.parametrize(
    "filename",
    [
        "voice_isolator.onnx",
        "arcface_w600k_r50.onnx",
        "yolov10x_gestures.onnx",
    ],
)
def test_all_shipped_fp16_models_upcast_cleanly(filename):
    path = MODELS / filename
    if not path.is_file():
        pytest.skip(f"{filename} not present")
    orig_bytes = path.read_bytes()
    orig_meta = {p.key: p.value for p in onnx.load_from_string(orig_bytes).metadata_props}

    converted = upcast_fp16_to_fp32(orig_bytes)
    assert isinstance(converted, bytes)
    assert len(converted) > len(orig_bytes)

    model = onnx.load_from_string(converted)
    onnx.checker.check_model(model)
    assert {p.key: p.value for p in model.metadata_props} == orig_meta

    g = model.graph
    assert all(t.data_type != TensorProto.FLOAT16 for t in g.initializer)
    for n in g.node:
        for a in n.attribute:
            if n.op_type == "Cast" and a.name == "to":
                assert a.i != TensorProto.FLOAT16
            if a.HasField("t"):
                assert a.t.data_type != TensorProto.FLOAT16


def test_upcast_voice_isolator_matches_fp16_output():
    path = MODELS / "voice_isolator.onnx"
    raw = path.read_bytes()
    fp32_bytes = upcast_fp16_to_fp32(raw)
    assert fp32_bytes is not None

    s16 = ort.InferenceSession(raw, providers=["CPUExecutionProvider"])
    s32 = ort.InferenceSession(fp32_bytes, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(42)
    audio = (rng.standard_normal((1, 24000)) * 0.05).astype(np.float32)
    vp = rng.standard_normal((1, 192)).astype(np.float32)
    vp /= np.linalg.norm(vp)

    y16 = s16.run(None, {"audio": audio, "voiceprint": vp})[0]
    y32 = s32.run(None, {"audio": audio, "voiceprint": vp})[0]
    rel_db = 10.0 * np.log10(float(np.mean((y16 - y32) ** 2)) / float(np.mean(y16 ** 2)))
    assert rel_db < -50.0


def test_int32_data_fp16_tensor_upcasts():
    # Construct a tiny FP16 model where the weight uses int32_data instead of raw_data.
    w_f16 = np.array([1.5, -2.25, 0.5, 4.0], dtype=np.float16)
    w_tensor = helper.make_tensor(
        name="w",
        data_type=TensorProto.FLOAT16,
        dims=[4],
        vals=w_f16.tolist(),
        raw=False,
    )
    x_in = helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])
    y_out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])
    nodes = [
        helper.make_node("Cast", ["x"], ["x16"], to=TensorProto.FLOAT16),
        helper.make_node("Add", ["x16", "w"], ["y16"]),
        helper.make_node("Cast", ["y16"], ["y"], to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(nodes, "tiny", [x_in], [y_out], [w_tensor])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    converted = upcast_fp16_to_fp32(model.SerializeToString())
    assert converted is not None
    onnx.checker.check_model(onnx.load_from_string(converted))

    sess = ort.InferenceSession(converted, providers=["CPUExecutionProvider"])
    x = np.array([0.5, 1.25, -0.5, 2.0], dtype=np.float32)
    np.testing.assert_allclose(sess.run(None, {"x": x})[0], x + w_f16.astype(np.float32))


def test_isolator_on_simulated_pascal_cuda_receives_upcast_bytes(monkeypatch):
    monkeypatch.setattr(cuda_fp32, "cuda_compute_capability", lambda device=0: (6, 1))
    seen: list[type] = []
    real_session = ort.InferenceSession

    class FakeCudaSession:
        def __init__(self, model_or_bytes, so=None, providers=None, **kw):
            seen.append(type(model_or_bytes))
            self._inner = real_session(model_or_bytes, so, providers=["CPUExecutionProvider"], **kw)

        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def get_modelmeta(self):
            return self._inner.get_modelmeta()

        def get_inputs(self):
            return self._inner.get_inputs()

        def run(self, *args, **kwargs):
            return self._inner.run(*args, **kwargs)

    monkeypatch.setattr(engine.ort, "InferenceSession", FakeCudaSession)
    monkeypatch.setattr(engine.ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])

    iso = Isolator(MODELS / "voice_isolator.onnx", use_cuda=True, keep_memory=False)
    try:
        assert iso.on_gpu
        assert iso.version == "1.4"
        assert seen == [bytes]
    finally:
        iso.close()
