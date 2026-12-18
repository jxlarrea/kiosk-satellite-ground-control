"""Upcast FP16 ONNX graphs to FP32 in memory for pre-Volta CUDA GPUs.

Consumer and workstation Pascal cards (GTX 10 series, Titan X/Xp, Quadro P and
Tesla P4/P40, compute capability 6.1) have no Tensor Cores and run native FP16
math at 1/64 of their FP32 rate. Volta (7.0), Turing (7.5, both GTX 16 and RTX
20 series) and newer generations have fast FP16 hardware.

When CUDA runs on a GPU below compute capability 7.0 (or when ``CUDA_FP32`` is
set to ``true``), any FP16 weights, constants and casts in an ONNX model are
converted to FP32 in memory before ONNX Runtime opens the session.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
from pathlib import Path

import numpy as np

_LOG = logging.getLogger(__name__)

_FLOAT = 1
_FLOAT16 = 10
_ATTR_DTYPE_OPS = frozenset({
    b"Cast",
    b"EyeLike",
    b"RandomNormal",
    b"RandomNormalLike",
    b"RandomUniform",
    b"RandomUniformLike",
})

_cc_checked = False
_cc_cached: tuple[int, int] | None = None
_logged_mode = False
_fp32_only_files: set[tuple[str, int, int]] = set()


def cuda_compute_capability(device: int = 0) -> tuple[int, int] | None:
    """Return ``(major, minor)`` for CUDA ``device`` or ``None`` if unavailable."""
    candidates = [
        "libcudart.so.12",
        "libcudart.so.13",
        "libcudart.so",
        ctypes.util.find_library("cudart"),
    ]
    cuda_dir = Path("/usr/local/lib/cuda")
    if cuda_dir.is_dir():
        candidates.extend(str(p) for p in sorted(cuda_dir.glob("libcudart.so*")))
    rt = None
    for name in candidates:
        if not name:
            continue
        try:
            rt = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if rt is None:
        return None
    major = ctypes.c_int()
    minor = ctypes.c_int()
    try:
        # cudaDevAttrComputeCapabilityMajor = 75, Minor = 76
        if rt.cudaDeviceGetAttribute(ctypes.byref(major), 75, device) != 0:
            return None
        if rt.cudaDeviceGetAttribute(ctypes.byref(minor), 76, device) != 0:
            return None
    except (AttributeError, OSError):
        return None
    return int(major.value), int(minor.value)


def needs_cuda_fp32() -> bool:
    """True when CUDA sessions should upcast FP16 ONNX graphs to FP32."""
    global _cc_checked, _cc_cached, _logged_mode
    env = os.environ.get("CUDA_FP32", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        if not _logged_mode:
            _logged_mode = True
            _LOG.info("CUDA_FP32 is enabled: FP16 ONNX models will run in FP32")
        return True
    if env in ("0", "false", "no", "off"):
        return False
    if not _cc_checked:
        _cc_cached = cuda_compute_capability()
        _cc_checked = True
    if _cc_cached is not None and _cc_cached[0] < 7:
        if not _logged_mode:
            _logged_mode = True
            _LOG.info(
                "CUDA GPU compute capability %d.%d is below 7.0: converting FP16 models to FP32 in memory",
                _cc_cached[0],
                _cc_cached[1],
            )
        return True
    return False


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _encode_varint(val: int) -> bytes:
    if val < 0:
        val += 1 << 64
    out = bytearray()
    while val > 0x7F:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    out.append(val)
    return bytes(out)


def _iter_fields(buf: memoryview):
    pos = 0
    n = len(buf)
    while pos < n:
        start = pos
        tag, pos = _read_varint(buf, pos)
        fnum = tag >> 3
        wtype = tag & 7
        if wtype == 0:
            val, pos = _read_varint(buf, pos)
            yield fnum, wtype, val, buf[start:pos]
        elif wtype == 1:
            end = pos + 8
            yield fnum, wtype, buf[pos:end], buf[start:end]
            pos = end
        elif wtype == 2:
            ln, pos = _read_varint(buf, pos)
            end = pos + ln
            yield fnum, wtype, buf[pos:end], buf[start:end]
            pos = end
        elif wtype == 5:
            end = pos + 4
            yield fnum, wtype, buf[pos:end], buf[start:end]
            pos = end
        else:
            raise ValueError(f"unsupported protobuf wire type {wtype}")


def _len_field(fnum: int, payload: bytes | memoryview) -> bytes:
    return _encode_varint((fnum << 3) | 2) + _encode_varint(len(payload)) + bytes(payload)


def _upcast_tensor(buf: memoryview) -> bytes | None:
    # TensorProto: data_type = 2, int32_data = 5, raw_data = 9
    dtype = None
    for fnum, wtype, val, _ in _iter_fields(buf):
        if fnum == 2 and wtype == 0:
            dtype = val
    if dtype != _FLOAT16:
        return None
    out = bytearray()
    int32_vals: list[int] = []
    saw_raw = False
    for fnum, wtype, val, raw in _iter_fields(buf):
        if fnum == 2 and wtype == 0:
            out += _encode_varint((2 << 3) | 0) + _encode_varint(_FLOAT)
        elif fnum == 9 and wtype == 2:
            saw_raw = True
            f32 = np.frombuffer(val, dtype=np.float16).astype(np.float32).tobytes()
            out += _len_field(9, f32)
        elif fnum == 5 and wtype == 2:
            p = 0
            while p < len(val):
                v, p = _read_varint(val, p)
                int32_vals.append(v & 0xFFFF)
        elif fnum == 5 and wtype == 0:
            int32_vals.append(val & 0xFFFF)
        else:
            out += raw
    if int32_vals and not saw_raw:
        f32 = np.array(int32_vals, dtype=np.uint16).view(np.float16).astype(np.float32).tobytes()
        out += _len_field(9, f32)
    return bytes(out)


def _upcast_attr(buf: memoryview, is_dtype_op: bool) -> bytes | None:
    # AttributeProto: name = 1, i = 3, t = 5, g = 6, tensors = 10
    name = None
    i_val = None
    for fnum, wtype, val, _ in _iter_fields(buf):
        if fnum == 1 and wtype == 2:
            name = bytes(val)
        elif fnum == 3 and wtype == 0:
            i_val = val
    if is_dtype_op and name in (b"to", b"dtype") and i_val == _FLOAT16:
        out = bytearray()
        for fnum, wtype, val, raw in _iter_fields(buf):
            if fnum == 3 and wtype == 0:
                out += _encode_varint((3 << 3) | 0) + _encode_varint(_FLOAT)
            else:
                out += raw
        return bytes(out)
    changed = False
    out = bytearray()
    for fnum, wtype, val, raw in _iter_fields(buf):
        if fnum in (5, 10) and wtype == 2:
            ut = _upcast_tensor(val)
            if ut is not None:
                out += _len_field(fnum, ut)
                changed = True
                continue
        elif fnum == 6 and wtype == 2:
            ug = _upcast_graph(val)
            if ug is not None:
                out += _len_field(6, ug)
                changed = True
                continue
        out += raw
    return bytes(out) if changed else None


def _upcast_node(buf: memoryview) -> bytes | None:
    # NodeProto: op_type = 4, attribute = 5
    op_type = b""
    for fnum, wtype, val, _ in _iter_fields(buf):
        if fnum == 4 and wtype == 2:
            op_type = bytes(val)
            break
    is_dtype_op = op_type in _ATTR_DTYPE_OPS
    changed = False
    out = bytearray()
    for fnum, wtype, val, raw in _iter_fields(buf):
        if fnum == 5 and wtype == 2:
            ua = _upcast_attr(val, is_dtype_op)
            if ua is not None:
                out += _len_field(5, ua)
                changed = True
                continue
        out += raw
    return bytes(out) if changed else None


def _upcast_graph(buf: memoryview) -> bytes | None:
    # GraphProto: node = 1, initializer = 5, value_info = 13
    changed = False
    out = bytearray()
    for fnum, wtype, val, raw in _iter_fields(buf):
        if fnum == 1 and wtype == 2:
            un = _upcast_node(val)
            if un is not None:
                out += _len_field(1, un)
                changed = True
                continue
        elif fnum == 5 and wtype == 2:
            ut = _upcast_tensor(val)
            if ut is not None:
                out += _len_field(5, ut)
                changed = True
                continue
        elif fnum == 13 and wtype == 2:
            # Drop intermediate value_info when upcasting so ONNX Runtime infers FP32 shapes and types cleanly.
            continue
        out += raw
    return bytes(out) if changed else None


def upcast_fp16_to_fp32(data: bytes) -> bytes | None:
    """Convert an ONNX ModelProto ``bytes`` buffer from FP16 to FP32 or return ``None`` if already FP32."""
    changed = False
    out = bytearray()
    for fnum, wtype, val, raw in _iter_fields(memoryview(data)):
        if fnum == 7 and wtype == 2:
            ug = _upcast_graph(val)
            if ug is not None:
                out += _len_field(7, ug)
                changed = True
                continue
        out += raw
    return bytes(out) if changed else None


def model_for_cuda(path: Path) -> str | bytes:
    """Return ``str(path)`` or an in-memory FP32 ONNX buffer when this GPU needs FP32."""
    if not needs_cuda_fp32():
        return str(path)
    try:
        st = path.stat()
    except OSError:
        return str(path)
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key in _fp32_only_files:
        return str(path)
    converted = upcast_fp16_to_fp32(path.read_bytes())
    if converted is None:
        _fp32_only_files.add(key)
        return str(path)
    _LOG.info("upcast %s from FP16 to FP32 in memory (%.1f MB -> %.1f MB)",
              path.name, st.st_size / (1 << 20), len(converted) / (1 << 20))
    return converted
