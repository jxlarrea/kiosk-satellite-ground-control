"""Regression checks for the optimized voice paths, without a speech corpus."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ground_control import config, engine, isolator, models, service
from ground_control.follow import Follow, FollowConfig
from ground_control.people import People

from .conftest import MODELS, SR, chunks


def test_arm_cpu_models_preserve_embeddings_and_stream_state(cfg, monkeypatch, vad, tmp_path):
    monkeypatch.setattr(service.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(service.platform, "system", lambda: "Linux")
    monkeypatch.setattr(service, "apple_silicon", lambda: False)
    # Make only the CPU variants available to the service.
    (tmp_path / "cpu").symlink_to(MODELS / "cpu", target_is_directory=True)
    cfg.models_dir = tmp_path
    vm = service.GroundControl(cfg)
    x = np.random.default_rng(42).normal(0, 0.1, 4 * SR).astype(np.float32)
    try:
        assert not vm.vad.needs_rate and vad.needs_rate
        original, fixed = vad.stream(), vm.vad.stream()
        for chunk in chunks(x, 733):
            assert original.feed(chunk) == fixed.feed(chunk)
            np.testing.assert_array_equal(original._state, fixed._state)
        for key, model in models.SPEAKER_MODELS.items():
            optimized = vm._load(key)
            stock = engine.Embedder(MODELS / model.file, threads=cfg.threads)
            try:
                for n in (1600, 4800, 8000, 16000, 24000, 64000):
                    np.testing.assert_array_equal(optimized.embed(x[:n]), stock.embed(x[:n]))
            finally:
                stock.close()
    finally:
        vm.close()


def test_original_models_still_work_but_a_bad_cpu_hash_is_an_error(tmp_path):
    file = models.VAD_FILE
    (tmp_path / file).write_bytes((MODELS / file).read_bytes())
    assert models.verified_path(tmp_path, file, models.VAD_SHA256, cpu=True) == tmp_path / file
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cpu" / file).write_bytes(b"bad")
    with pytest.raises(ValueError, match="pinned sha256"):
        models.verified_path(tmp_path, file, models.VAD_SHA256, cpu=True)


@pytest.mark.parametrize("line,keep", [(0.5, True), (float(np.nextafter(0.5, 1.0)), False)])
def test_follow_up_shares_one_embedding_without_rounding_the_decision(tmp_path, vad, line, keep):
    samples = []

    def embed(x):
        samples.append(x)
        return np.array([0.5, -np.sqrt(0.75)], dtype=np.float32)

    f = Follow(FollowConfig(judge_quiet="isolated", judge_line=line), models.SPEAKER_MODELS["accurate"],
               SimpleNamespace(embed=embed), vad, People(tmp_path, vad),
               isolator=SimpleNamespace(clean=lambda x, ref: x * 0.5))
    f._ref = np.array([1, 0], dtype=np.float32)
    f._anchor_emb = np.array([0, 1], dtype=np.float32)
    f._turn_peak = 0.7
    f._buf = np.ones(2 * SR, dtype=np.float32)
    f.n = len(f._buf)
    f._held = [(0, f.n)]
    events = []
    assert f._send_held(events, judge=True) is keep
    assert len(samples) == 1 and len(samples[0]) == 24000
    assert np.all(samples[0] == 0.5)
    assert next(s for s in reversed(f.timeline) if "to_user" in s)["to_user"] == -0.866
    assert bool(events) is keep


@pytest.mark.parametrize("keep", [False, True])
def test_cuda_retains_only_the_selected_fixed_lengths(keep, monkeypatch):
    runs = {}

    class Session:
        def get_providers(self):
            return ["CUDAExecutionProvider"]

        def get_inputs(self):
            return [SimpleNamespace(name="waveform", shape=(1, None))]

        def run(self, _, feeds, options=None):
            runs[feeds["waveform"].shape[1]] = options
            return [np.ones((1, 192), np.float32)]

    monkeypatch.setattr(engine, "open_session", lambda *args: Session())
    e = engine.Embedder(MODELS / "unused", use_cuda=True, keep_memory=keep)
    try:
        e.embed(np.zeros(5 * SR, np.float32))
        assert {n for n, options in runs.items() if options is None} == ({16000, 24000, 64000} if keep else {16000})
        assert runs[5 * SR].get_run_config_entry("memory.enable_memory_arena_shrinkage") == "gpu:0"
    finally:
        e.close()


def test_x86_and_intel_gpu_optimizations_are_opt_in(monkeypatch, tmp_path):
    monkeypatch.setenv("OPTIONS_FILE", str(tmp_path / "none.json"))
    for key in ("FLUSH_DENORMALS", "OPENVINO_VOICE"):
        monkeypatch.delenv(key, raising=False)
    assert not config.load().flush_denormals and not config.load().openvino_voice
    monkeypatch.setenv("FLUSH_DENORMALS", "true")
    monkeypatch.setenv("OPENVINO_VOICE", "true")
    assert config.load().flush_denormals and config.load().openvino_voice
    options = engine.session_options(2, flush_denormals=True)
    assert options.get_session_config_entry("session.set_denormal_as_zero") == "1"


def test_cpu_isolation_reuses_memory_and_releases_unused_blocks():
    path = MODELS / models.ISOLATOR_CPU_FILE
    iso = isolator.Isolator(path, threads=2)
    original = engine.open_session(path, engine.session_options(2), False)
    try:
        assert iso.session.get_session_options().enable_cpu_mem_arena
        assert iso._run_options.get_run_config_entry("memory.enable_memory_arena_shrinkage") == "cpu:0"
        rng = np.random.default_rng(42)
        voice = rng.normal(size=192).astype(np.float32)
        voice /= np.linalg.norm(voice)
        for length in (SR, SR // 2):
            x = rng.normal(0, 0.1, length).astype(np.float32)
            expected = original.run(None, {"audio": x[None], "voiceprint": voice[None]})[0][0]
            np.testing.assert_array_equal(iso.clean(x, voice), np.clip(expected, -1.0, 1.0))
    finally:
        iso.close()
