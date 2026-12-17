"""A delayed first command with a TV in front of it."""

from types import SimpleNamespace

import numpy as np
import pytest

from ground_control.follow import Follow, FollowConfig, IsolationFailed
from ground_control.isolation_cleanup import (
    FRAME,
    PRE_ROLL,
    clearer_ending,
    delayed_speech,
    mute_background,
    mute_trailing,
    normalize_loudness,
    trailing_background,
)
from ground_control.models import SPEAKER_MODELS
from ground_control.people import People
from ground_control.vad import FRAME as VAD_FRAME

from .conftest import SR


def command():
    # Two seconds of TV, half a second of strong speech and a weak ending.
    raw = np.full(3 * SR, 0.1, np.float32)
    clean = raw * 0.001
    clean[2 * SR:2 * SR + 10 * FRAME] = 0.1
    return raw, clean


def test_mute_only_the_suppressed_opening_and_keep_the_timing():
    raw, clean = command()
    onset, retry = delayed_speech(raw, clean)
    assert onset == 2 * SR and retry
    result = mute_background(clean, onset)
    assert np.all(result[:onset - PRE_ROLL] == 0)
    assert np.array_equal(result[onset - PRE_ROLL + SR // 100:], clean[onset - PRE_ROLL + SR // 100:])
    assert clean[0] > 0
    # Quiet in the actual room after the last word needs no retry.
    raw[onset + 10 * FRAME:] = 0
    assert delayed_speech(raw, clean) == (onset, False)


def test_keep_a_quiet_first_word_and_ignore_short_turns_and_noise():
    raw, clean = command()
    raw[FRAME:4 * FRAME] = clean[FRAME:4 * FRAME] = 0.004
    assert delayed_speech(raw, clean) is None
    assert delayed_speech(raw[:100], clean[:100]) is None
    assert delayed_speech(raw, np.zeros_like(raw)) is None
    assert delayed_speech(raw, raw) is None
    # A click on its own is not a speech onset.
    raw, clean = command()
    clean[2 * SR + FRAME:] = 0
    assert delayed_speech(raw, clean) is None


def test_reject_a_different_voice_or_loud_background_after_the_word():
    _, clean = command()
    retry = clean.copy()
    retry[2 * SR + 10 * FRAME:2 * SR + 13 * FRAME] = 0.007
    assert clearer_ending(clean, retry, 2 * SR)
    assert not clearer_ending(clean, -retry, 2 * SR)
    assert not clearer_ending(clean, clean, 2 * SR)
    retry[-FRAME:] = 0.08
    assert not clearer_ending(clean, retry, 2 * SR)


@pytest.mark.parametrize("failed", [False, True])
def test_shorter_context_only_after_identification_and_only_for_the_first_turn(tmp_path, vad, failed):
    raw, clean = command()
    calls = []

    def isolate(audio, voiceprint):
        calls.append(len(audio))
        if len(calls) == 1:
            return clean.copy()
        if failed:
            raise IsolationFailed("offline")
        out = clean[SR:].copy()
        out[SR + 10 * FRAME:SR + 13 * FRAME] = 0.007
        return out

    f = Follow(FollowConfig(isolation_quiet_lead_s=0), SPEAKER_MODELS["accurate"],
               SimpleNamespace(), vad, People(tmp_path, vad), isolator=SimpleNamespace(clean=isolate))
    f._ref = np.ones(192, np.float32)
    f._buf, f.n = raw, len(raw)
    f._identified = True  # Also true once a voice has been classified as unknown.
    for turn, by, checks, mute in [(1, None, [], False), (2, "voice", [], False),
                                   (1, "conversation", [], False), (1, "voice", [(SR, 0.6)], False),
                                   (1, "voice", [], True)]:
        calls.clear()
        f.turns, f._checks = turn, checks
        f.speaker = {"id": "known" if by else None, "by": by}
        f._held = [(0, len(raw))]
        events = []
        assert f._send_held(events)
        result = np.concatenate([e["audio"] for e in events])
        if not mute:
            assert calls == [3 * SR] and np.array_equal(result, clean)
            continue
        assert calls == [3 * SR, 2 * SR]
        assert np.all(result[:2 * SR - PRE_ROLL] == 0)
        assert np.array_equal(result[2 * SR:2 * SR + 10 * FRAME], clean[2 * SR:2 * SR + 10 * FRAME])
        iso_step = next(p for p in reversed(f.timeline) if p["kind"] == "isolated")
        assert bool(iso_step.get("ending_retry")) == (not failed)
        assert result[2 * SR + 11 * FRAME] == pytest.approx(0.0001 if failed else 0.007)


@pytest.mark.parametrize(("gain", "score", "accept"), [(0.01, 0.128, False), (0.01, 0.31, True), (0.5, 0.128, True)])
def test_weak_opening_after_a_recognized_wake_word(tmp_path, vad, gain, score, accept):
    """A TV passes one window with the wake word. Check the actual clip before sending it raw."""
    checked = []

    def embed(audio):
        checked.append(len(audio))
        return np.array([score], np.float32)

    isolator = SimpleNamespace(clean=lambda audio, ref: audio * gain)
    f = Follow(FollowConfig(), SPEAKER_MODELS["accurate"], SimpleNamespace(embed=embed),
               vad, People(tmp_path, vad), isolator=isolator)
    f._identified = True
    f.speaker = {"id": "known", "by": "wake_word"}
    f._ref_kind, f._ref = "person", np.ones(1, np.float32)
    f._buf = np.full(4 * SR, 0.1, np.float32)
    f._wake_end = SR // 5
    f.n = 2 * SR
    events = []
    f._label_score = 0.308
    for i in range(14, 20):
        f._apply(i, "user", events)
    f._keep_alive(events)
    assert [e["type"] for e in events] == ["keepalive"]
    for i in range(20, 52):
        f._apply(i, "other", events)
    assert checked == ([9856] if gain < 0.1 else [])
    if accept:
        assert [e["type"] for e in events[:3]] == ["keepalive", "turn_start", "other_voice"]
        assert all(e["type"] == "audio" for e in events[3:-1])
        assert len(f.cleaned_audio()) == 9856 and events[-1]["type"] == "turn_end"
        assert f.turns == 1 and not f.left_out
        assert f.isolation_skipped == (gain < 0.1)
        return

    assert [e["type"] for e in events] == ["keepalive"]
    assert f.turns == 0 and f.left_out == 1 and not f.released and not f._user_speech
    assert f._first_turn is None and not f.isolation_skipped
    assert f.timeline[-1]["opening"] and f.timeline[-1]["left_out"]
    f.n = len(f._buf)
    f._label_score = 0.6
    for i in range(70, 95):
        f._apply(i, "user", events)
    f._end_turn(events)
    assert [e["turn"] for e in events if e["type"] in ("turn_start", "turn_end")] == [1, 1]
    assert f._first_turn[0] >= 52 * VAD_FRAME
    assert all(a >= 52 * VAD_FRAME for a, b in f.released)


@pytest.mark.parametrize("next_score", [0.308, 0.6])
def test_a_weak_opening_confirmed_by_more_speech_starts_once(tmp_path, vad, next_score):
    f = Follow(FollowConfig(), SPEAKER_MODELS["accurate"], SimpleNamespace(),
               vad, People(tmp_path, vad), isolator=SimpleNamespace(clean=lambda audio, ref: audio * 0.01))
    f._identified = True
    f.speaker = {"id": "known", "by": "wake_word"}
    f._ref_kind, f._ref = "person", np.ones(1, np.float32)
    f._buf = np.full(3 * SR, 0.1, np.float32)
    f.n = len(f._buf)
    events = []
    for i in range(14, 25):
        f._label_score = 0.308 if i < 20 else next_score
        f._apply(i, "user", events)
    assert [e["type"] for e in events] == ["turn_start"]
    for i in range(25, 58):
        f._apply(i, "other", events)
    assert [e["type"] for e in events if e["type"] != "audio"] == ["turn_start", "other_voice", "turn_end"]
    assert f.turns == 1 and f.isolation_skipped == 1


def test_trailing_background_detects_suppressed_pause_before_leaked_speech():
    # 0.8 s of user speech, 1.0 s of suppressed TV, 0.8 s of leaked TV, 0.4 s of muted tail.
    raw = np.full(3 * SR, 0.1, np.float32)
    clean = raw * 0.0005
    clean[4 * FRAME:16 * FRAME] = 0.1
    clean[36 * FRAME:52 * FRAME] = 0.08
    assert trailing_background(raw, clean, 0.7) == [(16 * FRAME, 36 * FRAME)]
    # Relaxed finished-speaking detection needs 1.25 s of suppressed pause.
    assert trailing_background(raw, clean, 1.25) == []
    # A natural pause in a quiet room has nothing suppressed and is left alone.
    quiet_room = raw.copy()
    quiet_room[16 * FRAME:36 * FRAME] = 0.0001
    assert trailing_background(quiet_room, clean, 0.7) == []

    muted = mute_trailing(clean, 16 * FRAME)
    stop = 16 * FRAME + PRE_ROLL
    assert np.array_equal(muted[:stop], clean[:stop])
    assert np.all(muted[stop + SR // 100:] == 0)


@pytest.mark.parametrize(("tail_score", "checks", "should_mute"), [
    (0.18, [], True),
    (0.42, [], False),
    (0.18, [(2 * SR + 2 * FRAME, 0.55)], False),
])
def test_follow_mutes_leaked_tv_after_command_but_keeps_user_continuation(tmp_path, vad, tail_score, checks, should_mute):
    raw = np.full(3 * SR, 0.1, np.float32)
    clean = raw * 0.0005
    clean[4 * FRAME:16 * FRAME] = 0.1
    clean[36 * FRAME:52 * FRAME] = 0.08

    f = Follow(FollowConfig(isolation_quiet_lead_s=0), SPEAKER_MODELS["accurate"],
               SimpleNamespace(embed=lambda audio: np.array([tail_score], np.float32)),
               vad, People(tmp_path, vad), isolator=SimpleNamespace(clean=lambda audio, ref: clean.copy()))
    f._ref = np.ones(1, np.float32)
    f._buf, f.n = raw, len(raw)
    f._identified = True
    f.turns = 1
    f._checks = checks
    f.speaker = {"id": "known", "by": "voice"}
    f._held = [(0, len(raw))]
    events = []
    assert f._send_held(events)
    result = np.concatenate([e["audio"] for e in events])
    stop = 16 * FRAME + PRE_ROLL
    assert np.array_equal(result[:stop], clean[:stop])
    iso_step = next(p for p in reversed(f.timeline) if p["kind"] == "isolated")
    if should_mute:
        assert np.all(result[stop + SR // 100:] == 0)
        assert iso_step["muted_after_s"] == pytest.approx((len(raw) - stop) / SR, abs=1e-3)
    else:
        assert np.array_equal(result, clean)
        assert "muted_after_s" not in iso_step


@pytest.mark.parametrize(("retry_supp_gain", "expect_retry_used"), [(0.05, True), (0.9, False)])
def test_short_first_turn_passthrough_retries_with_best_wake_slice(tmp_path, vad, retry_supp_gain, expect_retry_used):
    """When Isolation returns a short first turn untouched despite low checks, retry with the wake primer."""
    # Wake clip: first second is TV (low score), last 1.25 s is user (high score).
    wake = np.concatenate([np.full(SR, 0.05, np.float32), np.full(int(1.25 * SR), 0.2, np.float32)])
    raw = np.full(4 * SR, 0.1, np.float32)
    raw[SR:2 * SR] = 0.2
    calls = []

    def embed(audio):
        # User speech has amplitude ~0.2 in wake tail or isolated turn; TV has ~0.05.
        return np.array([0.6 if float(np.mean(np.abs(audio))) > 0.08 else 0.15], np.float32)

    def isolate(audio, ref):
        calls.append(len(audio))
        if len(calls) == 1:
            return audio.copy()  # Pass 1: 0 dB pass-through
        out = audio.copy()
        # Retry: keep user turn (up to 2 s in raw), attenuate TV tail (after 2 s in raw).
        pref = len(audio) - len(raw)
        out[pref + 2 * SR:] *= retry_supp_gain
        return out

    f = Follow(FollowConfig(isolation_quiet_lead_s=0), SPEAKER_MODELS["accurate"],
               SimpleNamespace(embed=embed), vad, People(tmp_path, vad),
               isolator=SimpleNamespace(clean=isolate))
    f._primer_raw = wake
    f._primer_emb = np.array([0.6], np.float32)
    f._ref, f._ref_kind = np.ones(1, np.float32), "person"
    f._identified = True
    f.speaker = {"id": "known", "by": "voice"}
    f._buf, f.n = raw, len(raw)
    f.turns = 1
    f._turn_user_s = 1.1
    f._checks = [(int(3.0 * SR), 0.15), (int(3.4 * SR), 0.12)]
    f._held = [(SR, int(2.5 * SR))]
    events = []
    assert f._send_held(events)
    assert len(calls) == 2
    # Retry used 1.25 s primer + 0.75 s gap + 4.0 s raw = 6.0 s.
    assert calls[1] == 6 * SR
    result = np.concatenate([e["audio"] for e in events])
    iso_step = next(p for p in reversed(f.timeline) if p["kind"] == "isolated")
    assert bool(iso_step.get("again")) == expect_retry_used
    if expect_retry_used:
        assert np.allclose(result[-SR // 4:], 0.1 * retry_supp_gain)
    else:
        assert np.allclose(result[-SR // 4:], 0.1)


def test_normalize_loudness_boosts_quiet_speech_without_touching_pauses_or_loud_turns(tmp_path, vad):
    # 0.6 s of quiet room (-72 dBFS), 0.8 s of far-field speech (-34 dBFS), 0.6 s of quiet room.
    quiet_turn = np.full(2 * SR, 0.00025, np.float32)
    quiet_turn[int(0.6 * SR):int(1.4 * SR)] = 0.02
    boosted, gain_db, from_db, to_db, peak_db = normalize_loudness(quiet_turn)
    assert gain_db == pytest.approx(12.0, abs=0.1)
    assert to_db == pytest.approx(from_db + gain_db, abs=0.1)
    assert peak_db is not None and float(np.max(np.abs(boosted))) <= 0.842
    # Speech middle gets boosted by ~4x (+12 dB) while quiet edges stay unboosted.
    assert float(np.mean(np.abs(boosted[int(0.8 * SR):int(1.2 * SR)]))) == pytest.approx(0.02 * (10 ** (12.0 / 20.0)), rel=0.05)
    assert float(np.mean(np.abs(boosted[:int(0.3 * SR)]))) == pytest.approx(0.00025, rel=0.05)

    # Normal-level speech (-20 dBFS) is left untouched and still reports its measured levels.
    normal_turn = np.full(SR, 0.1, np.float32)
    same, zero_gain, n_from, _, n_peak = normalize_loudness(normal_turn)
    assert zero_gain == 0.0 and np.array_equal(same, normal_turn)
    assert n_from == pytest.approx(-20.0, abs=0.1) and n_peak == pytest.approx(-20.0, abs=0.1)
    # Moderately quiet speech (-22 dBFS after Isolation, even if a loud TV was in raw) gets raised to -18 dBFS.
    bedroom_turn = np.full(SR, 0.079, np.float32)
    _, bed_gain, _, bed_to, _ = normalize_loudness(bedroom_turn)
    assert bed_gain == pytest.approx(4.0, abs=0.2) and bed_to == pytest.approx(-18.0, abs=0.2)

    # Follow._send_held records a loudness step on the Session timeline when gain is applied.
    f = Follow(FollowConfig(isolation_quiet_lead_s=0), SPEAKER_MODELS["accurate"],
               SimpleNamespace(), vad, People(tmp_path, vad),
               isolator=SimpleNamespace(clean=lambda audio, ref: quiet_turn.copy()))
    f._ref = np.ones(1, np.float32)
    f._buf, f.n = quiet_turn, len(quiet_turn)
    f._identified = True
    f.turns = 1
    f.speaker = {"id": "known", "by": "voice"}
    f._held = [(0, len(quiet_turn))]
    events = []
    assert f._send_held(events)
    loud_steps = [p for p in f.timeline if p["kind"] == "loudness"]
    assert len(loud_steps) == 1
    assert loud_steps[0]["gain_db"] == pytest.approx(12.0, abs=0.2)
    assert loud_steps[0]["to_db"] > loud_steps[0]["from_db"]
