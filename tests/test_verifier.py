"""The Wake Word Verifier: reading a wake word's sounds against what a
phoneme model heard and the audio it is given.

The reading is tested on made-up scores, so it needs no speech. The model
itself is tested on words said by espeak-ng, which skips where espeak-ng
isn't installed.
"""

from __future__ import annotations

import subprocess
from dataclasses import replace

import numpy as np
import pytest

from ground_control import aligner, verifier
from ground_control.audio import read_wav
from ground_control.models import (VERIFIER_FILE, VERIFIER_SHA256, VERIFIER_TOKENS_FILE, VERIFIER_TOKENS_SHA256,
                                   verified_path)
from ground_control.verifier import Verifier, clearly, features, read

from .conftest import MODELS, SR

needs_espeak = pytest.mark.skipif(aligner.espeak() is None, reason="espeak-ng is not installed")


def scores(frames: int, heard: dict[int, int], sounds: int, other: float = -8.0):
    """How well each of a word's ``sounds`` and silence fit each frame: a
    frame in ``heard`` is that sound of the word, every other frame is silence."""
    fits = np.full((sounds, frames), other)
    quiet = np.zeros(frames)
    for frame, sound in heard.items():
        quiet[frame] = other
        if sound >= 0:
            fits[sound, frame] = 0.0
    return fits, quiet


def test_a_word_that_is_exactly_what_was_heard_costs_nothing():
    fits, quiet = scores(40, {10: 0, 13: 1, 14: 1, 16: 2}, sounds=3)
    assert read(fits, quiet, 0, 39)[:3] == (0.0, 10, 16)


def test_a_sound_the_word_doesnt_have_costs_it():
    # Something else is heard between the word's second and third sound.
    fits, quiet = scores(40, {10: 0, 13: 1, 14: -1, 16: 2}, sounds=3)
    total, first, _, _ = read(fits, quiet, 0, 39)
    assert total == -8.0 and first == 10


def test_a_sound_of_the_word_that_wasnt_heard_costs_it():
    fits, quiet = scores(40, {10: 0, 16: 2}, sounds=3)
    total, first, last, _ = read(fits, quiet, 0, 39)
    assert total == -8.0 and first == 10 and last == 16


def test_what_is_heard_before_and_after_the_word_costs_nothing():
    fits, quiet = scores(40, {3: -1, 4: -1, 10: 0, 13: 1, 16: 2, 20: -1, 21: -1}, sounds=3)
    assert read(fits, quiet, 0, 39)[:3] == (0.0, 10, 16)


def test_the_word_has_to_end_where_the_engine_fired():
    fits, quiet = scores(40, {10: 0, 13: 1, 16: 2}, sounds=3)
    # Its last sound can't end before frame 20: the best is then a poor fit.
    total, _, last, _ = read(fits, quiet, 20, 39)
    assert total < 0.0 and last >= 20


def test_a_word_longer_than_the_audio_doesnt_fit():
    fits, quiet = scores(2, {0: 0, 1: 1}, sounds=5)
    assert read(fits, quiet, 0, 1)[1] == -1 and not any(read(fits, quiet, 0, 1)[3])


def test_the_frames_each_sound_was_laid_on_are_known():
    # The word is over with the first frame that completes it at the best cost.
    fits, quiet = scores(40, {10: 0, 11: 0, 13: 1, 16: 2, 17: 2}, sounds=3)
    total, first, last, laid = read(fits, quiet, 0, 39)
    assert (total, last) == (0.0, 16) and laid[1:] == [[13], [16]] and laid[0][-1] == 11 and first == laid[0][0]
    # A word whose last sound was never heard: it is laid on a frame of silence
    # after the sound before, at a cost, before whatever was said in its place.
    fits, quiet = scores(40, {10: 0, 13: 1, 16: -1, 17: -1}, sounds=3)
    fits[2, 14] = -2.0
    total, first, last, laid = read(fits, quiet, 0, 39)
    assert (total, first, last, laid) == (-2.0, 10, 14, [[10], [13], [14]])


def test_how_clearly_a_words_sounds_are_heard():
    heard = np.full((3, 10), -6.0)
    heard[0, 2], heard[1, 5], heard[2, 7] = -0.5, -1.0, -1.5
    assert clearly(heard) == pytest.approx(-1.0)
    # Each sound at its best frame, in order: the third can't come before the second.
    heard[2, 3] = 0.0
    assert clearly(heard) == pytest.approx(-1.0)
    assert clearly(np.zeros((5, 3))) == -20.0


def test_the_models_input_is_80_energies_every_10_ms():
    rng = np.random.default_rng(0)
    audio = rng.standard_normal(int(1.7 * SR)).astype(np.float32) * 0.1
    f = features(audio)
    assert f.shape == (170, 80) and f.dtype == np.float32 and np.isfinite(f).all()
    # Louder audio: the same energies, 20 dB up.
    assert np.allclose(features(audio * 10) - f, np.log(100.0), atol=1e-3)
    # Silence doesn't break the logarithm.
    assert np.isfinite(features(np.zeros(SR, dtype=np.float32))).all()


@pytest.fixture(scope="module")
def model() -> Verifier:
    if not (MODELS / VERIFIER_FILE).is_file():
        pytest.skip("the Wake Word Verifier's model is not in models/")
    return Verifier(verified_path(MODELS, VERIFIER_FILE, VERIFIER_SHA256),
                    verified_path(MODELS, VERIFIER_TOKENS_FILE, VERIFIER_TOKENS_SHA256), threads=2)


def say(text: str) -> np.ndarray:
    wav = subprocess.run(["espeak-ng", "-v", "en-us", "--stdout", text], capture_output=True, check=True).stdout
    audio = read_wav(wav, any_rate=True)
    loud = np.flatnonzero(np.abs(audio) > 0.02 * np.abs(audio).max())
    return audio[loud[0]:loud[-1] + 1] * 0.5


def room(seconds: float, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(int(seconds * SR)).astype(np.float32) * 0.001


def heard(word: np.ndarray, inside_s: float = 0.1, tail_s: float = 0.4):
    """A wake clip and a stream as a kiosk sends them: the engine fired
    ``inside_s`` before the word was over, the stream starts there and the
    wake clip runs ``tail_s`` past it."""
    everything = np.concatenate([room(1.0), word, room(2.0, seed=2)])
    start = SR + len(word) - int(inside_s * SR)
    return everything[: start + int(tail_s * SR)], everything[start:]


@needs_espeak
def test_a_wake_word_is_pronounced_in_the_models_own_sounds(model):
    assert model.pronunciations("Alexa") == [list("ɐlɛksə")]
    # In American and in British English, where they differ.
    assert model.pronunciations("Okay Nabu") == [list("oʊkeɪnɑbu"), list("əʊkeɪnɑbu")]
    assert model.pronunciations("Hey Jarvis") == [list("heɪdʒɑɹvɪs"), list("heɪdʒɑvɪs")]
    # And in the kiosk's language.
    assert len(model.pronunciations("Hey Jarvis", "fr")) == 3 and len(model.pronunciations("Alexa", "en-GB")) == 1
    assert model.pronunciations("") == [] and model.pronunciations("!") == []


@needs_espeak
@pytest.mark.parametrize("phrase, text", [("Okay Nabu", "okay nabu"), ("Alexa", "alexa")])
def test_a_wake_word_that_was_said_passes(model, phrase, text):
    clip, stream = heard(say(text))
    found = model.check(clip, stream[: int(0.3 * SR)], phrase, "en")
    assert found.said and found.gap >= found.needs and found.sure >= found.sure_needs and found.last >= found.last_needs
    assert found.last >= found.weakest >= found.weakest_needs
    # What the model heard there, for the session's page: mostly the wake word's own sounds.
    assert len(found.heard) >= len(found.phonemes) - 2 and set(found.heard) & set(found.phonemes)
    # The wake word's own stretch of audio, for a voice check of it.
    assert found.stretch is not None and 0.4 * SR <= len(found.stretch) <= 1.7 * SR


@needs_espeak
@pytest.mark.parametrize("phrase, text", [("Okay Nabu", "okay maybe"), ("Alexa", "election"),
                                          ("Hey Jarvis", "what time is it")])
def test_other_speech_the_engine_fired_on_doesnt_pass(model, phrase, text):
    clip, stream = heard(say(text))
    found = model.check(clip, stream[: int(0.3 * SR)], phrase, "en")
    assert not found.said and found.gap < found.needs


@needs_espeak
def test_an_oo_said_further_forward_counts_for_the_wake_words_oo(model):
    """British and Australian speakers: the model hears "ü" or "ö" for the "oo" of "Nabu"."""
    ids = model._alike("u")
    assert {model.vocab[c] for c in "uʊoyø"} <= set(ids)
    # One way only: a wake word with an "ü" isn't an "oo", and no other vowel gains anything.
    assert model.vocab["u"] not in model._alike("y") and model.vocab["y"] not in model._alike("o")


@needs_espeak
def test_b_and_v_count_for_each_other(model):
    """A v between two vowels is often heard as a b ("Ok Nova") and a b as a v ("Okay Nabu")."""
    assert model.vocab["v"] in model._alike("b") and model.vocab["b"] in model._alike("v")
    # No other consonant counts for another.
    assert model._alike("p") == [model.vocab["p"]] and model._alike("m") == [model.vocab["m"]]
    assert model._alike("d") == [model.vocab["d"]] and model._alike("s") == [model.vocab["s"]]


@pytest.mark.parametrize(("ending", "gap", "last", "sure", "weakest", "accepted", "needed"), [
    ("s", -0.5, -3.0, -1.5, -5.0, True, -3.0),
    ("s", -0.501, -2.6, -1.0, -2.6, False, -2.2),
    ("s", -0.4, -3.001, -1.0, -3.001, False, -3.0),
    ("s", -0.4, -2.6, -1.6, -2.6, False, -3.0),
    ("s", -0.4, -2.6, -1.0, -5.1, False, -3.0),
    ("z", -0.4, -2.6, -1.0, -2.6, False, -2.2),
    ("ə", -0.4, -2.6, -1.0, -2.6, False, -2.2),
])
def test_only_a_close_match_can_have_a_quiet_final_s(
    model, monkeypatch, ending, gap, last, sure, weakest, accepted, needed,
):
    # Use the best pronunciation, even if the spelling or another pronunciation differs.
    monkeypatch.setattr(model, "pronunciations", lambda phrase, lang: [list("as"), list("az"), list("aə")])

    def match(audio, fired, targets):
        return verifier._Match(gap, sure, [weakest, last], ["a", ending], 0, len(audio) / SR, "", 0.02)

    monkeypatch.setattr(model, "_match", match)
    check = model.check(room(2.2), room(0.3, seed=2), "Custom")
    assert check.said is accepted
    assert check.last_needs == needed
    assert check.needs == verifier.MIN_GAP
    assert not model.check(room(2.2), room(0.3, seed=2), "Custom", min_gap=-0.3, fired=2 * SR).said


def noisy_clip(*, level=0.006, burst_at=1.25):
    """Steady room noise, a louder low tone and a short high-frequency burst."""
    audio = room(1.7)
    t = np.arange(len(audio)) / SR
    audio[t >= 1.1] += level * np.sin(2 * np.pi * 300 * t[t >= 1.1])
    if burst_at is not None:
        hit = (t >= burst_at) & (t < burst_at + 0.06)
        audio[hit] += 0.006 * np.sin(2 * np.pi * 5500 * t[hit])
    return audio


@pytest.mark.parametrize("sounds", ["ɐlɛksə", "tɪmoko", "heɪdʒɑvɪs"])
def test_noise_check_uses_the_aligned_sounds_and_preserves_strictness(model, monkeypatch, sounds):
    own = [-1.3] * len(sounds)
    own[1], own[3] = -3.8, -3.6
    match = verifier._Match(-0.8, -2.1, own, list(sounds), 1.0, 1.4, "", 0.02)
    monkeypatch.setattr(model, "pronunciations", lambda phrase, lang: [match.target])
    monkeypatch.setattr(model, "_match", lambda audio, fired, targets: match)
    audio = noisy_clip()
    check = model.check(audio, audio[:0], "Custom", fired=22400)
    assert check.said and check.sure == -2.1 and check.sure_needs == -2.2
    assert check.weakest == -3.8 and check.last == -1.3
    assert not model.check(audio, audio[:0], "Custom", fired=22400, min_gap=-0.7).said
    match.gap = -0.9
    assert not model.check(audio, audio[:0], "Custom", fired=22400).said
    match.gap = -0.8
    match.sure = -2.3
    assert not model.check(audio, audio[:0], "Custom", fired=22400).said
    match.sure = -2.1
    # A weaker final /s/ cannot use both allowances, even at the Strict gap.
    match.gap = -0.4
    own[-1] = -2.6
    assert not model.check(audio, audio[:0], "Custom", fired=22400).said


def test_noise_check_requires_a_distinct_word_near_detection():
    match = verifier._Match(-0.7, -2.0, [-1, -3, -1, -3, -1, -1], list("tɪmoko"), 1.1, 1.4, "", 0.02)
    assert verifier._stands_out(noisy_clip(), 22400, match)
    assert not verifier._stands_out(noisy_clip(level=0), 22400, match)
    assert not verifier._stands_out(noisy_clip(level=0.1), 22400, match)
    assert not verifier._stands_out(noisy_clip(burst_at=None), 22400, match)
    assert not verifier._stands_out(noisy_clip(burst_at=1.5), 22400, match)
    assert not verifier._stands_out(noisy_clip(), 19200, match)
    assert not verifier._stands_out(noisy_clip()[:25000], 22400, match)
    match.start_s = 1.2
    assert not verifier._stands_out(noisy_clip(), 22400, match)
    match.start_s = 0.5
    assert not verifier._stands_out(noisy_clip(), 22400, match)


@pytest.mark.parametrize("own", [
    [-1, -3, -1, -1, -1],        # Too few sounds.
    [-3, -3, -1, -3, -1, -1],    # Too many weak sounds.
    [-1, -4.5, -1, -3, -1, -1],  # One sound has too little evidence.
    [-1, -3, -1, -1, -3, -2],    # The ending is unclear.
])
def test_noise_cannot_excuse_missing_sounds(own):
    match = verifier._Match(-0.7, -2.0, own, list("tɪmoko")[:len(own)], 1.1, 1.4, "", 0.02)
    assert not verifier._stands_out(noisy_clip(), 22400, match)


def test_duration_includes_the_last_frame_but_needs_a_distinct_ending():
    # Twelve 21 ms frames cover 252 ms. Their starts are only 231 ms apart.
    match = verifier._Match(-0.6, -1.8, [-1, -3, -1, -3, -1, -1], list("tɪmoko"), 1.17, 1.401, "", 0.021)
    assert match.duration_s == pytest.approx(0.252)
    audio = noisy_clip()
    assert not verifier._stands_out(audio, 22400, match)  # Ongoing speech.
    audio[-1600:] = room(0.1)
    assert verifier._stands_out(audio, 22400, match)
    assert not verifier._stands_out(audio, 22400, replace(match, start_s=1.191))
    assert not verifier._stands_out(audio[:23000], 22400, match)


@pytest.fixture
def quiet_match():
    return verifier._Match(-1.2, -1.4, [-1, -3, -1, -3, -1, -1], list("tɪmoko"), 1.1, 1.4, "first", 0.021)


def test_quiet_retry_respects_strictness_and_preserves_the_original_recording(model, monkeypatch, quiet_match):
    audio = noisy_clip()
    audio[-1600:] = room(0.1)
    audio[3000] = 0.4  # Less than 12 dB of headroom.
    original = audio.copy()
    retry = replace(quiet_match, gap=-0.95, sure=-1.2, start_s=1.12, heard="retry")
    calls = []

    def match(x, fired, targets):
        calls.append(x)
        return quiet_match if len(calls) == 1 else retry

    monkeypatch.setattr(model, "pronunciations", lambda phrase, lang: [quiet_match.target])
    monkeypatch.setattr(model, "_match", match)
    check = model.check(audio, audio[:0], "Custom", fired=22400)
    assert check.said and check.heard == "retry" and check.gap == -0.95
    assert len(calls) == 2 and np.allclose(calls[1], original * 2.5)
    assert np.array_equal(audio, original)
    a, b = quiet_match.bounds(len(audio))
    assert np.array_equal(check.stretch, original[a:b])
    calls.clear()
    quiet_match.gap = -1.05
    strict = model.check(audio, audio[:0], "Custom", fired=22400, min_gap=-0.85)
    assert len(calls) == 2 and not strict.said and strict.heard == "first"


def test_retry_can_recover_a_quiet_word_in_noise(model, monkeypatch, quiet_match):
    audio = noisy_clip()
    audio[-1600:] = room(0.1)
    first = replace(quiet_match, gap=-0.6, sure=-2.23)
    retry = replace(first, sure=-2.01)
    calls = []

    def match(x, fired, targets):
        calls.append(x)
        return first if len(calls) == 1 else retry

    monkeypatch.setattr(model, "pronunciations", lambda phrase, lang: [first.target])
    monkeypatch.setattr(model, "_match", match)
    check = model.check(audio, audio[:0], "Custom", fired=22400)
    assert check.said and check.sure == -2.01 and check.sure_needs == -2.2
    assert len(calls) == 2 and np.allclose(calls[1], audio * 4)


@pytest.mark.parametrize(("first_scores", "retry_scores"), [
    ((-0.84, -1.54), (-0.94, -1.38)),  # The speech is clearer but the pronunciation is worse.
    ((-1.2, -1.2), (-0.95, -1.4)),     # The pronunciation is closer but the speech is less clear.
])
def test_retry_cannot_trade_clarity_for_pronunciation(model, monkeypatch, quiet_match, first_scores, retry_scores):
    audio = noisy_clip(burst_at=None)
    audio[-1600:] = room(0.1)
    scores = iter([first_scores, retry_scores])

    def match(x, fired, targets):
        gap, sure = next(scores)
        return replace(quiet_match, gap=gap, sure=sure)

    monkeypatch.setattr(model, "pronunciations", lambda phrase, lang: [quiet_match.target])
    monkeypatch.setattr(model, "_match", match)
    check = model.check(audio, audio[:0], "Custom", fired=22400)
    assert next(scores, None) is None
    assert not check.said and (check.gap, check.sure) == first_scores


def test_no_retry_for_clear_speech_continuous_audio_or_distant_matches(model, monkeypatch, quiet_match):
    calls = []
    monkeypatch.setattr(model, "pronunciations", lambda phrase, lang: [quiet_match.target])

    def match(x, fired, targets):
        calls.append(x)
        return candidate

    monkeypatch.setattr(model, "_match", match)
    continuous = noisy_clip()
    quiet = continuous.copy()
    quiet[-1600:] = room(0.1)
    for clip, candidate, said in [
        (continuous, quiet_match, False),
        (quiet, replace(quiet_match, gap=-0.4), True),
        (quiet, replace(quiet_match, gap=-1.9), False),
        (quiet, replace(quiet_match, sure=-2.0), False),
        (quiet, replace(quiet_match, gap=-0.6, sure=-2.5), False),
        (quiet, replace(quiet_match, own=[-1] * 5 + [-2.6]), False),
        (quiet, replace(quiet_match, end_s=1.31), False),
        (quiet * 0.01, quiet_match, False),
        (quiet * 20, quiet_match, False),
    ]:
        calls.clear()
        assert model.check(clip, clip[:0], "Custom", fired=22400).said is said
        assert len(calls) == 1


@pytest.mark.parametrize("change", [
    {"start_s": 1.0}, {"end_s": 1.48}, {"target": list("tɪmoka")}, {"own": [-1] * 5 + [-2.6]}, None,
])
def test_retry_cannot_change_the_word_or_skip_a_rejection(model, monkeypatch, quiet_match, change):
    audio = noisy_clip()
    audio[-1600:] = room(0.1)
    calls = []

    def match(x, fired, targets):
        calls.append(x)
        if len(calls) == 1:
            return quiet_match
        if change is None:
            raise RuntimeError("retry failed")
        return replace(quiet_match, gap=-0.1, heard="other", **change)

    monkeypatch.setattr(model, "pronunciations", lambda phrase, lang: [quiet_match.target])
    monkeypatch.setattr(model, "_match", match)
    check = model.check(audio, audio[:0], "Custom", fired=22400)
    assert len(calls) == 2 and not check.said and check.heard == "first"


@needs_espeak
def test_a_stricter_check_asks_for_a_closer_fit(model):
    from ground_control.verifier import STRICTNESS

    assert [STRICTNESS[k] for k in sorted(STRICTNESS)] == sorted(STRICTNESS.values())
    clip, stream = heard(say("alexa"))
    lenient = model.check(clip, stream[: int(0.3 * SR)], "Alexa", "en", min_gap=STRICTNESS[1])
    assert lenient.said and lenient.needs == STRICTNESS[1] == verifier.MIN_GAP
    # The same wake word against a gap it doesn't reach.
    strict = model.check(clip, stream[: int(0.3 * SR)], "Alexa", "en", min_gap=lenient.gap + 0.1)
    assert not strict.said and strict.gap == lenient.gap


@needs_espeak
def test_a_stream_that_starts_after_the_wake_clip_is_left_out_of_the_check(model):
    """After a chime the stream has nothing of the wake clip, which then
    runs 0.4 s past the moment the engine fired by itself."""
    clip, _ = heard(say("okay nabu"))
    later = np.concatenate([say("what time is it"), room(0.5)])
    alone = model.check(clip, np.zeros(0, dtype=np.float32), "Okay Nabu", "en")
    found = model.check(clip, later[: int(0.3 * SR)], "Okay Nabu", "en")
    assert found.said and found.gap == alone.gap


@pytest.mark.parametrize("tail_ms", [160, 200, 240, 300, 400])
def test_a_chime_keeps_the_recorded_ending_and_excludes_later_speech(tail_ms):
    """A kiosk keeps two seconds before detection and up to 400 ms after."""
    clip = room(2.0 + tail_ms / 1000)
    later = room(0.3, seed=2)
    recorded = clip[9600:36800]  # 1.4 s before detection and up to 0.3 s after

    class Capture(Verifier):
        def __init__(self):
            pass

        def pronunciations(self, phrase, language):
            return [list("heɪdʒɑɹvɪs")]

        def _match(self, audio, fired, targets):
            assert fired == 22400
            assert len(audio) == 27200
            assert np.array_equal(audio[:len(recorded)], recorded)
            assert not audio[len(recorded):].any()
            return verifier._Match(0, 0, [0] * len(targets[0]), targets[0], 0, len(audio) / SR, "", 0.02)

    result = Capture().check(clip, later, "Hey Jarvis")
    assert result.said
    assert np.array_equal(result.stretch, recorded)


@needs_espeak
def test_short_wake_clip_with_overlap_uses_the_stream_instead_of_padding(model):
    clip = room(2.2)
    stream = np.concatenate([clip[32000:], room(0.1, seed=2)])
    expected = model.check(np.concatenate([clip[:32000], stream]), stream[:0], "Hey Jarvis", fired=32000)
    found = model.check(clip, stream, "Hey Jarvis")
    assert (found.gap, found.last, found.weakest) == (expected.gap, expected.last, expected.weakest)


@needs_espeak
def test_the_kiosk_can_say_where_the_engine_fired(model):
    clip, stream = heard(say("okay nabu"), tail_s=0.3)
    there = model.check(clip, np.zeros(0, dtype=np.float32), "Okay Nabu", "en", fired=len(clip) - int(0.3 * SR))
    assert there.said and there.gap == model.check(clip, stream[: int(0.3 * SR)], "Okay Nabu", "en").gap


@needs_espeak
def test_with_nothing_to_judge_by_there_is_no_answer(model):
    clip, stream = heard(say("okay nabu"))
    # No pronunciation. Then too little of the wake clip before the engine fired.
    assert model.check(clip, stream, "", "en") is None
    assert model.check(clip[-int(0.6 * SR):], stream, "Okay Nabu", "en") is None


def test_the_service_loads_the_wake_word_verifier_once_and_only_while_it_is_on(cfg):
    from ground_control.service import GroundControl

    vm = GroundControl(cfg)
    try:
        assert vm._verifier is None and vm.settings()["verifier"] is True
        if aligner.espeak() is None:
            assert vm.settings()["verifier_missing"] == "espeak-ng" and vm.verifier() is None
            return
        assert vm.settings()["verifier_missing"] is None
        loaded = vm.verifier()
        assert loaded is not None and vm.verifier() is loaded
        vm.update_settings({"verifier": False})
        assert vm.verifier() is None and vm.settings()["verifier"] is False
    finally:
        vm.close()


def test_without_its_model_the_wake_word_verifier_doesnt_run(cfg, tmp_path):
    """An install without the model file: sessions go on unchecked and the Settings page says why."""
    import dataclasses
    import shutil

    from ground_control.service import GroundControl

    models = tmp_path / "models"
    shutil.copytree(MODELS, models, ignore=shutil.ignore_patterns(VERIFIER_FILE))
    vm = GroundControl(dataclasses.replace(cfg, models_dir=models))
    try:
        assert vm.settings()["verifier_missing"] == "model" and vm.verifier() is None
        assert not vm.status.errors
    finally:
        vm.close()


def test_strictness_is_a_setting_from_1_to_5(cfg):
    from ground_control.service import GroundControl

    vm = GroundControl(cfg)
    try:
        assert vm.settings()["verifier_strictness"] == 1
        vm.update_settings({"verifier_strictness": 4})
        assert vm.settings()["verifier_strictness"] == 4
        for wrong in (0, 6, 2.5, "3", True, None):
            with pytest.raises(ValueError):
                vm.update_settings({"verifier_strictness": wrong})
        assert vm.settings()["verifier_strictness"] == 4
    finally:
        vm.close()
    # It is kept across a restart.
    vm = GroundControl(cfg)
    try:
        assert vm.settings()["verifier_strictness"] == 4
    finally:
        vm.close()


@needs_espeak
def test_a_session_is_checked_with_the_kiosks_strictness_or_the_services(cfg, monkeypatch):
    from ground_control.service import GroundControl
    from ground_control.verifier import STRICTNESS

    vm = GroundControl(cfg)
    try:
        asked = []

        class Checks:
            def check(self, anchor, head, phrase, language, min_gap=None, fired=None):
                asked.append(min_gap)
                return None

        monkeypatch.setattr(vm, "verifier", lambda: Checks())
        clip, stream = heard(say("alexa"))
        wake = {"wake_word": "Alexa", "language": "en", "interaction": "wake_word"}
        vm.update_settings({"verifier_strictness": 2})
        for own in (None, 5, 9):
            f = vm.new_follow("anyone", clip, (), None, False, wake, None, None, True, True, True, None, None, own)
            f.feed(stream[:SR])
        vm.verify_ahead(clip, len(clip) - int(0.4 * SR), wake, strictness=3)
        assert asked == [STRICTNESS[2], STRICTNESS[5], STRICTNESS[2], STRICTNESS[3]]
    finally:
        vm.close()
