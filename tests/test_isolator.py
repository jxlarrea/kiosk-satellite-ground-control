"""The Voice Isolator, on its own and in follow mode.

Follow mode holds a turn's audio and sends it at the end of the turn, cleaned.
The real model is checked on a voice over another voice talking at the same
level, the case follow mode alone can't fix.
"""

from __future__ import annotations

import numpy as np
import pytest

from ground_control.follow import Follow, FollowConfig
from ground_control.isolator import WINDOW, Isolator
from ground_control.models import ISOLATOR_FILE, SPEAKER_MODELS
from ground_control.vad import FRAME

from .conftest import MODELS, SR, chunks
from .test_follow import Script, held_out, household, of, silence  # noqa: F401 - household is a fixture

ACCURATE = SPEAKER_MODELS["accurate"]


class Halves:
    """Stands in for the isolator: half the level, and what it was given."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, np.ndarray]] = []

    def clean(self, audio: np.ndarray, voiceprint: np.ndarray) -> np.ndarray:
        self.calls.append((len(audio), voiceprint.copy()))
        return audio * 0.5


def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    est, ref = est - est.mean(), ref - ref.mean()
    proj = (est @ ref) / (ref @ ref) * ref
    return float(10 * np.log10((proj @ proj) / ((est - proj) @ (est - proj)) + 1e-12))


def test_a_turn_goes_out_cleaned_when_it_ends(household, speakers, voice, vad, embedder):
    people, ana, _ = household
    user, tv = held_out(speakers[0]), voice[speakers[2]]["test"]
    s = (Script().add("quiet", silence(0.3)).add("user", user[2 * SR:5 * SR]).add("tv", tv[:2 * SR])
         .add("user", user[6 * SR:8 * SR]).add("quiet", silence(1.5)))
    iso = Halves()
    f = Follow(FollowConfig(loudness_max_gain_db=0), ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)], isolator=iso)
    events = []
    for c in chunks(s.audio):
        events += f.feed(c)
    events += f.finish()
    speech = [e for e in events if not (e.get("keepalive") or e.get("tail"))]
    kinds = [e["type"] for e in speech]
    # Only a little silence goes out during a turn: each turn's audio comes
    # right before its end, in pieces of half a second at most.
    for i, k in enumerate(kinds):
        if k == "audio":
            assert kinds[i + 1] in ("audio", "turn_end")
    assert max(len(e["audio"]) for e in of(speech, "audio")) <= SR // 2
    assert len(iso.calls) == len(of(events, "turn_end"))
    # The isolator gets the user's own voiceprint, and what goes out is its
    # output cut to what follow mode released.
    assert np.allclose(iso.calls[0][1], f._ref)
    sent = np.concatenate([e["audio"] for e in of(speech, "audio")])
    raw = s.audio
    expected = np.concatenate([raw[a:b] for a, b in f.released]) * 0.5
    assert np.allclose(sent, expected)
    # A turn after the first is held with a little of the speech before it (``judge_lead_s``),
    # here the TV's last half second: the real Isolation takes that out, this stand-in doesn't.
    assert s.released_from("tv", f.released) <= 0.7
    assert "isolated_ms" in of(events, "stats")[0]
    # The saved audio is the speech alone, without the silence.
    assert np.allclose(f.cleaned_audio(), expected)


class Absent:
    """An isolator that takes the user for absent in some turns: near silence
    for those, as the real model answers a voiceprint it doesn't hear."""

    def __init__(self, turns: set[int], level: float = 0.005) -> None:
        self.turns, self.level, self.calls = turns, level, 0

    def clean(self, audio: np.ndarray, voiceprint: np.ndarray) -> np.ndarray:
        self.calls += 1
        return audio * (self.level if self.calls in self.turns else 0.5)


def test_a_turn_isolation_returns_as_near_silence_goes_on_as_it_was(household, speakers, voice, vad, embedder):
    """The Voice Isolator now and then takes the user for absent in a short
    command and returns it 40 dB quieter. Follow retries once with the wake
    word primer and if the turn still comes back as near silence it reaches
    the assistant as Trimming left it."""
    people, _, _ = household
    user, tv = held_out(speakers[0]), voice[speakers[2]]["test"]
    s = (Script().add("quiet", silence(0.3)).add("user", user[2 * SR:5 * SR]).add("tv", tv[:2 * SR])
         .add("user", user[6 * SR:8 * SR]).add("quiet", silence(1.5)))
    f = Follow(FollowConfig(loudness_max_gain_db=0), ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)], isolator=Absent({1, 2}))
    events = []
    for c in chunks(s.audio):
        events += f.feed(c)
    events += f.finish()
    steps = [p for p in f.timeline if p["kind"] == "isolated"]
    assert len(steps) >= 2
    # Both passes on the first turn came back 46 dB quieter: not used and recorded as skipped.
    assert steps[0]["skipped"] is True and steps[0]["kept_db"] == -46
    assert all("skipped" not in p for p in steps[1:])
    assert of(events, "stats")[0]["isolation_skipped"] == 1 and f.isolation_skipped == 1
    sent = np.concatenate([e["audio"] for e in of(events, "audio") if not (e.get("keepalive") or e.get("tail"))])
    raw = np.concatenate([s.audio[a:b] for a, b in f.released])
    first = int(round(of(events, "turn_end")[0]["t"] * SR)) - f.released[0][0]
    turn1 = sum(b - a for a, b in f.released if b <= f.released[0][0] + first + 1)
    assert np.allclose(sent[:turn1], raw[:turn1])              # as Trimming left it
    assert np.allclose(sent[turn1:], raw[turn1:] * 0.5)        # the next turn: Isolation's output
    # When the wake-primed retry recovers the voice, Isolation's output goes out instead of raw audio.
    f_rec = Follow(FollowConfig(), ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)], isolator=Absent({1}))
    ev_rec = [e for c in chunks(s.audio) for e in f_rec.feed(c)] + f_rec.finish()
    steps_rec = [p for p in f_rec.timeline if p["kind"] == "isolated"]
    assert steps_rec[0].get("again") is True and "skipped" not in steps_rec[0] and f_rec.isolation_skipped == 0
    assert "isolation_skipped" not in of(ev_rec, "stats")[0]
    # A turn that is only a little quieter is Isolation doing its work.
    f = Follow(FollowConfig(), ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)],
               isolator=Absent({1, 2}, level=0.15))
    events = [e for c in chunks(s.audio) for e in f.feed(c)] + f.finish()
    assert "isolation_skipped" not in of(events, "stats")[0]
    assert not [p for p in f.timeline if p["kind"] == "isolated" and p.get("skipped")]


class Lost:
    """An isolator on a GPU that doesn't answer for some turns (the Vulkan image)."""

    def __init__(self, turns: set[int]) -> None:
        self.turns, self.calls = turns, 0

    def clean(self, audio: np.ndarray, voiceprint: np.ndarray) -> np.ndarray:
        from ground_control.vulkan import Failed

        self.calls += 1
        if self.calls in self.turns:
            raise Failed("the GPU's process ended (exit code -6)")
        return audio * 0.5


def test_a_turn_the_gpu_doesnt_answer_for_goes_on_as_it_was(household, speakers, voice, vad, embedder):
    """A GPU driver can reset the GPU under Isolation. The command it was
    working on reaches the assistant as Trimming left it, and the next one is
    cleaned again."""
    people, _, _ = household
    user, tv = held_out(speakers[0]), voice[speakers[2]]["test"]
    s = (Script().add("quiet", silence(0.3)).add("user", user[2 * SR:5 * SR]).add("tv", tv[:2 * SR])
         .add("user", user[6 * SR:8 * SR]).add("quiet", silence(1.5)))
    f = Follow(FollowConfig(), ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)], isolator=Lost({1}))
    events = [e for c in chunks(s.audio) for e in f.feed(c)] + f.finish()
    steps = [p for p in f.timeline if p["kind"] == "isolated"]
    assert len(steps) >= 2
    assert steps[0].get("failed") is True and steps[0]["skipped"] is True and "kept_db" not in steps[0]
    assert all("skipped" not in p for p in steps[1:])
    stats = of(events, "stats")[0]
    assert stats["isolation_failed"] == 1 and "isolation_skipped" not in stats
    sent = np.concatenate([e["audio"] for e in of(events, "audio") if not (e.get("keepalive") or e.get("tail"))])
    raw = np.concatenate([s.audio[a:b] for a, b in f.released])
    first = int(round(of(events, "turn_end")[0]["t"] * SR)) - f.released[0][0]
    turn1 = sum(b - a for a, b in f.released if b <= f.released[0][0] + first + 1)
    assert np.allclose(sent[:turn1], raw[:turn1])              # as Trimming left it
    assert np.allclose(sent[turn1:], raw[turn1:] * 0.5)        # the next turn: Isolation's output


def test_a_held_turn_keeps_the_stream_open(household, speakers, voice, vad, embedder):
    """Home Assistant Cloud's speech-to-text gives up on a stream that gets
    nothing for about 6 s, so a held turn sends a little silence as it goes."""
    people, _, _ = household
    user = held_out(speakers[0])
    s = Script().add("quiet", silence(0.3)).add("user", user[2 * SR:8 * SR]).add("quiet", silence(1.5))
    f = Follow(FollowConfig(), ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)], isolator=Halves())
    out, end = [], None
    for i, c in enumerate(chunks(s.audio)):
        for e in f.feed(c):
            now = (i + 1) * len(c) / SR
            if e["type"] == "audio":
                out.append((now, bool(e.get("keepalive")), e["audio"]))
            if e["type"] == "keepalive":
                out.append((now, True, None))
            if e["type"] == "turn_end" and end is None:
                end = now
    first = next(t for t, keep, _ in out if keep)
    before_end = [t for t, _, _ in out if t < end]
    # Something goes out at least every 0.6 s until the turn is sent: keepalive
    # events before the turn starts, silence while it is held.
    assert first < 1.5
    assert max(b - a for a, b in zip(before_end, before_end[1:])) <= 0.6
    held = [a for _, keep, a in out if keep and a is not None]
    assert held and all(not a.any() and len(a) == int(0.02 * SR) for a in held)


def test_without_the_isolator_audio_goes_out_as_it_comes(household, speakers, voice, vad, embedder):
    people, _, _ = household
    user = held_out(speakers[0])
    s = Script().add("quiet", silence(0.3)).add("user", user[2 * SR:6 * SR]).add("quiet", silence(1.5))
    f = Follow(FollowConfig(), ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)])
    first_audio = None
    for i, c in enumerate(chunks(s.audio)):
        if any(e["type"] == "audio" for e in f.feed(c)) and first_audio is None:
            first_audio = (i + 1) * 1280 / SR
    assert first_audio is not None and first_audio < 4.0


def test_long_audio_runs_in_overlapping_windows():
    """Through an identity model, the windows and their fades add up to the input."""
    iso = Isolator.__new__(Isolator)
    iso._lock = __import__("threading").Lock()
    iso.calls = 0
    iso._run = lambda audio, voiceprint: audio
    x = np.random.default_rng(0).standard_normal(int(2.6 * WINDOW)).astype(np.float32) * 0.1
    assert np.allclose(iso.clean(x, np.ones(192, np.float32)), x, atol=1e-6)


@pytest.fixture(scope="module")
def isolator():
    if not (MODELS / ISOLATOR_FILE).is_file():
        pytest.skip("no Voice Isolator model")
    return Isolator(MODELS / ISOLATOR_FILE, threads=4)


def test_the_model_carries_its_license(isolator):
    meta = isolator.session.get_modelmeta().custom_metadata_map
    assert meta["license"].startswith("Kiosk Satellite Ground Control Voice Isolator License")
    assert "Copyright" in meta["copyright"]
    assert isolator.version == meta["version"]


def test_the_user_is_kept_and_another_voice_under_them_removed(household, speakers, voice, isolator):
    people, ana, _ = household
    user, other = held_out(speakers[0])[2 * SR:5 * SR], held_out(speakers[2])[2 * SR:5 * SR]
    other = other * (np.sqrt(np.mean(user ** 2)) / np.sqrt(np.mean(other ** 2)))  # the same level
    mix = (user + other).astype(np.float32)
    ids, rows = people.voiceprints("accurate")
    out = isolator.clean(mix, rows[ids.index(ana.id)])
    assert len(out) == len(mix)
    assert si_sdr(out, user) - si_sdr(mix, user) >= 6.0
    # Its level stays the user's.
    assert abs(20 * np.log10(np.sqrt(np.mean(out ** 2)) / np.sqrt(np.mean(user ** 2)))) < 3.0


def test_a_short_command_is_isolated_with_the_users_profile(household, speakers, voice, vad, embedder):
    """A command too short to identify alone is identified when it ends, from
    the wake word and the command together. Isolation runs after that, so it
    gets the user's profile, not the weaker guess from the wake word."""
    people, ana, _ = household
    user = held_out(speakers[0])
    anchor, command = user[9 * SR:10 * SR], user[int(10.2 * SR):int(11.1 * SR)]
    s = Script().add("quiet", silence(0.3)).add("user", command).add("quiet", silence(1.5))
    iso = Halves()
    f = Follow(FollowConfig(policy="people", people=(ana.id,)), ACCURATE, embedder, vad, people, anchor=anchor,
               isolator=iso)
    events = []
    for c in chunks(s.audio):
        events += f.feed(c)
    events += f.finish()
    assert next(t for t in f.timeline if t["kind"] == "anchor")["score"] < ACCURATE.threshold
    assert of(events, "speaker")[-1]["id"] == ana.id
    ids, rows = people.voiceprints("accurate")
    assert len(iso.calls) == 1 and np.allclose(iso.calls[0][1], rows[ids.index(ana.id)])
    # Who it is comes before the speech, and the speech before the end of the
    # turn. Only the keepalive silence can go out earlier.
    kinds = [e["type"] for e in events if not (e.get("keepalive") or e.get("tail"))]
    assert kinds.index("speaker") < kinds.index("audio") < kinds.index("turn_end")


def test_each_kiosk_chooses_isolation(cfg, isolator):
    """The service's setting allows Isolation, a kiosk's own switch picks it.
    A kiosk that doesn't say (an older Kiosk Satellite) gets it."""
    from ground_control.service import GroundControl

    vm = GroundControl(cfg)
    try:
        vm.update_settings({"isolator": True})
        assert vm.new_follow().isolator is not None
        assert vm.new_follow(isolation=False).isolator is None
        vm.update_settings({"isolator": False})
        assert vm.new_follow(isolation=True).isolator is None
    finally:
        vm.close()


def test_the_stream_stays_open_before_the_first_speech(household, speakers, voice, vad, embedder):
    """A pause after the wake word sends nothing for seconds: Home Assistant
    Cloud would give up after about 6 s (#4). Until speech goes out, keepalive
    events ask the kiosk to send silence. They aren't audio, so the kiosk still
    knows nobody has talked yet."""
    people, _, _ = household
    user = held_out(speakers[0])
    for isolator in (None, Halves()):
        s = Script().add("quiet", silence(6.0)).add("user", user[2 * SR:5 * SR]).add("quiet", silence(1.5))
        f = Follow(FollowConfig(), ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)], isolator=isolator)
        out, turn_at = [], None
        for i, c in enumerate(chunks(s.audio)):
            for e in f.feed(c):
                now = (i + 1) * len(c) / SR
                if e["type"] in ("audio", "keepalive"):
                    out.append((now, e))
                if e["type"] == "turn_start" and turn_at is None:
                    turn_at = now
        before = [(t, e) for t, e in out if t < turn_at]
        waiting = [t for t, e in before if e["type"] == "keepalive"]
        assert turn_at > 6.0 and waiting and waiting[0] <= 0.6
        # No audio at all before the turn starts: only keepalive events, every 0.5 s.
        assert all(e["type"] == "keepalive" and e["ms"] == 20 for _, e in before)
        assert max(b - a for a, b in zip([0.0] + waiting, waiting)) <= 0.6


def test_keeping_gpu_memory_is_a_setting_and_does_nothing_on_a_cpu(monkeypatch, tmp_path, isolator):
    from ground_control import config

    monkeypatch.setenv("OPTIONS_FILE", str(tmp_path / "none.json"))
    monkeypatch.delenv("KEEP_GPU_MEMORY", raising=False)
    assert not config.load().keep_gpu_memory
    monkeypatch.setenv("KEEP_GPU_MEMORY", "true")
    assert config.load().keep_gpu_memory
    on_cpu = Isolator(MODELS / ISOLATOR_FILE, threads=2, keep_memory=True)
    assert not on_cpu.keeps_memory and not isolator.keeps_memory


def test_a_held_turn_starts_after_the_end_of_the_wake_word(household, speakers, voice, vad, embedder):
    """With Isolation the turn goes out at its end: the silence in front of a
    command cut from the wake word and the fade are put on the cleaned audio."""
    from .test_follow import talking, wake_end

    people, *_ = household
    user = talking(voice[speakers[0]]["test"], vad)
    audio = np.concatenate([user[:4 * SR], silence(1.5)])
    f = Follow(FollowConfig(), ACCURATE, embedder, vad, people, anchor=held_out(speakers[0])[: int(1.2 * SR)],
               isolator=Halves(), wake_word_end=wake_end(0.30))
    events = []
    for c in chunks(audio):
        events += f.feed(c)
    events += f.finish()
    speech = [e for e in of(events, "audio") if not (e.get("keepalive") or e.get("tail"))]
    assert max(len(e["audio"]) for e in speech) <= SR // 2
    sent = np.concatenate([e["audio"] for e in speech])
    cut, lead = int(0.30 * SR), int(0.5 * SR)
    assert f.released[0][0] == cut and f.lead_in_s == 0.5
    assert not sent[:lead].any() and abs(sent[lead]) < 1e-6
    expected = np.concatenate([audio[a:b] for a, b in f.released]) * 0.5
    assert np.allclose(sent[lead + 240:], expected[240:])
    assert np.array_equal(f.cleaned_audio(), sent)


def test_the_end_of_the_wake_word_is_looked_for_only_when_it_can_reach_the_assistant(cfg, monkeypatch):
    """Only for a kiosk that says "Talk right after the wake word" is on, with
    the wake word's text and its clip. Never for a follow-up. The setting
    turns it off for every kiosk."""
    from ground_control.service import GroundControl

    vm = GroundControl(cfg)
    asked = []

    class Finds:
        version = "test"

        def find(self, anchor, head, phrase, language):
            asked.append((phrase, language))

    monkeypatch.setattr(vm, "aligner", lambda: Finds() if vm.align else None)
    anchor = np.zeros(2 * SR, dtype=np.float32)
    head = np.zeros(SR, dtype=np.float32)
    wake = {"wake_word": "Alexa", "seamless": True, "language": "fr"}

    def looked(**kw) -> bool:
        f = vm.new_follow(**kw)
        if f._find_end is None:
            return False
        f._find_end(anchor, head)
        return True

    try:
        assert vm.settings()["aligner"] is True
        assert looked(anchor=anchor, wake=wake) and asked == [("Alexa", "fr")]
        assert not looked(anchor=anchor, wake={**wake, "seamless": False})
        assert not looked(anchor=anchor, wake={"seamless": True})
        assert not looked(anchor=anchor, wake=None)
        assert not looked(anchor=None, wake=wake)
        assert not looked(anchor=anchor, wake=wake, speaker="someone")
        vm.update_settings({"aligner": False})
        assert vm.settings()["aligner"] is False
        assert not looked(anchor=anchor, wake=wake)
        # Kept across a restart.
        again = GroundControl(cfg)
        assert again.align is False
        again.close()
    finally:
        vm.close()


def test_the_wake_word_aligner_loads_with_the_first_command_that_needs_it(cfg):
    from ground_control import aligner
    from ground_control.service import GroundControl

    vm = GroundControl(cfg)
    try:
        assert vm._aligner is None
        if aligner.espeak() is None:
            assert vm.settings()["aligner_missing"] == "espeak-ng" and vm.aligner() is None
            return
        assert vm.settings()["aligner_missing"] is None
        loaded = vm.aligner()
        assert loaded is not None and vm.aligner() is loaded
        assert "Wake Word Aligner License" in loaded.session.get_modelmeta().custom_metadata_map["license"]
    finally:
        vm.close()


def test_silence_after_the_last_word_is_a_setting_that_is_on(cfg):
    """The silence after a command is on unless the setting turns it off, for every kiosk."""
    from ground_control.service import GroundControl

    vm = GroundControl(cfg)
    try:
        assert vm.settings()["tail_silence"] is True and vm.settings()["tail_silence_s"] == 0.3
        assert vm.new_follow().cfg.tail_silence_s == 0.3
        vm.update_settings({"tail_silence": False})
        assert vm.settings()["tail_silence"] is False
        assert vm.new_follow().cfg.tail_silence_s == 0.0
        again = GroundControl(cfg)
        assert again.tail_silence is False and again.new_follow().cfg.tail_silence_s == 0.0
        again.close()
        vm.update_settings({"tail_silence": True})
        assert vm.new_follow().cfg.tail_silence_s == 0.3
    finally:
        vm.close()


def test_finished_speaking_detection_is_a_setting_with_a_longer_step(cfg):
    """Ground Control #39: 0.7 s of silence ends a command unless the setting is Relaxed, with Trimming and without."""
    from ground_control.service import GroundControl

    vm = GroundControl(cfg)
    try:
        s = vm.settings()
        assert s["finished_speaking"] == "default"
        assert s["finished_speaking_choices"] == {"default": 0.7, "relaxed": 1.25}
        assert vm.new_follow().cfg.eos_silence_s == 0.7 and vm.new_session().cfg.eos_silence_s == 0.7
        vm.update_settings({"finished_speaking": "relaxed"})
        assert vm.settings()["finished_speaking"] == "relaxed"
        assert vm.new_follow().cfg.eos_silence_s == 1.25 and vm.new_session().cfg.eos_silence_s == 1.25
        again = GroundControl(cfg)
        assert again.finished_speaking == "relaxed" and again.new_follow().cfg.eos_silence_s == 1.25
        again.close()
        # No step under the default: a shorter silence cut commands at a pause and ended none sooner.
        # None over Relaxed: at 2 s a TV's speech replaced commands.
        for step in ("aggressive", "very_relaxed"):
            with pytest.raises(ValueError):
                vm.update_settings({"finished_speaking": step})
        assert vm.finished_speaking == "relaxed"
        # A step saved by a build that had it starts as Default.
        vm._save(finished_speaking="very_relaxed")
        old = GroundControl(cfg)
        assert old.finished_speaking == "default" and old.new_follow().cfg.eos_silence_s == 0.7
        old.close()
        vm._save(finished_speaking="relaxed")
        vm.update_settings({"finished_speaking": "default"})
        assert vm.new_follow().cfg.eos_silence_s == 0.7
    finally:
        vm.close()


def test_short_answers_follow_what_the_kiosk_says_and_the_setting(cfg):
    """A reply to something Home Assistant asked can be a short answer. A
    kiosk that doesn't say how the turn started leaves it to whether a wake
    word came. The setting turns short answers off for every kiosk."""
    from ground_control.service import GroundControl

    vm = GroundControl(cfg)
    try:
        assert vm.settings()["short_answers"] is True
        assert vm.new_follow(asked=True).cfg.short_answers is True
        assert vm.new_follow(asked=False).cfg.short_answers is False
        assert vm.new_follow().cfg.short_answers is None
        vm.update_settings({"short_answers": False})
        assert vm.settings()["short_answers"] is False
        assert vm.new_follow(asked=True).cfg.short_answers is False
        assert vm.new_follow().cfg.short_answers is False
        again = GroundControl(cfg)
        assert again.short_answers is False
        again.close()
    finally:
        vm.close()


def test_a_later_turn_is_judged_on_what_isolation_returns(household, speakers, voice, vad, embedder, isolator):
    """With ``judge_later_turns`` a turn after the first is held, cleaned by
    Isolation and judged on the result before the kiosk hears of it. The
    user's follow-up goes out, a stretch of the TV that the checks alone
    might take for the user does not, and nothing is announced for it."""
    people, _, _ = household
    user, tv = held_out(speakers[0]), voice[speakers[2]]["test"]
    s = (Script().add("quiet", silence(0.3)).add("user", user[2 * SR:5 * SR]).add("quiet", silence(1.0))
         .add("tv", tv[:4 * SR]).add("quiet", silence(1.0)).add("user", user[6 * SR:8 * SR]).add("quiet", silence(1.5)))
    cfg = FollowConfig()
    f = Follow(cfg, ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)], isolator=isolator)
    events = [e for c in chunks(s.audio) for e in f.feed(c)] + f.finish()
    stats = of(events, "stats")[0]
    assert stats["turns"] == 2 and s.released_from("tv", f.released) < 0.3
    assert s.released_from("user", f.released) > 3.5
    # The second turn was judged, and its start came with its audio once it had passed.
    judged = [p for p in f.timeline if p.get("judged")]
    assert judged and not judged[-1].get("left_out")
    kinds = [e["type"] for e in events if e["type"] in ("turn_start", "turn_end") or (e["type"] == "audio" and not (e.get("keepalive") or e.get("tail")))]
    second = len(kinds) - 1 - kinds[::-1].index("turn_start")
    assert kinds[second + 1] == "audio" and kinds[-1] == "turn_end"
    assert [e["turn"] for e in of(events, "turn_start")] == [1, 2]

    # The same session with the TV's stretch forced over the line a held turn needs: it is held,
    # judged and left out, and the kiosk is told of two turns, never of that one.
    f = Follow(cfg, ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)], isolator=isolator)
    tv_a, tv_b = next((a, b) for who, a, b in s.spans if who == "tv")
    label = f._label

    def as_user(frame, final):
        out = label(frame, final)
        if out == "other" and tv_a + SR // 2 <= frame * FRAME < tv_b - SR // 2 and f.turns >= 1:
            f._label_score = 0.45
            return "user"
        return out

    f._label = as_user
    events = [e for c in chunks(s.audio) for e in f.feed(c)] + f.finish()
    stats = of(events, "stats")[0]
    assert stats["turns"] == 2 and stats["left_out"] >= 1
    assert [e["turn"] for e in of(events, "turn_start")] == [1, 2] and len(of(events, "turn_end")) == 2
    assert s.released_from("tv", f.released) < 0.3 and s.released_from("user", f.released) > 3.5
    sent = sum(len(e["audio"]) for e in of(events, "audio") if not (e.get("keepalive") or e.get("tail")))
    assert sent == sum(b - a for a, b in f.released)

    # Turned off, or without Isolation, nothing is held to be judged.
    f = Follow(FollowConfig(judge_later_turns=False), ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)],
               isolator=isolator)
    events = [e for c in chunks(s.audio) for e in f.feed(c)] + f.finish()
    assert not [p for p in f.timeline if p.get("judged")]
    f = Follow(FollowConfig(), ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)])
    events = [e for c in chunks(s.audio) for e in f.feed(c)] + f.finish()
    assert not [p for p in f.timeline if p.get("judged")] and of(events, "stats")[0]["turns"] == 2


class Keeps:
    """Stands in for the isolator: keeps what is inside ``spans`` of the
    stream and returns the rest as silence."""

    def __init__(self, spans: list[tuple[int, int]]) -> None:
        self.spans, self.calls, self.follow = spans, 0, None

    def clean(self, audio: np.ndarray, voiceprint: np.ndarray) -> np.ndarray:
        self.calls += 1
        at = self.follow.n - len(audio)
        out = np.zeros_like(audio)
        for a, b in self.spans:
            a, b = max(a - at, 0), min(b - at, len(audio))
            if b > a:
                out[a:b] = audio[a:b]
        return out


def test_a_voice_is_turned_away_at_the_end_of_the_first_turn_on_what_isolation_returns(household, speakers, voice, vad,
                                                                                    embedder):
    """A kiosk that answers chosen people, a wake word that came close to one
    of them without naming them and a TV talking through the wait before the
    command. The TV's two seconds used to turn the session away before the
    user spoke. With ``reject_late`` it is decided when the turn ends, on
    what Isolation returns for it."""
    people, ana, _ = household
    user, tv = held_out(speakers[0]), voice[speakers[2]]["test"]
    s = (Script().add("quiet", silence(0.3)).add("tv", tv[:3 * SR]).add("user", user[2 * SR:int(3.5 * SR)])
         .add("quiet", silence(1.5)))
    tv_a, tv_b = next((a, b) for who, a, b in s.spans if who == "tv")
    user_a, user_b = next((a, b) for who, a, b in s.spans if who == "user")

    def session(isolator, audio=None, **cfg):
        f = Follow(FollowConfig(policy="people", people=(ana.id,), **cfg), ACCURATE, embedder, vad, people,
                   anchor=user[: int(1.2 * SR)], isolator=isolator)
        if isolator is not None:
            isolator.follow = f
        # The wake word names nobody, the TV is taken for the user and nothing the kiosk heard names them.
        assert f._identified and f.speaker["by"] == "wake_word"
        f._identified, f.speaker, f._pending_events = False, None, []
        f._follow_likely(f._rows @ f._anchor_emb, f._anchor_emb)
        named = f._named_by
        f._named_by = lambda scores, best, by="voice": named(scores, best, by) if f._held_look else None
        f._held_look = False
        look = f._isolated_look

        def isolated_look(events, at, last):
            f._held_look = True
            try:
                return look(events, at, last)
            finally:
                f._held_look = False

        f._isolated_look = isolated_look
        label = f._label

        def as_user(frame, final):
            out = label(frame, final)
            return "user" if out == "other" and f.turns <= 1 else out

        f._label = as_user
        events = [e for c in chunks(s.audio if audio is None else audio) for e in f.feed(c)] + f.finish()
        return f, events

    # As it was: turned away two seconds into the TV, before the user's first word.
    f, events = session(Keeps([(user_a, user_b)]), reject_late=False)
    assert of(events, "stats")[0]["rejected"] and of(events, "rejected")[0]["t"] * SR < user_a
    assert f.isolator.calls == 0

    # Now: the turn runs to its end, Isolation keeps the user's words and those name them.
    iso = Keeps([(user_a, user_b)])
    f, events = session(iso)
    stats = of(events, "stats")[0]
    assert not stats["rejected"] and stats["speaker"]["id"] == ana.id and stats["speaker"]["by"] == "voice"
    looks = [p for p in f.timeline if p["kind"] == "identify" and p.get("isolated")]
    # A first look where the session used to be turned away, with only the TV in so far, and one at the end.
    assert len(looks) == 2 and "score" not in looks[0] and looks[1]["score"] >= ACCURATE.threshold
    # No third run of Isolation: what recognized the user is what goes out.
    assert iso.calls == 2
    sent = np.concatenate([e["audio"] for e in of(events, "audio") if not (e.get("keepalive") or e.get("tail"))])
    assert float(np.abs(sent).max()) > 0.01
    assert [e["type"] for e in events if e["type"] in ("speaker", "turn_start", "turn_end", "rejected")][-1] == "turn_end"

    # Isolation hears none of that person in the turn: turned away at its end.
    iso = Keeps([])
    f, events = session(iso)
    assert of(events, "stats")[0]["rejected"] and iso.calls == 2
    assert of(events, "rejected")[0]["t"] * SR >= user_b - SR // 2
    assert not [e for e in of(events, "audio") if not (e.get("keepalive") or e.get("tail"))]

    # A voice that talks on and on is turned away at ``reject_late_s`` of speech.
    long_tv = np.concatenate([silence(0.3), np.tile(tv[:4 * SR], 3)])
    iso = Keeps([])
    f, events = session(iso, audio=long_tv)
    assert of(events, "stats")[0]["rejected"] and iso.calls == 2
    assert 6.0 <= of(events, "rejected")[0]["t"] <= 8.0

    # A wake word that isn't close to anyone the kiosk answers gets no more time than before.
    f = Follow(FollowConfig(policy="people", people=(ana.id,)), ACCURATE, embedder, vad, people,
               anchor=tv[4 * SR:int(5.2 * SR)], isolator=Keeps([]))
    f.isolator.follow = f
    assert not f._wake_close
    events = [e for c in chunks(long_tv) for e in f.feed(c)] + f.finish()
    assert f.isolator.calls == 0
    assert of(events, "stats")[0]["rejected"] and not [p for p in f.timeline if p.get("isolated")]


def test_isolation_gets_whole_half_seconds_with_no_silence_added(household, speakers, voice, vad, embedder):
    """The isolator runs at lengths of whole half seconds. Audio of another
    length used to be filled up with silence at its end, and the model then
    returned short commands untouched far more often. Follow mode now leaves
    out a little of the audio before the turn so the length fits."""
    people, _, _ = household
    user, tv = held_out(speakers[0]), voice[speakers[2]]["test"]
    s = (Script().add("quiet", silence(0.37)).add("user", user[2 * SR:int(3.3 * SR)]).add("tv", tv[:int(1.7 * SR)])
         .add("user", user[6 * SR:int(7.45 * SR)]).add("quiet", silence(1.5)))

    def session(**cfg):
        iso = Halves()
        f = Follow(FollowConfig(loudness_max_gain_db=0, **cfg), ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)], isolator=iso)
        events = [e for c in chunks(s.audio) for e in f.feed(c)] + f.finish()
        return iso, f, events

    iso, f, events = session()
    assert iso.calls and all(n % (SR // 2) == 0 for n, _ in iso.calls)
    # Only the audio before a turn is left out: what goes on is the turn, whole.
    sent = np.concatenate([e["audio"] for e in of(events, "audio") if not (e.get("keepalive") or e.get("tail"))])
    assert np.allclose(sent, np.concatenate([s.audio[a:b] for a, b in f.released]) * 0.5)
    assert s.released_from("user", f.released) > 2.0

    # As it was: handed over at its own length, for the isolator to fill up.
    old, f_old, _ = session(isolation_fit="zeros")
    assert any(n % (SR // 2) for n, _ in old.calls)
    assert f_old.released == f.released
    # Taking more of the audio before the turn instead also fits, when there is more.
    back, _, _ = session(isolation_fit="back")
    assert all(n >= m for (n, _), (m, _) in zip(back.calls, iso.calls))


def test_silence_follows_a_turns_last_audio(household, speakers, voice, vad, embedder):
    """A turn ends at the last frame of the user's voice and the kiosk closes
    the audio there. Google Cloud's speech to text then lost the end of the
    last word ("was ist auf p" for "was ist auf Picknick", Kiosk Satellite
    #1738) and heard it whole with 0.3 s of silence after it. Each turn's
    audio is followed by 0.3 s of digital silence. It is not the room after
    the word, which can hold a TV, and it is not kept with the sent audio."""
    people, _, _ = household
    user, tv = held_out(speakers[0]), voice[speakers[2]]["test"]
    s = (Script().add("quiet", silence(0.3)).add("user", user[2 * SR:5 * SR]).add("tv", tv[:2 * SR])
         .add("user", user[6 * SR:8 * SR]).add("tv", tv[2 * SR:4 * SR]).add("quiet", silence(1.5)))

    def session(isolator, **cfg):
        f = Follow(FollowConfig(**cfg), ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)], isolator=isolator)
        return f, [e for c in chunks(s.audio) for e in f.feed(c)] + f.finish()

    for isolator in (None, Halves()):
        f, events = session(isolator)
        assert FollowConfig().tail_silence_s == 0.3 and f.tail_s == 0.3
        ends = [i for i, e in enumerate(events) if e["type"] == "turn_end"]
        assert len(ends) == 2
        for i in ends:
            # Right before the turn's end: 0.3 s of zeros, after the turn's own audio.
            tail = events[i - 1]
            assert tail["type"] == "audio" and tail.get("tail") and len(tail["audio"]) == int(0.3 * SR) and not tail["audio"].any()
            before = [e for e in events[:i - 1] if e["type"] == "audio" and not e.get("keepalive")]
            assert before and not before[-1].get("tail") and before[-1]["audio"].any()
        assert len([e for e in events if e.get("tail")]) == 2
        # What is kept as sent is the user's speech alone, as before.
        speech = np.concatenate([e["audio"] for e in of(events, "audio") if not (e.get("keepalive") or e.get("tail"))])
        assert len(f.cleaned_audio()) == len(speech) == sum(b - a for a, b in f.released)
        # Turned off, nothing follows a turn.
        off, off_events = session(isolator, tail_silence_s=0.0)
        assert not [e for e in off_events if e.get("tail")] and off.tail_s == 0.0 and off.released == f.released

    # A voice that is turned away gets no audio at all, silence included.
    guest = held_out(speakers[2])
    f = Follow(FollowConfig(policy="enrolled"), ACCURATE, embedder, vad, people, anchor=guest[: int(1.2 * SR)], isolator=Halves())
    events = [e for c in chunks(np.concatenate([guest[2 * SR:6 * SR], silence(1.5)])) for e in f.feed(c)] + f.finish()
    assert of(events, "stats")[0]["rejected"] and not [e for e in events if e.get("tail")]


class Heard:
    """Stands in for the isolator: half the level, and the audio it was given."""

    def __init__(self) -> None:
        self.audio: list[np.ndarray] = []

    def clean(self, audio: np.ndarray, voiceprint: np.ndarray) -> np.ndarray:
        self.audio.append(audio.copy())
        return audio * 0.5


def test_a_first_command_reaches_isolation_with_the_rooms_quiet_in_front(household, speakers, voice, vad, embedder):
    """A first command has almost nothing in front of it, and the isolator
    then returns a short one untouched or as nothing more often. The quietest
    half second heard so far goes in front of it, repeated. A later turn has
    the room heard before it already and goes as it always did."""
    people, _, _ = household
    user, tv = held_out(speakers[0]), voice[speakers[2]]["test"]
    s = (Script().add("quiet", silence(0.37)).add("user", user[2 * SR:int(3.3 * SR)]).add("tv", tv[:int(1.7 * SR)])
         .add("user", user[6 * SR:int(7.45 * SR)]).add("quiet", silence(1.5)))

    def session(**cfg):
        iso = Heard()
        f = Follow(FollowConfig(**cfg), ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)], isolator=iso)
        events = [e for c in chunks(s.audio) for e in f.feed(c)] + f.finish()
        return iso, f, [e["audio"] for e in of(events, "audio") if not (e.get("keepalive") or e.get("tail"))]

    off, f_off, sent_off = session(isolation_quiet_lead_s=0.0)
    on, f_on, sent_on = session()
    assert FollowConfig().isolation_quiet_lead_s == 1.5
    first, plain = on.audio[0], off.audio[0]
    added = len(first) - len(plain)
    # Between 1 and 2 s more: the lead, and the stream from its first sample
    # where half a second of it could be left out. Still a whole number of half seconds.
    assert SR <= added <= 2 * SR and len(first) % (SR // 2) == 0
    assert np.array_equal(first[-len(plain):], plain)
    # What is in front is no louder than the quietest half second of the audio as it went before.
    level = lambda x: float(np.sqrt(np.mean(x ** 2)))
    quietest = min(level(plain[i:i + SR // 2]) for i in range(0, len(plain) - SR // 2 + 1, 800))
    assert level(first[:SR]) <= quietest * 1.01
    # The same turns go on, and what is sent is the turn itself with none of the lead in it.
    assert f_on.released == f_off.released
    assert np.allclose(np.concatenate(sent_on), np.concatenate(sent_off))
    # A turn later in the stream gets no lead.
    assert len(on.audio) == len(off.audio) > 1
    assert all(np.array_equal(a, b) for a, b in zip(on.audio[1:], off.audio[1:]))


class Swaps:
    """Stands in for an isolator that takes from a lone voice: another voice comes back in its place, as loud."""

    def __init__(self, other: np.ndarray) -> None:
        self.other = other

    def clean(self, audio: np.ndarray, voiceprint: np.ndarray) -> np.ndarray:
        return np.tile(self.other, int(np.ceil(len(audio) / len(self.other))))[:len(audio)].astype(np.float32)


def test_in_a_quiet_room_a_later_turn_also_passes_on_its_own_voice_checks(household, speakers, voice, vad, embedder):
    """With no other voice heard in the session there is nothing for
    Isolation to remove, and what it returns for the user's own follow-up
    can score under the line. The turn is then judged on the higher of
    that and its own voice checks."""
    people, _, _ = household
    user = held_out(speakers[0])
    s = (Script().add("quiet", silence(0.3)).add("user", user[2 * SR:5 * SR]).add("quiet", silence(2.0))
         .add("user", user[6 * SR:8 * SR]).add("quiet", silence(1.5)))
    iso = Swaps(voice[speakers[2]]["test"][:3 * SR])
    runs = {}
    for mode in ("best", "isolated"):
        f = Follow(FollowConfig(judge_quiet=mode), ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)], isolator=iso)
        events = [e for c in chunks(s.audio) for e in f.feed(c)] + f.finish()
        runs[mode] = f, of(events, "stats")[0]
    assert FollowConfig().judge_quiet == "best"
    f, stats = runs["best"]
    judged = [p for p in f.timeline if p.get("judged")]
    assert stats["turns"] == 2 and len(judged) == 1 and not judged[0].get("left_out")
    # What came back from Isolation alone was under the line, the turn's own checks were over it.
    assert judged[0]["isolated"] < judged[0]["line"] <= judged[0]["score"] and "to_other" not in judged[0]
    assert s.released_from("user", f.released) > 3.5
    # Judged on Isolation's answer alone, as before: the user's follow-up is left out.
    f, stats = runs["isolated"]
    assert stats["turns"] == 1 and stats["left_out"] == 1


def test_the_audio_in_front_of_a_turn_never_holds_the_assistants_answer(household, speakers, voice, vad, embedder, isolator):
    """A kiosk says when the assistant's answer plays. The audio a held
    turn brings along from before its start stops at the end of the
    answer, so the assistant never gets its own voice back."""
    people, _, _ = household
    f = Follow(FollowConfig(), ACCURATE, embedder, vad, people)
    guard = int(FollowConfig().answer_guard_s * SR)
    assert guard > 0 and f._after_answer(5 * SR) == 0
    f.n = 2 * SR
    f.signal("answer_start")
    f.signal("answer_start")  # said twice: one answer
    # While it plays, a turn brings nothing along.
    assert f._after_answer(3 * SR) == 3 * SR
    f.n = 4 * SR
    f.signal("answer_end")
    f.signal("answer_end")
    f.signal("something_else")
    assert f._answers == [(2 * SR, 4 * SR)]
    assert f._after_answer(4 * SR + guard // 2) == 4 * SR + guard // 2
    assert f._after_answer(6 * SR) == 4 * SR + guard
    assert f._after_answer(SR) == 0
    off = Follow(FollowConfig(answer_guard_s=0), ACCURATE, embedder, vad, people)
    off.n = SR
    off.signal("answer_start")
    assert off._after_answer(2 * SR) == 0

    # A whole session: the command, the answer coming back through the microphone (another voice stands in
    # for it), and the user's follow-up right as it ends.
    user, answer = held_out(speakers[0]), voice[speakers[2]]["test"]
    s = (Script().add("quiet", silence(0.3)).add("user", user[2 * SR:5 * SR]).add("quiet", silence(1.0))
         .add("answer", answer[:3 * SR]).add("user", user[6 * SR:8 * SR]).add("quiet", silence(1.5)))
    a0, a1 = next((a, b) for who, a, b in s.spans if who == "answer")
    sent = {}
    for name, cfg in (("guarded", FollowConfig()), ("as before", FollowConfig(answer_guard_s=0))):
        f = Follow(cfg, ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)], isolator=isolator)
        at = 0
        for c in chunks(s.audio):
            if at <= a0 < at + len(c):
                f.signal("answer_start")
            if at <= a1 < at + len(c):
                f.signal("answer_end")
            f.feed(c)
            at += len(c)
        f.finish()
        sent[name] = s.released_from("answer", f.released), s.released_from("user", f.released)
    # The follow-up goes out either way. Only without the guard does the end of the answer come along.
    assert sent["guarded"][1] > 3.5 and sent["as before"][1] > 3.5
    assert sent["guarded"][0] < 0.1 < sent["as before"][0]


def test_short_followup_is_primed_with_the_wake_word(household, speakers, voice, vad, embedder):
    """A short follow-up turn carries the verified wake clip and a half-second
    gap in front of what goes to Isolation, while a long follow-up or a wake
    clip from another speaker goes unprimed."""
    people, ana, _ = household
    user, tv = held_out(speakers[0]), voice[speakers[2]]["test"]
    anchor = user[:int(2.4 * SR)]
    short_s = (Script().add("quiet", silence(0.4)).add("user", user[3 * SR:5 * SR]).add("tv", tv[:2 * SR])
               .add("user", user[6 * SR:int(7.1 * SR)]).add("quiet", silence(1.5)))

    primed_iso, plain_iso = Heard(), Heard()
    f_on = Follow(FollowConfig(), ACCURATE, embedder, vad, people, anchor=anchor, isolator=primed_iso)
    f_off = Follow(FollowConfig(isolation_wake_primer=False), ACCURATE, embedder, vad, people, anchor=anchor,
                   isolator=plain_iso)
    for c in chunks(short_s.audio):
        f_on.feed(c)
        f_off.feed(c)
    f_on.finish()
    f_off.finish()

    # The 2.4 s wake clip drops its last 0.4 s lag tail, leaving 2.0 s plus a 0.5 s zero gap (40,000 samples).
    assert len(primed_iso.audio[-1]) - len(plain_iso.audio[-1]) == int(2.5 * SR)
    assert np.array_equal(primed_iso.audio[-1][:2 * SR], anchor[:2 * SR])
    assert not primed_iso.audio[-1][2 * SR:int(2.5 * SR)].any()
    assert np.array_equal(primed_iso.audio[-1][int(2.5 * SR):], plain_iso.audio[-1])
    assert f_on.released == f_off.released
    assert np.allclose(f_on.cleaned_audio(), f_off.cleaned_audio())

    # A long follow-up (> 1.8 s of user speech) needs no primer.
    long_s = (Script().add("quiet", silence(0.4)).add("user", user[3 * SR:5 * SR]).add("quiet", silence(1.5))
              .add("user", user[6 * SR:int(8.8 * SR)]).add("quiet", silence(1.5)))
    long_on, long_off = Heard(), Heard()
    for f, iso_m in ((Follow(FollowConfig(), ACCURATE, embedder, vad, people, anchor=anchor, isolator=long_on), long_on),
                     (Follow(FollowConfig(isolation_wake_primer=False), ACCURATE, embedder, vad, people,
                             anchor=anchor, isolator=long_off), long_off)):
        for c in chunks(long_s.audio):
            f.feed(c)
        f.finish()
    assert np.array_equal(long_on.audio[-1], long_off.audio[-1])

    # A wake clip dominated by another voice does not prime Isolation for the enrolled speaker.
    bad_iso = Heard()
    f_bad = Follow(FollowConfig(), ACCURATE, embedder, vad, people, speaker=ana.id,
                   wake_primer=tv[:2 * SR], prior_audio=tv[2 * SR:4 * SR], isolator=bad_iso)
    conv_s = Script().add("quiet", silence(0.2)).add("user", user[6 * SR:int(7.1 * SR)]).add("quiet", silence(1.2))
    for c in chunks(conv_s.audio):
        f_bad.feed(c)
    f_bad.finish()
    # Prior room audio fills the 2 s context before the turn without prepending the mismatched wake clip.
    assert len(bad_iso.audio[0]) < int(4.5 * SR)


def test_early_command_with_nonstop_loud_speech_avoids_looping_quiet_lead(household, speakers, voice, vad, embedder):
    """When every half second of an early stream contains loud speech, Follow
    must not repeat a half second of that speech three times as a quiet lead."""
    people, ana, _ = household
    user, tv = held_out(speakers[0]), voice[speakers[2]]["test"]
    # Continuous speech across every 0.5 s window: overlap two speakers with a 0.25 s phase offset so no pause aligns.
    base = np.tile(tv[SR:int(1.8 * SR)], 5)[:int(2.5 * SR)]
    shifted = np.roll(base, SR // 4)
    bed = (base + shifted) * (0.12 / (float(np.sqrt(np.mean(base ** 2))) + 1e-9))
    cmd = user[2 * SR:int(3.2 * SR)] * (0.15 / (float(np.sqrt(np.mean(user[2 * SR:int(3.2 * SR)] ** 2))) + 1e-9))
    stream = bed.copy()
    stream[:len(cmd)] += cmd
    stream = np.clip(stream, -0.95, 0.95).astype(np.float32)

    iso_no_primer = Heard()
    f = Follow(FollowConfig(isolation_wake_primer=False), ACCURATE, embedder, vad, people,
               speaker=ana.id, isolator=iso_no_primer)
    for c in chunks(stream):
        f.feed(c)
    f.finish()
    assert iso_no_primer.audio and len(iso_no_primer.audio[0]) <= len(stream)


def test_judged_turn_skipped_by_isolation_trims_back_to_user_bounds(household, speakers, voice, vad, embedder):
    """A judged later turn holds extra lead and tail speech for Isolation to
    clean. When Isolation returns near silence on every pass and the turn falls
    back to raw audio, those extra stretches of the other voice are trimmed."""
    people, _, _ = household
    user, tv = held_out(speakers[0]), voice[speakers[2]]["test"]
    reply = user[2 * SR:4 * SR]
    tv_quiet = tv * float(0.5 * np.sqrt(np.mean(reply ** 2)) / (np.sqrt(np.mean(tv ** 2)) + 1e-9))
    s = (Script().add("quiet", silence(0.3)).add("user", user[2 * SR:5 * SR]).add("quiet", silence(0.8))
         .add("tv", tv_quiet[:2 * SR]).add("user", reply).add("tv", tv_quiet[2 * SR:4 * SR])
         .add("quiet", silence(1.5)))

    kept_full = Follow(FollowConfig(), ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)], isolator=Halves())
    skipped = Follow(FollowConfig(), ACCURATE, embedder, vad, people, anchor=user[: int(1.2 * SR)],
                     isolator=Absent({2, 3, 4}))
    for c in chunks(s.audio):
        kept_full.feed(c)
        skipped.feed(c)
    kept_full.finish()
    ev_skip = skipped.finish()

    assert skipped.isolation_skipped == 1
    assert s.released_from("tv", skipped.released) + 0.5 < s.released_from("tv", kept_full.released)
    assert s.released_from("tv", skipped.released) <= 0.2
    sent_len = len(skipped.cleaned_audio())
    assert sent_len == sum(b - a for a, b in skipped.released)
    assert of(ev_skip, "stats")[0]["turns"] == 2


def test_real_isolator_keeps_short_followup_and_removes_other_voice_when_primed(household, speakers, voice, vad,
                                                                                embedder, isolator):
    """On a 1 s follow-up mixed at equal level with another continuous voice,
    priming Isolation with the session's wake clip removes the competing voice
    while preserving the user's words and level."""
    people, ana, _ = household
    user, other = held_out(speakers[0]), held_out(speakers[2])
    anchor = user[:2 * SR]
    short_phrase = user[4 * SR:5 * SR]
    bed = other[2 * SR:6 * SR].copy()
    bed *= float(np.sqrt(np.mean(short_phrase ** 2)) / (np.sqrt(np.mean(bed ** 2)) + 1e-9))
    mix = bed.copy()
    mix[2 * SR:3 * SR] += short_phrase
    ids, rows = people.voiceprints("accurate")
    vp = rows[ids.index(ana.id)]

    f = Follow(FollowConfig(), ACCURATE, embedder, vad, people, anchor=anchor, isolator=isolator)
    primed = f._clean_with_primer(anchor, np.zeros(0, dtype=np.float32), mix, vp)

    other_in = float(np.sqrt(np.mean(np.concatenate([mix[:int(1.8 * SR)], mix[int(3.2 * SR):]]) ** 2)))
    other_primed = float(np.sqrt(np.mean(np.concatenate([primed[:int(1.8 * SR)], primed[int(3.2 * SR):]]) ** 2)))
    user_primed = float(np.sqrt(np.mean(primed[2 * SR:3 * SR] ** 2)))
    user_ref = float(np.sqrt(np.mean(short_phrase ** 2)))
    assert 20 * np.log10((other_primed + 1e-9) / (other_in + 1e-9)) < -20.0
    assert si_sdr(primed[2 * SR:3 * SR], short_phrase) - si_sdr(mix[2 * SR:3 * SR], short_phrase) >= 6.0
    assert abs(20 * np.log10((user_primed + 1e-9) / (user_ref + 1e-9))) < 3.0


def test_channel_shifted_voiceprint_retries_with_in_session_voice(household, speakers, voice, vad, embedder):
    """When echo cancellation shifts the live channel away from the enrolled
    profile and Isolation extracts the wrong speaker on the first pass, Follow
    retries with an adapted voiceprint blended from the session's strong user
    checks."""
    people, ana, _ = household
    user, tv = held_out(speakers[0]), voice[speakers[2]]["test"]
    ids, rows = people.voiceprints("accurate")
    stored_vp = rows[ids.index(ana.id)].copy()

    class NeedsAdapted:
        def __init__(self) -> None:
            self.vps: list[np.ndarray] = []

        def clean(self, audio: np.ndarray, voiceprint: np.ndarray) -> np.ndarray:
            self.vps.append(voiceprint.copy())
            if np.allclose(voiceprint, stored_vp, atol=1e-4):
                return np.tile(tv[:2 * SR], int(np.ceil(len(audio) / (2 * SR))))[:len(audio)].astype(np.float32) * 0.5
            return audio * 0.5

    iso = NeedsAdapted()
    s = (Script().add("quiet", silence(0.3)).add("user", user[2 * SR:int(4.2 * SR)])
         .add("tv", tv[:int(1.8 * SR)]).add("quiet", silence(1.2)))
    f = Follow(FollowConfig(loudness_max_gain_db=0), ACCURATE, embedder, vad, people, anchor=user[:int(1.4 * SR)], isolator=iso)
    events = [e for c in chunks(s.audio) for e in f.feed(c)] + f.finish()
    steps = [p for p in f.timeline if p["kind"] == "isolated"]
    assert len(iso.vps) == 2 and steps[0].get("again") is True
    assert not np.allclose(iso.vps[1], stored_vp, atol=1e-3)
    sent = np.concatenate([e["audio"] for e in of(events, "audio") if not (e.get("keepalive") or e.get("tail"))])
    raw_kept = np.concatenate([s.audio[a:b] for a, b in f.released])
    assert np.allclose(sent, raw_kept * 0.5)


def test_face_confirmed_weak_tv_opening_is_left_out(household, speakers, voice, vad, embedder):
    """When Face Recognition confirms the person at the kiosk during a TV wake
    false start, a weak opening followed by clearly non-user speech stays
    tentative and is dropped even when Isolation returns non-silent audio."""
    people, ana, _ = household
    tv = voice[speakers[2]]["test"]
    ids, rows = people.voiceprints("accurate")
    ana_vp = rows[ids.index(ana.id)].copy()
    tv_emb = embedder.embed(tv[:2 * SR])
    tv_emb = tv_emb / max(float(np.linalg.norm(tv_emb)), 1e-9)

    class BlendedEmbedder:
        def __init__(self) -> None:
            self.calls = 0

        def embed(self, audio: np.ndarray) -> np.ndarray:
            self.calls += 1
            # Call 1 (wake anchor) confirms Ana via face (~0.40), call 2 (first check) barely opens (~0.35), rest are TV.
            if self.calls in (1, 2):
                w = 0.40 if self.calls == 1 else 0.35
                perp = tv_emb - float(ana_vp @ tv_emb) * ana_vp
                perp = perp / max(float(np.linalg.norm(perp)), 1e-9)
                return (w * ana_vp + float(np.sqrt(max(0.0, 1.0 - w * w))) * perp).astype(np.float32)
            return embedder.embed(audio)

    s = Script().add("quiet", silence(0.35)).add("tv", tv[:int(3.2 * SR)]).add("quiet", silence(1.2))
    f = Follow(FollowConfig(face=lambda: ana.id), ACCURATE, BlendedEmbedder(), vad, people,
               anchor=tv[4 * SR:int(5.2 * SR)], isolator=Halves())
    events = [e for c in chunks(s.audio) for e in f.feed(c)] + f.finish()
    assert f.turns == 0 and f.left_out == 1
    assert not of(events, "turn_start")


def test_seamless_short_wake_tail_still_allows_wake_primer(household, speakers, voice, vad, embedder):
    """With vsWakeWord seamless streaming only a short tail (< 1 s) of the wake
    word lands in the command stream, so the wake primer remains available."""
    people, _, _ = household
    user = held_out(speakers[0])
    anchor = user[:2 * SR]
    f = Follow(FollowConfig(), ACCURATE, embedder, vad, people, anchor=anchor, isolator=Halves())
    f._wake_end = int(0.28 * SR)
    assert f._valid_primer(0, f._ref) is not None
    f._wake_end = int(1.2 * SR)
    assert f._valid_primer(0, f._ref) is None
