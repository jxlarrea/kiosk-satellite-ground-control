"""Whether the wake word was said: the Wake Word Verifier.

A wake word engine now and then fires on speech that isn't its wake word: a
voice on TV or someone saying a phrase that sounds like it ("Hey Charles" for
"Hey Jarvis"). The kiosk sends the audio the engine fired on, as the wake
clip. A phoneme model says which sounds are heard in it every 20 ms. The
wake word's own sounds, as espeak-ng says them, are read against that.

The wake word has to explain its whole stretch of audio. Every frame's sounds
are scored against the sound the model heard best in that frame. The wake
word's sounds are then laid over the frames in order. A frame between the
word's first and last sound is one of its sounds or silence, so a sound the
wake word doesn't have costs it. So does one of its own that was never heard.
The cost per sound is the ``gap``: 0 when the wake word is exactly what the
model heard. A phrase that only shares some sounds with the wake word ends up
well under a wake word that was said.

A second number, ``sure``, is how clearly each of the word's sounds was heard
at its best frame. Over mumbling from across a room the model hears nothing
clearly. Any phrase is then as good as what it heard.

A third, ``weakest``, is how clearly the least clear of the word's sounds
was heard on the frames it was laid on. The gap is a mean over the word's
sounds, so one wrong sound in nine ("Okay Nagu" for "Okay Nabu") costs little
there. Here it shows.

A fourth, ``last``, is the same for the word's last sound, which has to be
heard more clearly than the others. The audio after the word is left alone,
since a command can follow in one breath. A phrase with another last sound
("Ok Novu" for "Ok Nova") would otherwise get by with the wake word ending
just before it.

The wake word counts as said with all four high enough. A quiet near miss
can get one more check at a higher level if the recording has a distinct
ending. The same thresholds apply to the second check.

It works for any wake word of any engine and needs nothing made for the word:
only its text.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from . import SAMPLE_RATE
from .aligner import _ipa, stream_start, voices
from .engine import malloc_trim, session_options

_LOG = logging.getLogger(__name__)

SR = SAMPLE_RATE

BEFORE_S = 1.4
"""How much audio before the engine fired the model hears. A wake word is over in less."""
AFTER_S = 0.3
"""How much audio after the engine fired the model hears. An engine can fire
before the word is over, so the check can't run on the audio before it alone."""
MIN_BEFORE_S = 0.5
"""With less of the wake clip than this before the engine fired, there is nothing to judge by."""
CLIP_LEAD_S = 2.0
"""Kiosk Satellite requests this much microphone history before detection."""
CLIP_TAIL_S = 0.4
"""The maximum time recorded after detection. A fast start can leave less."""
END_BEFORE_S = 0.6
"""The wake word's last sound ends this long before the engine fired at the earliest."""

MIN_GAP = -1.0
"""The gap a wake word that was said reaches. See ``Verifier.check``."""
STRICTNESS = {1: -1.0, 2: -0.85, 3: -0.7, 4: -0.6, 5: -0.5}
"""The gap a wake word has to reach at each strictness, from lenient to
strict. Of 1,496 real "Okay Nabu" from English speakers, 1,401 pass at 1,
1,357 at 3 and 1,279 at 5. Of 934 phrases that sound like it and fired
microWakeWord, 112 pass at 1, 99 at 3 and 73 at 5. On a kiosk that trusts
enrolled voices, a wake word in the voice of someone enrolled passes at any
of them (``FollowConfig.wake_check_trusts_known``)."""
MIN_LAST = -2.2
"""How clearly the word's last sound is heard, at least, in a wake word that
was said: its log-probability on the frames it was laid on. Real wake words
reach -0.3 at the median and -0.9 or better 19 times in 20. Four "Ok Novu"
said to a kiosk with "Ok Nova" reached -2.6 to -3.0."""
MIN_FINAL_S = -3.0
"""A quiet final /s/ still needs evidence of its own. Allow a weaker
one only when the whole pronunciation meets the Strict gap threshold."""
MIN_HEARD = -5.0
"""How clearly every sound of the word is heard, at least: the same for the
least clear of them. On 4,596 real "Okay Nabu" from German, French and
English speakers it stops 61 more than without it. Of 934 phrases that sound
like "Okay Nabu" and fired microWakeWord, 112 pass with it and 311 without."""
MIN_SURE = -1.5
"""How clearly the word's sounds are heard, at least, in a wake word that was said."""
MIN_SURE_IN_NOISE = -2.2
"""Only for a distinct foreground word with a clear ending and up to two weak sounds."""
MIN_SOUND_S = 0.04
"""Average duration per sound for a borderline match, about two model frames."""
FLOOR = -10.0
"""The most a frame can cost."""

STRETCH_BEFORE_S = 0.35
STRETCH_AFTER_S = 0.2
"""The wake word's own stretch of audio runs from this long before its first
sound to this long after its last: what a voice check of the wake word hears."""
MIN_STRETCH_S = 0.4
"""A shorter stretch than this is too little to tell a voice by."""

WIN, HOP, NFFT, MELS = 400, 160, 512, 80
"""The model's input: 80 log mel energies of 25 ms of audio, every 10 ms."""

OPEN = set("aɑɐəʌæɜɚɘɞ")
FRONT = set("eɛiɪɨy")
BACK = set("oɔɒuʊɵ")
ALIKE = [OPEN, FRONT, BACK, set("rɹɾɻ"), set("gɡ"), set("bvβ")]
"""Sounds that count as each other. A vowel is said and heard many ways, so
any open vowel counts for another. A consonant only counts as itself, apart
from the ways of writing an r or a g and from b and v: a v between two
vowels is often heard as a b ("Ok Nova") and a b as a v ("Okay Nabu"), and
"Okay Navu" is nothing anyone says by accident. With t counted for d and s
for z as well, phrases that only sound like the wake word passed several
times as often."""
ALSO = {"u": "ʉyʏøɯ", "ʊ": "ʉyʏøɯ"}
"""Sounds that count for a sound of the word, one way only. An "oo" is said
further forward in the mouth by many British and Australian speakers and
heard as "ü" or "ö". Of 1,496 real "Okay Nabu" from English speakers, 91
more pass with this."""
ENGLISH = ("en-us", "en-gb")
"""The espeak-ng voices a wake word is pronounced with whatever the kiosk's
language is. American and British English say words differently ("Okay" and
the r of "Jarvis"), and wake words are English more often than not."""
MARKS = set("▁ːˑ˞ʰʲʷˠˤ̴̥̩̪̺̃̚ʼ")
"""The model's tokens that aren't a sound of their own, like the mark for a
long vowel. They count as silence."""

_window = np.hanning(WIN) ** 0.85


def _mel(f):
    return 1127.0 * np.log(1.0 + f / 700.0)


def _mel_filters() -> np.ndarray:
    low, high = _mel(20.0), _mel(SR / 2)
    step = (high - low) / (MELS + 1)
    bins = _mel(SR / NFFT * np.arange(NFFT // 2))[None]
    left = low + np.arange(MELS)[:, None] * step
    banks = np.maximum(0.0, np.minimum((bins - left) / step, (left + 2 * step - bins) / step))
    return np.pad(banks, ((0, 0), (0, 1))).astype(np.float32)


_filters = _mel_filters()
# Each filter only covers a few bins: the product is taken over those.
_spans = [(int(np.flatnonzero(row)[0]), int(np.flatnonzero(row)[-1]) + 1) for row in _filters]


def features(audio: np.ndarray) -> np.ndarray:
    """(frames, 80) log mel energies of ``audio``, the way the model was
    trained on them: 25 ms frames centered every 10 ms, no dither."""
    x = np.asarray(audio, dtype=np.float32)
    frames = (len(x) + HOP // 2) // HOP
    pad = WIN // 2 - HOP // 2
    padded = np.concatenate([x[:pad][::-1], x, x[::-1]])
    f = np.lib.stride_tricks.sliding_window_view(padded, WIN)[::HOP][:frames].astype(np.float64)
    f = f - f.mean(axis=1, keepdims=True)
    f = f - 0.97 * np.concatenate([f[:, :1], f[:, :-1]], axis=1)
    power = (np.abs(np.fft.rfft(f * _window, NFFT, axis=1)) ** 2).astype(np.float32)
    out = np.empty((len(power), MELS), dtype=np.float32)
    for m, (a, b) in enumerate(_spans):
        # One filter at a time, without the threaded matrix product: its
        # threads and the model's get in each other's way on a small CPU.
        out[:, m] = np.einsum("tf,f->t", power[:, a:b], _filters[m, a:b])
    return np.log(np.maximum(out, 1.1920929e-07))


def read(scores: np.ndarray, silence: np.ndarray, first_end: int, last_end: int) -> tuple[float, int, int, list[list[int]]]:
    """The best way to lay a word's sounds over frames, with the audio before
    and after the word left alone.

    ``scores``: (sounds, frames), how well each of the word's sounds fits each
    frame, 0 at best. ``silence``: the same for silence. A frame from the
    word's first sound to its last is one of its sounds in order or silence
    between two of them. The last sound ends between frames ``first_end``
    and ``last_end``.

    Returns the total cost, the first frame, the last and the frames each of
    the word's sounds was laid on. The first is -1 when the word doesn't fit
    in the frames at all."""
    n, frames = scores.shape
    states = 2 * n - 1
    never = -1e9
    cost = np.full(states, never)
    began = np.full(states, -1, dtype=np.int64)
    # How each state was reached at each frame: stayed in (0), from the state
    # before (1), from the sound before (2) or the word's start (3).
    came = np.zeros((frames, states), dtype=np.int8)
    best = (never, -1, -1)
    emit = np.empty(states)
    for t in range(frames):
        emit[0::2] = scores[:, t]
        emit[1::2] = silence[t]
        c, b = cost.copy(), began.copy()
        # From the state before: the next sound or silence after a sound.
        step = cost[:-1] > c[1:]
        c[1:][step] = cost[:-1][step]
        b[1:][step] = began[:-1][step]
        came[t, 1:][step] = 1
        # From one sound straight to the next, no silence between.
        skip = cost[:-2:2] > c[2::2]
        c[2::2][skip] = cost[:-2:2][skip]
        b[2::2][skip] = began[:-2:2][skip]
        came[t, 2::2][skip] = 2
        if c[0] <= 0.0:
            c[0], b[0] = 0.0, t  # the word starts here
            came[t, 0] = 3
        alive = c > never / 2
        cost = np.where(alive, c + emit, never)
        began = np.where(alive, b, -1)
        if first_end <= t <= last_end and cost[-1] > best[0]:
            best = (float(cost[-1]), int(began[-1]), t)
    total, first, last = best
    laid: list[list[int]] = [[] for _ in range(n)]
    if first < 0:
        return total, first, last, laid
    # Back from the last sound's last frame to the word's start.
    t, state = last, states - 1
    while True:
        if state % 2 == 0:
            laid[state // 2].append(t)
        how = came[t, state]
        if how == 3:
            break
        state -= int(how)
        t -= 1
    return total, first, last, [frames[::-1] for frames in laid]


def clearly(heard: np.ndarray) -> float:
    """How clearly a word's sounds are heard: the mean log-probability of
    each at its best frame, taken in order. ``heard``: (sounds, frames)."""
    n, frames = heard.shape
    if frames < n:
        return -20.0
    best = np.full(n, -1e9)
    best[0] = heard[0, 0]
    for t in range(1, frames):
        nxt = best.copy()
        nxt[1:] = np.maximum(best[1:], best[:-1] + heard[1:, t])
        nxt[0] = max(best[0], heard[0, t])
        best = nxt
    return float(best[-1] / n)


@dataclass
class _Match:
    """The best pronunciation and its alignment, before adding speaker check margins."""

    gap: float
    sure: float
    own: list[float]
    target: list[str]
    start_s: float
    end_s: float
    heard: str
    frame_s: float

    @property
    def duration_s(self) -> float:
        # Both timestamps mark the start of a frame, including the last one.
        return self.end_s - self.start_s + self.frame_s

    def bounds(self, samples: int) -> tuple[int, int]:
        """Include the speaker check margins but exclude any synthetic silence."""
        return (max(0, int((self.start_s - STRETCH_BEFORE_S) * SR)),
                min(samples, int((self.end_s + STRETCH_AFTER_S) * SR)))


def _plausible_word(match: _Match, fired: int) -> bool:
    """Require a clear ending and enough time and evidence for the sounds."""
    own = match.own
    if len(own) < 6 or min(own) < -4.0 or sum(s < -2.5 for s in own) > 2:
        return False
    if own[-1] < MIN_LAST or sum(own[-2:]) / 2 < -2.0:
        return False
    return match.duration_s >= MIN_SOUND_S * len(own) and abs(match.end_s - fired / SR) <= 0.15


def _level_drops(audio: np.ndarray, match: _Match) -> bool:
    """Avoid treating a fragment of ongoing speech as a separate wake word."""
    start = int(match.start_s * SR)
    end = int((match.end_s + match.frame_s) * SR)
    tail = int(0.1 * SR)
    if end <= start or end + tail > len(audio):
        return False
    return bool(2 * np.mean(audio[-tail:] ** 2) < np.mean(audio[start:end] ** 2))


def _stands_out(audio: np.ndarray, fired: int, match: _Match) -> bool:
    """Check a borderline word against the background before it."""
    # Keep Lenient's widest pronunciation tolerance for clear speech.
    if match.gap < STRICTNESS[2] or not _plausible_word(match, fired):
        return False
    # When only the final frame brings the word up to the minimum
    # duration, require a drop in level after it. Longer matches can
    # still run straight into a command.
    if match.end_s - match.start_s < MIN_SOUND_S * len(match.own) and not _level_drops(audio, match):
        return False

    # Compare 600 ms around detection with 600 ms before the word. Below
    # a 6 dB rise the speech blends into the background. Above 20 dB
    # there is little evidence that noise masked the unclear sounds.
    half = int(0.3 * SR)
    start, end = int(match.start_s * SR), int(match.end_s * SR)
    if min(start, fired - half) < 2 * half or fired + half > len(audio):
        return False
    background = audio[:2 * half]
    foreground = audio[fired - half:fired + half]
    room_power = np.mean(background ** 2)
    if not 4 * room_power < np.mean(foreground ** 2) <= 100 * room_power:
        return False

    # A rise in volume alone is common on TV. Look for a burst above
    # 4 kHz during the match, at least 6 dB above the background in that
    # band and within 15 dB of the lower frequencies in the same frame.
    # Require the rise in two consecutive frames within the word.
    size = int(0.03 * SR)
    frames = np.lib.stride_tricks.sliding_window_view(audio, size)[::HOP]
    power = np.abs(np.fft.rfft(frames * np.hanning(size))) ** 2
    high = power[:, size // 4:].sum(axis=1)
    low = power[:, :size // 4].sum(axis=1)
    noise = high[:1 + (len(background) - size) // HOP].mean()
    word = slice((start + HOP - 1) // HOP, 1 + (end - size) // HOP)
    burst = (high[word] > 4 * noise) & (high[word] >= 10 ** -1.5 * low[word])
    return bool(np.any(burst[:-1] & burst[1:]))


def _decision(audio: np.ndarray, fired: int, match: _Match, min_gap: float) -> tuple[bool, float, float]:
    """The verdict and the clarity and final sound thresholds used for it."""
    soft_s = match.target[-1] == "s" and match.gap >= STRICTNESS[5]
    last_needs = MIN_FINAL_S if soft_s else MIN_LAST
    fits = match.gap >= min_gap and match.own[-1] >= last_needs and min(match.own) >= MIN_HEARD
    sure_needs = MIN_SURE
    if fits and MIN_SURE_IN_NOISE <= match.sure < MIN_SURE and _stands_out(audio, fired, match):
        sure_needs = MIN_SURE_IN_NOISE
    return fits and match.sure >= sure_needs, sure_needs, last_needs


@dataclass
class WakeWordCheck:
    """Whether the wake word was said, as the Wake Word Verifier found it."""

    said: bool
    gap: float
    """What the wake word costs per sound against what the model heard. 0 at best."""
    needs: float
    """The gap a wake word that was said reaches."""
    sure: float
    """How clearly the word's sounds were heard: their mean log-probability."""
    last: float
    """How clearly the word's last sound was heard on the frames it was laid on."""
    weakest: float
    """The same for the least clear of the word's sounds."""
    phonemes: str
    """The wake word's sounds, in the pronunciation that fit best."""
    ms: int
    """How long the check took."""
    heard: str = ""
    """The sounds the model heard where the wake word was laid and just after it."""
    sure_needs: float = MIN_SURE
    """How clearly they are heard in a wake word that was said, at least."""
    last_needs: float = MIN_LAST
    """How clearly its last sound is heard, at least."""
    weakest_needs: float = MIN_HEARD
    """How clearly every one of its sounds is heard, at least."""
    stretch: np.ndarray | None = None
    """The audio of the wake word's own stretch, for a voice check of it.
    None when it is too short to tell a voice by."""


class Verifier:
    """The Wake Word Verifier's phoneme model. Thread safe: onnxruntime sessions can run concurrently."""

    def __init__(self, path: Path, tokens: Path, threads: int = 1) -> None:
        so = session_options(threads)
        so.log_severity_level = 3
        # Always on the CPU: the file is an 8-bit one, made for it.
        self.session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        names = [line.split()[0] if len(line.split()) > 1 else " "
                 for line in tokens.read_text(encoding="utf-8").split("\n") if line.strip()]
        self.vocab: dict[str, int] = {t: i for i, t in enumerate(names)}
        self.blank = 0
        self._quiet = [i for i, t in enumerate(names) if i != self.blank and (t in MARKS or t.startswith("<"))]
        """Tokens that count as silence with the blank."""
        self._sounds = {t for t, i in self.vocab.items() if i != self.blank and i not in self._quiet}
        self._names = names
        malloc_trim()

    def log_probs(self, audio: np.ndarray) -> np.ndarray:
        """(frames, tokens) log-probabilities, a frame every 20 ms or so."""
        f = features(audio)
        out, n = self.session.run(None, {"x": f[None], "x_lens": np.array([len(f)], dtype=np.int64)})
        return out[0][: int(n[0])]

    def _alike(self, sound: str) -> list[int]:
        group = next((g for g in ALIKE if sound in g), {sound}) | set(ALSO.get(sound, ""))
        return [self.vocab[t] for t in group if t in self.vocab] or [self.vocab[sound]]

    def pronunciations(self, phrase: str, language: str | None = None) -> list[list[str]]:
        """The wake word's sounds, as each voice to try says them."""
        text = " ".join(str(phrase).split())[:80]
        out: list[list[str]] = []
        tried = voices(language)
        for voice in [*ENGLISH, *(v for v in tried if v not in ENGLISH)]:
            # espeak-ng marks a word it says in another language: "(en)ɐlˈɛksə(fr)".
            ipa = re.sub(r"\([a-z-]+\)", "", _ipa(text, voice)) if text else ""
            target = [c for c in ipa if c in self._sounds]
            if len(target) >= 2 and target not in out:
                out.append(target)
        return out

    def _heard(self, lp: np.ndarray) -> str:
        """The sounds the model heard best in these frames, one after the
        other, for a session's page: what was said where the wake word was
        laid and just after it."""
        out: list[str] = []
        last = self.blank
        for i in lp.argmax(axis=1):
            if i != last and i != self.blank:
                out.append(self._names[int(i)])
            last = int(i)
        return "".join(out)

    def score(self, audio: np.ndarray, fired: int,
              targets: list[list[str]]) -> tuple[float, float, float, float, list[str], int, int, str] | None:
        """Raw scores, pronunciation, speaker check bounds and decoded sounds for offline evaluation."""
        match = self._match(audio, fired, targets)
        if match is None:
            return None
        return (match.gap, match.sure, match.own[-1], min(match.own), match.target,
                *match.bounds(len(audio)), match.heard)

    def _match(self, audio: np.ndarray, fired: int, targets: list[list[str]]) -> _Match | None:
        """The pronunciation that fits ``audio`` best and each sound's confidence.
        ``fired``: where in ``audio`` the engine fired. None when no
        pronunciation fits in the audio."""
        lp = self.log_probs(audio).astype(np.float64)
        frames = len(lp)
        if not frames:
            return None
        # Silence is the blank and every mark that isn't a sound.
        lp[:, self.blank] = np.logaddexp.reduce(lp[:, [self.blank, *self._quiet]], axis=1)
        lp[:, self._quiet] = -50.0
        rel = np.maximum(lp - lp.max(axis=1, keepdims=True), FLOOR)
        frame_s = len(audio) / SR / frames
        near = min(frames - 1, int(round(fired / SR / frame_s)))
        first_end = max(0, near - int(round(END_BEFORE_S / frame_s)))
        best = None
        for target in targets:
            ids = [self._alike(c) for c in target]
            fits = np.stack([np.clip(np.logaddexp.reduce(rel[:, i], axis=1), FLOOR, 0.0) for i in ids])
            total, a, b, laid = read(fits, rel[:, self.blank], first_end, frames - 1)
            if a < 0 or (best is not None and total / len(target) <= best.gap):
                continue
            heard = np.stack([np.logaddexp.reduce(lp[a:b + 1][:, i], axis=1) for i in ids])
            # Each sound on its own frames: the best it reaches there.
            own = [float(np.max(np.logaddexp.reduce(lp[on][:, i], axis=1))) for on, i in zip(laid, ids)]
            best = _Match(total / len(target), clearly(heard), own, target, a * frame_s, b * frame_s,
                          self._heard(lp[a: b + 1 + int(round(STRETCH_AFTER_S / frame_s))]), frame_s)
        return best

    def _retry_quiet(self, audio: np.ndarray, fired: int, targets: list[list[str]],
                     first: _Match, min_gap: float) -> _Match | None:
        """Retry one borderline score on a louder copy of the same recording."""
        if first.gap < min_gap - 0.25 or first.sure < MIN_SURE_IN_NOISE - 0.2:
            return None
        if first.gap < min_gap and first.sure < MIN_SURE:
            return None
        if not _plausible_word(first, fired) or not _level_drops(audio, first):
            return None
        # Only between -60 and -30 dBFS. Limit gain to 12 dB and leave
        # the original samples untouched for speaker identification.
        if not 1e-6 <= np.mean(audio ** 2) < 1e-3:
            return None
        gain = min(4.0, 1.0 / float(np.max(np.abs(audio))))
        if gain <= 1.0:
            return None
        _LOG.debug("retrying quiet wake word at %.2fx gain, original gap %.3f, clarity %.3f",
                   gain, first.gap, first.sure)
        try:
            retry = self._match(audio * gain, fired, targets)
        except Exception:
            # The optional retry must never turn a rejection into a skipped check.
            _LOG.exception("retrying a quiet wake word failed")
            return None
        if retry is None or retry.target != first.target or not _plausible_word(retry, fired):
            return None
        # Louder competing speech can sound clearer while fitting the
        # wake word less closely. Both scores must hold or improve.
        if retry.gap < first.gap or retry.sure < first.sure:
            return None
        if abs(retry.start_s - first.start_s) > 0.06 or abs(retry.end_s - first.end_s) > 0.06:
            return None
        return retry

    def check(self, anchor: np.ndarray, head: np.ndarray, phrase: str, language: str | None = None,
              min_gap: float = MIN_GAP, fired: int | None = None) -> WakeWordCheck | None:
        """Whether the wake word ``phrase`` was said, from the wake clip
        ``anchor`` and ``head``, the start of the stream that follows it.
        None when there is nothing to judge it by: no pronunciation or too
        little of the wake clip.

        ``fired``: where in the wake clip the engine fired, in samples, when
        the kiosk says. Otherwise it is where the stream starts in the clip.
        When the stream starts after a chime, only the wake clip contains
        the end of the word. Use the kiosk's pre-detection history to
        locate the trigger in that clip.

        ``min_gap``: the gap the wake word has to reach, ``STRICTNESS``'s for
        the strictness the kiosk is checked with.

        Of 357 recorded wake words, including 103 spoken over a video,
        349 pass at Lenient. Of 14 real sessions
        an engine fired on with no wake word in them, none does. Four of 153
        stretches of TV speech from the same kiosks do. Where microWakeWord
        fired on public recordings of "Okay Nabu", 1,496 of 1,578 from German
        speakers pass, 1,480 of 1,522 from French speakers and 1,401 of 1,496
        from English speakers. So do 16 of 606 phrases that sound like "Hey
        Jarvis" and fired the engine and 1 of 58 firings on 44 hours of
        other speech."""
        t0 = time.perf_counter()
        targets = self.pronunciations(phrase, language)
        if not targets:
            return None
        pad = 0
        if fired is None:
            start = stream_start(anchor, head)
            if start >= len(anchor):
                # The chime separates these recordings. Assuming a full
                # 400 ms tail can cut off the final consonant in a shorter
                # clip. Complete the model's window with silence instead
                # of using speech from after the chime.
                head = head[:0]
                lead, tail = int(CLIP_LEAD_S * SR), int(CLIP_TAIL_S * SR)
                if lead <= len(anchor) <= lead + tail:
                    start = lead
                    pad = max(0, int(AFTER_S * SR) - (len(anchor) - start))
                else:
                    # Legacy clips or incomplete microphone history.
                    start = max(0, len(anchor) - tail)
        else:
            start = max(0, min(int(fired), len(anchor)))
        a0 = max(0, start - int(BEFORE_S * SR))
        if start - a0 < MIN_BEFORE_S * SR:
            return None
        # What came after the engine fired: the rest of the wake clip, then the stream past it.
        after = np.concatenate([anchor[start:], head[len(anchor) - start:]])[: int(AFTER_S * SR)]
        audio = np.concatenate([anchor[a0:start], after]).astype(np.float32)
        trigger = start - a0
        found = self._match(np.pad(audio, (0, pad)) if pad else audio, trigger, targets)
        if found is None:
            return None
        a, b = found.bounds(len(audio))
        stretch = audio[a:b] if b - a >= MIN_STRETCH_S * SR else None
        said, sure_needs, last_needs = _decision(audio, trigger, found, min_gap)
        if not said and not pad:
            retry = self._retry_quiet(audio, trigger, targets, found, min_gap)
            if retry is not None:
                verdict = _decision(audio, trigger, retry, min_gap)
                if verdict[0]:
                    found = retry
                    said, sure_needs, last_needs = verdict
        gap, sure, target = found.gap, found.sure, found.target
        last, weakest = found.own[-1], min(found.own)
        _LOG.debug("wake check: trigger %.3f s, recorded tail %.3f s, padding %.3f s, "
                   "gap %.3f/%s, sure %.3f/%s, last %.3f/%s, weakest %.3f/%s",
                   start / SR, len(after) / SR, pad / SR, gap, min_gap, sure, sure_needs,
                   last, last_needs, weakest, MIN_HEARD)
        return WakeWordCheck(said=said, gap=round(gap, 2), needs=min_gap, sure=round(sure, 2), last=round(last, 2),
                             sure_needs=sure_needs, last_needs=last_needs, weakest=round(weakest, 2),
                             phonemes="".join(target), heard=found.heard,
                             ms=round((time.perf_counter() - t0) * 1000), stretch=stretch)
