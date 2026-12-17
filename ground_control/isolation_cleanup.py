"""Remove residual background from an isolated command before or after speech."""

from __future__ import annotations

import numpy as np

from . import SAMPLE_RATE as SR

FRAME = SR // 20  # 50 ms
PRE_ROLL = 6 * FRAME


def _levels(x: np.ndarray) -> np.ndarray:
    frames = x[:len(x) // FRAME * FRAME].reshape(-1, FRAME)
    return 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)


def delayed_speech(raw: np.ndarray, isolated: np.ndarray) -> tuple[int, bool] | None:
    """Return the speech onset and whether Isolation might have lost a quiet ending.

    Only act on a long stretch of suppressed background followed by a clear
    break and sustained speech. Leave a quiet first word alone if Isolation
    kept it, even when the next word is much louder.
    """
    if len(raw) < SR:
        return None
    before, after = _levels(raw), _levels(isolated)
    peak = after.max()
    strong = (after >= peak - 15) & (after >= before - 10)
    runs = np.flatnonzero(strong[:-2] & strong[1:-1] & strong[2:])
    if not len(runs):
        return None
    first = int(runs[0])
    if first < 20 or peak < -35:
        return None
    # Require a quiet quarter second before the onset, allowing one frame
    # for the beginning of the word. Never mute earlier retained syllables.
    if after[first - 6:first - 1].max() > peak - 32:
        return None
    front = slice(0, first - 6)
    if before[front].max() < peak - 15 or after[front].max() > peak - 15:
        return None
    retained = (after[front] > peak - 35) & (after[front] > before[front] - 10)
    if np.any(retained[1:] & retained[:-1]):
        return None

    # A short phrase that falls away abruptly while the microphone still
    # has sound is worth a second look with less background before it.
    last = int(runs[-1]) + 3
    tail = slice(last, last + 4)
    lost = (before[tail] >= peak - 15) & (after[tail] < before[tail] - 20)
    return first * FRAME, last - first <= 30 and int(np.count_nonzero(lost)) >= 2


def mute_background(isolated: np.ndarray, onset: int) -> np.ndarray:
    """Keep the timing and 300 ms of room before speech. Fade in over 10 ms."""
    out = isolated.copy()
    stop = onset - PRE_ROLL
    out[:stop] = 0
    out[stop:stop + SR // 100] *= np.linspace(0, 1, SR // 100, dtype=np.float32)
    return out


def clearer_ending(original: np.ndarray, retry: np.ndarray, onset: int) -> bool:
    """Require the same voice signal and a stronger, still quiet ending."""
    levels = _levels(original)
    strong = np.flatnonzero(levels >= levels.max() - 15)
    if not len(strong):
        return False
    end = (int(strong[-1]) + 1) * FRAME
    if end <= onset or end + 4 * FRAME > len(original):
        return False
    a, b = original[onset:end], retry[onset:end]
    level_a, level_b = np.linalg.norm(a), np.linalg.norm(b)
    if not 0.9 * level_a <= level_b <= 1.2 * level_a or a @ b < 0.95 * level_a * level_b:
        return False
    old, new = _levels(original[end:]), _levels(retry[end:])
    # A loud new sound after the word could be the other voice returning.
    peak = levels.max()
    return bool(new.max() < peak - 15 and new[:5].max() > peak - 30
                and np.count_nonzero(new[:5] >= old[:5] + 6) >= 2
                and np.all(new[5:] <= np.maximum(peak - 30, old[5:] + 3)))


def trailing_background(raw: np.ndarray, isolated: np.ndarray, silence_s: float = 0.7) -> list[tuple[int, int]]:
    """Return (gap_start, gap_end) sample offsets of suppressed pauses followed by audible sound.

    When another voice keeps a turn open after the user stops speaking,
    Isolation often silences an end-of-speech stretch and then lets a loud
    burst of that voice bleed through. Only act after clear kept speech and
    at least ``silence_s`` of suppressed background audio.
    """
    min_gap = max(14, round(silence_s * SR / FRAME))
    if len(raw) < (min_gap + 10) * FRAME:
        return []
    before, after = _levels(raw), _levels(isolated)
    peak = float(after.max())
    if peak < -35:
        return []
    strong = (after >= peak - 18) & (after >= -38)
    runs = np.flatnonzero(strong[:-2] & strong[1:-1] & strong[2:])
    if not len(runs):
        return []
    quiet = after <= min(peak - 28, -45)
    out: list[tuple[int, int]] = []
    i, n = int(runs[0]) + 3, len(after)
    while i < n:
        if not quiet[i]:
            i += 1
            continue
        j = i + 1
        while j < n and quiet[j]:
            j += 1
        if j - i >= min_gap and j < n:
            suppressed = (before[i:j] >= max(peak - 25, -40)) & (after[i:j] < before[i:j] - 18)
            audible = (after[j:] > min(peak - 25, -42)) & (after[j:] > -42)
            if int(np.count_nonzero(suppressed)) >= 4 and int(np.count_nonzero(audible)) >= 3:
                out.append((i * FRAME, j * FRAME))
        i = j
    return out


def mute_trailing(isolated: np.ndarray, gap_start: int) -> np.ndarray:
    """Keep the timing and 300 ms of room after speech. Fade out over 10 ms."""
    out = isolated.copy()
    stop = min(len(out), gap_start + PRE_ROLL)
    fade = min(SR // 100, len(out) - stop)
    if fade > 0:
        out[stop:stop + fade] *= np.linspace(1, 0, fade, dtype=np.float32)
    out[stop + fade:] = 0
    return out


LOUD_FRAME = SR // 50  # 20 ms


def _speech_p95(audio: np.ndarray) -> tuple[np.ndarray, float] | None:
    n_frames = len(audio) // LOUD_FRAME
    if n_frames < 12:
        return None
    frames = audio[:n_frames * LOUD_FRAME].reshape(n_frames, LOUD_FRAME)
    lvl = 10.0 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    return lvl, float(np.percentile(lvl, 95))


def normalize_loudness(
    audio: np.ndarray,
    target_db: float = -18.0,
    max_gain_db: float = 12.0,
    min_boost_db: float = 2.0,
    quiet_below_db: float = -21.0,
    raw_audio: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, float]:
    """Raise genuinely quiet speech toward ``target_db`` while leaving pauses alone.

    Returns ``(output, gain_db, from_db, to_db)``. Normal or already-loud
    turns return ``gain_db == 0.0`` and the input array untouched. When
    ``raw_audio`` is given, the microphone signal itself must also be below
    ``quiet_below_db`` so turns that started loud at the mic are left alone.
    Gain is capped strictly below -1.5 dBFS against the true sample peak so no
    sample clips or distorts.
    """
    if max_gain_db <= 0:
        return audio, 0.0, 0.0, 0.0
    measured = _speech_p95(audio)
    if measured is None:
        return audio, 0.0, 0.0, 0.0
    lvl, p95 = measured
    if p95 < -52.0 or p95 >= quiet_below_db:
        return audio, 0.0, p95, p95
    if raw_audio is not None:
        raw_measured = _speech_p95(raw_audio)
        if raw_measured is not None and raw_measured[1] >= quiet_below_db:
            return audio, 0.0, p95, p95
    if int(np.count_nonzero(lvl >= max(p95 - 15.0, -52.0))) < 6:
        return audio, 0.0, p95, p95
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-6 or peak >= 0.50:
        return audio, 0.0, p95, p95

    headroom_db = 20.0 * np.log10(0.841 / peak)
    gain_db = min(max_gain_db, target_db - p95, max(0.0, headroom_db))
    if gain_db < min_boost_db:
        return audio, 0.0, p95, p95

    n_frames = len(lvl)
    g = float(10.0 ** (gain_db / 20.0))
    mask = (lvl >= max(p95 - 22.0, -52.0)).astype(np.float32)
    dilated = np.convolve(mask, np.ones(9, dtype=np.float32), mode="same") > 0
    env_f = np.where(dilated, g, 1.0).astype(np.float32)
    env_f = np.convolve(np.pad(env_f, (2, 2), mode="edge"), np.ones(5, dtype=np.float32) / 5.0, mode="valid")
    centers = (np.arange(n_frames, dtype=np.float32) + 0.5) * LOUD_FRAME
    env = np.interp(np.arange(len(audio), dtype=np.float32), centers, env_f).astype(np.float32)
    out = (audio.astype(np.float32) * env).astype(np.float32)
    return out, gain_db, p95, p95 + gain_db
