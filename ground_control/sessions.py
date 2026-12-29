"""Saved sessions, for the Sessions page.

Two kinds: ``voice`` (Voice Match: one command, or a conversation with its
follow-ups) and ``vision`` (Vision Match: one stretch of activity in front of
a kiosk, see ground_control.vision_sessions).

Sessions live in an SQLite database, ``sessions.db`` in the data directory.
Each row keeps the fields the list shows and filters on as columns, the
list's summary of the session and the whole record, which is only read when
one session opens. The files stay next to it in ``sessions/``: a voice
session's audio (``<id>.raw.wav``, ``<id>.clean.wav``, ``<id>.wake.wav``) and
a vision session's frames (``<id>.f<n>.jpg``). Ids sort by time.

Each kind is kept for the retention and has its own cap, so a busy week of
vision sessions never pushes voice sessions out. Sessions saved as JSON files
by earlier versions are imported once, on the first start, and the files are
moved to ``sessions/imported-json``.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

from .audio import read_wav, write_pcm16, write_wav

MAX_SESSIONS = {"voice": 2000, "vision": 3000}
TURN_GAP_S = 0.5
"""Silence between the turns of a conversation in its saved audio."""
CONTINUE_WITHIN_S = 900.0
"""A follow-up joins a session from the same kiosk at most this long after it started."""
_SUMMED = ("audio_s", "turns", "released_s", "dropped_s", "checks", "cpu_ms", "wall_ms")
_AUDIO = ("raw", "clean", "wake")
_FILE = re.compile(r"^([0-9a-f]{18})\.(?:(?:raw|clean|wake)\.wav|f\d+\.jpg)$")
_seq_lock = threading.Lock()
_last = [0]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'voice',
    started REAL,
    saved REAL,
    device_id TEXT,
    device_name TEXT,
    speaker_id TEXT,
    speaker_name TEXT,
    outcome TEXT,
    listing TEXT NOT NULL,
    record TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_kind ON sessions (kind, id);
CREATE INDEX IF NOT EXISTS sessions_device ON sessions (device_id, id);
CREATE INDEX IF NOT EXISTS sessions_started ON sessions (started);
CREATE TABLE IF NOT EXISTS vision_days (
    device_id TEXT NOT NULL,
    day TEXT NOT NULL,
    looks INTEGER NOT NULL DEFAULT 0,
    empty INTEGER NOT NULL DEFAULT 0,
    sessions INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (device_id, day)
);
"""
LOOK_DAYS = 31
"""How many days of each kiosk's look counts are kept."""
LISTINGS = 2
"""Which form of the listings the database holds, in its ``user_version``.
1: with ``heard``, what the user said."""
MAX_HEARD = 200
"""The most characters of what the user said in a listing."""


def new_id() -> str:
    """Microseconds since the epoch (14 hex digits), strictly increasing, then 4 random hex digits."""
    with _seq_lock:
        us = max(time.time_ns() // 1000, _last[0] + 1)
        _last[0] = us
    return f"{us:014x}{os.urandom(2).hex()}"


def id_time(sid: str) -> float | None:
    """When a session id was made, in seconds."""
    try:
        return int(sid[:14], 16) / 1e6
    except ValueError:
        return None


def heard(record: dict[str, Any]) -> str | None:
    """What the user said first, as the assistant's speech to text heard it. Only
    kiosks that send a ``transcript`` signal have it, and only while sessions keep their audio."""
    for s in record.get("signals") or []:
        if s.get("name") == "transcript" and isinstance(s.get("text"), str) and s["text"].strip():
            return s["text"].strip()[:MAX_HEARD]
    return None


def listing(record: dict[str, Any]) -> dict[str, Any]:
    """What the Sessions list shows of a session, without its details."""
    stats = record.get("stats") or {}
    out = {"id": record["id"], "kind": record.get("kind", "voice"), "started": record.get("started"),
           "device_id": record.get("device_id"), "device_name": record.get("device_name")}
    if out["kind"] == "vision":
        out.update({"summary": record.get("summary") or [], "end": stats.get("end"),
                    "duration_s": stats.get("duration_s"), "looks": stats.get("looks"),
                    "round_trip_ms": ((stats.get("ms") or {}).get("round_trip") or {}).get("p50"),
                    "ground_control_ms": ((stats.get("ms") or {}).get("ground_control") or {}).get("p50"),
                    "frames": len(record.get("frames") or []), "model": record.get("model"),
                    "people": record.get("people") or []})
        return out
    out.update({"mode": record.get("mode"), "policy": record.get("policy"),
                "speaker": stats.get("speaker"), "end": stats.get("end"),
                "audio_s": stats.get("audio_s"), "dropped_s": stats.get("dropped_s"),
                "has_audio": record.get("has_audio", False), "heard": heard(record)})
    if record.get("trimming") is False:
        out["trimming"] = False
    return out


class SentAudio:
    """Follow audio delivered to the kiosk, including silence around turns."""

    def __init__(self, seconds: float) -> None:
        self.limit = int(seconds * 16000)
        self.pcm = bytearray()
        self.padding: list[list[int]] = []

    def add(self, pcm: bytes, *, silence: bool = False) -> None:
        at = len(self.pcm) // 2
        if at >= self.limit:
            return
        pcm = pcm[:2 * (self.limit - at)]
        if silence:
            # Sample offsets let the UI line speech up with the original
            # recording without mistaking quiet speech for added silence.
            self.padding.append([at, len(pcm) // 2])
        self.pcm.extend(pcm)


def without_padding(audio: np.ndarray, record: dict[str, Any]) -> np.ndarray:
    """Leave stream padding out of audio used for enrollment."""
    if not record.get("sent_padding"):
        return audio
    parts, at = [], 0
    for start, length in record["sent_padding"]:
        parts.append(audio[at:start])
        at = start + length
    return np.concatenate([*parts, audio[at:]])


class SessionStore:
    def __init__(self, data_dir: Path, keep_days: int = 7, keep_audio: bool = True,
                 keep_frames: bool = True) -> None:
        self.dir = data_dir / "sessions"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep_days = keep_days
        self.keep_audio = keep_audio
        self.keep_frames = keep_frames
        self._lock = threading.RLock()
        self._continuations: dict[str, tuple[float, np.ndarray | None, np.ndarray | None,
                                             np.ndarray | None, list[np.ndarray]]] = {}
        self._db = sqlite3.connect(data_dir / "sessions.db", check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(_SCHEMA)
        self._import_json()
        self._relist()
        self.prune()
        self._prune_files()

    # ── writing ───────────────────────────────────────────────────────────

    def _write(self, record: dict[str, Any]) -> None:
        stats = record.get("stats") or {}
        speaker = stats.get("speaker") or {}
        record["saved_at"] = time.time()
        kind = record.get("kind", "voice")
        outcome = stats.get("end")
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO sessions (id, kind, started, saved, device_id, device_name, speaker_id,"
                " speaker_name, outcome, listing, record) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (record["id"], kind, record.get("started") or id_time(record["id"]), record["saved_at"], record.get("device_id"),
                 record.get("device_name"), speaker.get("id"), speaker.get("name"), outcome,
                 json.dumps(listing(record)), json.dumps(record)))

    def save(self, record: dict[str, Any], raw: np.ndarray | None = None, clean: np.ndarray | SentAudio | None = None,
             wake: np.ndarray | None = None, frames: list[tuple[int, bytes]] | None = None,
             voice_state: tuple[np.ndarray | None, list[np.ndarray]] | None = None) -> str:
        sid = record.setdefault("id", new_id())
        if record.get("kind") == "vision":
            kept = []
            if self.keep_frames:
                for n, jpeg in frames or []:
                    (self.dir / f"{sid}.f{int(n)}.jpg").write_bytes(jpeg)
                    kept.append(int(n))
            record["frames"] = [f for f in record.get("frames") or [] if f.get("n") in kept]
        else:
            record["has_audio"] = bool(self.keep_audio and raw is not None)
            if record["has_audio"]:
                write_wav(self.dir / f"{sid}.raw.wav", raw)
                if isinstance(clean, SentAudio):
                    self._save_sent(sid, record, clean)
                elif clean is not None:
                    write_wav(self.dir / f"{sid}.clean.wav", clean)
            if self.keep_audio and wake is not None and len(wake):
                write_wav(self.dir / f"{sid}.wake.wav", wake)
                record["wake_s"] = round(len(wake) / 16000, 2)
            if record.get("mode") == "follow":
                u_emb, others = voice_state if voice_state is not None else (None, [])
                self._remember_continuation(
                    sid,
                    wake[:48000].copy() if wake is not None and len(wake) else None,
                    raw[-32000:].copy() if raw is not None and len(raw) else None,
                    u_emb.copy() if u_emb is not None else None,
                    [e.copy() for e in others],
                )
        self._write(record)
        self.prune()
        return sid

    def _save_sent(self, sid: str, record: dict[str, Any], sent: SentAudio, previous: Path | None = None) -> None:
        # Join the actual streams directly. The half-second separator on
        # the microphone timeline was never part of the assistant stream.
        prior = b""
        if previous:
            with wave.open(str(previous), "rb") as w:
                prior = w.readframes(w.getnframes())
        offset = len(prior) // 2
        record["sent_samples"] = offset + len(sent.pcm) // 2
        record.setdefault("sent_padding", []).extend([offset + a, n] for a, n in sent.padding)
        write_pcm16(self.dir / f"{sid}.clean.wav", prior + sent.pcm)

    def _remember_continuation(self, sid: str, wake: np.ndarray | None, tail: np.ndarray | None,
                               user_emb: np.ndarray | None = None,
                               other_embs: list[np.ndarray] | None = None) -> None:
        now = time.time()
        with self._lock:
            stale = [k for k, entry in self._continuations.items() if now - entry[0] >= CONTINUE_WITHIN_S]
            for k in stale:
                self._continuations.pop(k, None)
            while len(self._continuations) >= 32:
                oldest = min(self._continuations, key=lambda k: self._continuations[k][0])
                self._continuations.pop(oldest, None)
            self._continuations[sid] = (now, wake, tail, user_emb, list(other_embs or []))

    def continuation_state(self, sid: str) -> tuple[np.ndarray | None, np.ndarray | None,
                                                    np.ndarray | None, list[np.ndarray]]:
        """Wake clip, recent microphone tail and voice embeddings for a continuing conversation."""
        with self._lock:
            cached = self._continuations.get(sid)
            if cached is not None and time.time() - cached[0] < CONTINUE_WITHIN_S:
                _, wake, tail, u_emb, others = cached
                return (wake.copy() if wake is not None else None,
                        tail.copy() if tail is not None else None,
                        u_emb.copy() if u_emb is not None else None,
                        [e.copy() for e in others])
            wake_path = self.audio_path(sid, "wake")
            raw_path = self.audio_path(sid, "raw")
        wake = read_wav(wake_path)[:48000] if wake_path else None
        tail = read_wav(raw_path)[-32000:] if raw_path else None
        return wake, tail, None, []

    def continuation_audio(self, sid: str) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Wake clip and recent microphone tail for a continuing conversation."""
        wake, tail, _, _ = self.continuation_state(sid)
        return wake, tail

    def continuing(self, sid: str | None, device_id: str | None) -> bool:
        """Whether a follow-up from ``device_id`` can join session ``sid``."""
        prev = self.get(sid) if isinstance(sid, str) else None
        return bool(prev and prev.get("mode") == "follow" and prev.get("device_id") == device_id
                    and time.time() - (prev.get("started") or 0) < CONTINUE_WITHIN_S)

    def append(self, sid: str, record: dict[str, Any], raw: np.ndarray | None = None,
               clean: np.ndarray | SentAudio | None = None,
               voice_state: tuple[np.ndarray | None, list[np.ndarray]] | None = None) -> str:
        """A follow-up turn, after the turns already saved under ``sid``: its
        audio after theirs, its times moved to match and the stats added up."""
        if self.get(sid) is None:
            return self.save({**record, "id": sid}, raw, clean, voice_state=voice_state)
        with self._lock:
            prev = self.get(sid) or {}
            raw_prev = self.audio_path(sid, "raw")
            heard = read_wav(raw_prev) if raw_prev else None
            before = len(heard) / 16000 if heard is not None else float((prev.get("stats") or {}).get("audio_s") or 0)
            offset = round(before + TURN_GAP_S, 3)
            turns = int((prev.get("stats") or {}).get("turns") or 0)

            def moved(item: dict[str, Any]) -> dict[str, Any]:
                out = dict(item)
                for key in ("t", "cut"):
                    if isinstance(out.get(key), (int, float)):
                        out[key] = round(out[key] + offset, 3)
                if isinstance(out.get("turn"), int) and out["turn"]:
                    out["turn"] += turns
                return out

            prev["events"] = prev.get("events", []) + [moved(e) for e in record.get("events", [])]
            prev["timeline"] = prev.get("timeline", []) + [moved(t) for t in record.get("timeline", [])]
            if record.get("released") or "released" in prev:
                prev["released"] = prev.get("released", []) + [[round(a + offset, 3), round(b + offset, 3)]
                                                                for a, b in record.get("released", [])]
            if record.get("user_speech"):
                prev["user_speech"] = prev.get("user_speech", []) + [[round(a + offset, 3), round(b + offset, 3)]
                                                                     for a, b in record["user_speech"]]
            prev["followups"] = prev.get("followups", []) + [offset]
            if record.get("signals"):
                prev["signals"] = prev.get("signals", []) + [moved(s) for s in record["signals"]]
            # How the conversation ended is how its last turn did. What the kiosk said about itself stays the first turn's.
            if record.get("ended_by"):
                prev["ended_by"] = record["ended_by"]
            else:
                prev.pop("ended_by", None)
            if record.get("kiosk") and not prev.get("kiosk"):
                prev["kiosk"] = record["kiosk"]
            old, new = prev.get("stats") or {}, record.get("stats") or {}
            stats = {**old, **{k: new[k] for k in ("end", "rejected", "model") if k in new}}
            for key in _SUMMED:
                if key in old or key in new or prev.get("trimming") is not False:
                    stats[key] = round(float(old.get(key) or 0) + float(new.get(key) or 0), 3)
            if "speech_s" in old or "speech_s" in new:
                stats["speech_s"] = round(float(old.get("speech_s") or 0) + float(new.get("speech_s") or 0), 3)
            stats["audio_s"] = round(stats["audio_s"] + TURN_GAP_S, 3)
            if "turns" in stats:
                stats["turns"] = int(stats["turns"])
            # Who the conversation is with: the first turn that recognized
            # them, since a follow-up only carries that on.
            if not (old.get("speaker") or {}).get("name"):
                stats["speaker"] = new.get("speaker")
            prev["stats"] = stats
            gap = np.zeros(int(TURN_GAP_S * 16000), dtype=np.float32)
            if self.keep_audio and heard is not None and raw is not None:
                write_wav(self.dir / f"{sid}.raw.wav", np.concatenate([heard, gap, raw]))
                clean_prev = self.audio_path(sid, "clean")
                if isinstance(clean, SentAudio):
                    self._save_sent(sid, prev, clean, clean_prev)
                elif clean is not None:
                    parts = [read_wav(clean_prev), gap] if clean_prev else []
                    write_wav(self.dir / f"{sid}.clean.wav", np.concatenate([*parts, clean]))
            if prev.get("mode") == "follow":
                old_entry = self._continuations.get(sid)
                old_wake = old_entry[1] if old_entry is not None else None
                new_tail = raw[-32000:].copy() if raw is not None and len(raw) else (
                    old_entry[2] if old_entry is not None else None
                )
                old_u = old_entry[3] if old_entry is not None else None
                old_o = old_entry[4] if old_entry is not None else []
                if voice_state is not None:
                    u_emb, others = voice_state
                    new_u = u_emb.copy() if u_emb is not None else old_u
                    new_o = [e.copy() for e in others] if others else old_o
                else:
                    new_u, new_o = old_u, old_o
                self._remember_continuation(sid, old_wake, new_tail, new_u, new_o)
            self._write(prev)
            return sid

    # ── reading ───────────────────────────────────────────────────────────

    def _ids(self) -> list[str]:
        with self._lock:
            return [r[0] for r in self._db.execute("SELECT id FROM sessions ORDER BY id DESC")]

    def _where(self, kind: str | None, device_id: str | None, device: str | None, person: str | None,
               show: str | None, q: str | None, since: float | None) -> tuple[str, list[Any]]:
        sql, args = [], []
        if kind:
            sql.append("kind = ?")
            args.append(kind)
        if device_id:
            sql.append("device_id = ?")
            args.append(device_id)
        if device:
            # A kiosk by the name the list shows, or its id when it has none.
            sql.append("COALESCE(NULLIF(device_name, ''), device_id) = ?")
            args.append(device)
        if person == "unknown":
            sql.append("kind = 'voice' AND speaker_id IS NULL")
        elif person:
            sql.append("speaker_id = ?")
            args.append(person)
        if show == "cut":
            sql.append("outcome = 'other_voice'")
        elif show == "rej":
            # false_positive: sessions that Ground Control 2026.12.4 to 2026.12.7 saved
            # when its Wake Word Verifier stopped them.
            sql.append("outcome IN ('rejected', 'false_positive')")
        if q:
            sql.append("(COALESCE(device_name, device_id, '') || ' ' || COALESCE(speaker_name, "
                       "CASE WHEN kind = 'voice' THEN 'unknown' ELSE 'vision' END) || ' ' || "
                       "COALESCE(json_extract(listing, '$.heard'), json_extract(listing, '$.summary'), '')) LIKE ?")
            args.append(f"%{q}%")
        if since is not None:
            sql.append("started >= ?")
            args.append(since)
        return (" WHERE " + " AND ".join(sql)) if sql else "", args

    def list(self, limit: int = 100, device_id: str | None = None, *, offset: int = 0, kind: str | None = None,
             device: str | None = None, person: str | None = None, show: str | None = None,
             q: str | None = None, since: float | None = None) -> list[dict[str, Any]]:
        where, args = self._where(kind, device_id, device, person, show, q, since)
        with self._lock:
            rows = self._db.execute(f"SELECT listing FROM sessions{where} ORDER BY id DESC LIMIT ? OFFSET ?",
                                    (*args, int(limit), int(offset))).fetchall()
        return [json.loads(r[0]) for r in rows]

    def count(self, **filters: Any) -> int:
        where, args = self._where(filters.get("kind"), filters.get("device_id"), filters.get("device"),
                                  filters.get("person"), filters.get("show"), filters.get("q"), filters.get("since"))
        with self._lock:
            return self._db.execute(f"SELECT COUNT(*) FROM sessions{where}", args).fetchone()[0]

    def kiosks(self) -> list[str]:
        """Every kiosk with a session, by the name the list shows."""
        with self._lock:
            return [r[0] for r in self._db.execute(
                "SELECT DISTINCT COALESCE(NULLIF(device_name, ''), device_id) AS k FROM sessions"
                " WHERE k IS NOT NULL ORDER BY k")]

    def counts(self, since: float) -> dict[str, Any]:
        """Sessions since ``since`` by kind and outcome, for the Overview."""
        with self._lock:
            rows = self._db.execute("SELECT kind, outcome, COUNT(*) FROM sessions WHERE started >= ?"
                                    " GROUP BY kind, outcome", (since,)).fetchall()
        out: dict[str, Any] = {"voice": {"total": 0}, "vision": {"total": 0}}
        for kind, outcome, n in rows:
            k = out.setdefault(kind, {"total": 0})
            k["total"] += n
            if outcome:
                k[outcome] = k.get(outcome, 0) + n
        return out

    def get(self, sid: str) -> dict[str, Any] | None:
        if not isinstance(sid, str) or not sid.isalnum():
            return None
        with self._lock:
            row = self._db.execute("SELECT record FROM sessions WHERE id = ?", (sid,)).fetchone()
        return json.loads(row[0]) if row else None

    def saved_at(self, sid: str) -> float | None:
        """When a session was last written: its last turn, or when a vision session ended."""
        with self._lock:
            row = self._db.execute("SELECT saved FROM sessions WHERE id = ?", (sid,)).fetchone()
        return row[0] if row else None

    def audio_path(self, sid: str, kind: str) -> Path | None:
        if not sid.isalnum() or kind not in _AUDIO:
            return None
        p = self.dir / f"{sid}.{kind}.wav"
        return p if p.is_file() else None

    def frame_path(self, sid: str, n: Any) -> Path | None:
        if not sid.isalnum() or not str(n).isdigit():
            return None
        p = self.dir / f"{sid}.f{int(n)}.jpg"
        return p if p.is_file() else None

    # ── deleting ──────────────────────────────────────────────────────────

    def _files(self, sid: str) -> list[Path]:
        return [*(self.dir / f"{sid}.{k}.wav" for k in _AUDIO), *self.dir.glob(f"{sid}.f*.jpg")]

    def delete(self, sid: str) -> bool:
        if not isinstance(sid, str) or not sid.isalnum():
            return False
        with self._lock:
            found = self._db.execute("DELETE FROM sessions WHERE id = ?", (sid,)).rowcount > 0
        for p in self._files(sid):
            if p.exists():
                p.unlink()
                found = True
        return found

    def frames_stats(self) -> dict[str, int]:
        files = list(self.dir.glob("*.f*.jpg"))
        return {"frames": len(files), "bytes": sum(p.stat().st_size for p in files)}

    def delete_frames(self) -> dict[str, int]:
        """Every vision session's frames, at once. The sessions stay."""
        gone = self.frames_stats()
        for p in self.dir.glob("*.f*.jpg"):
            p.unlink(missing_ok=True)
        with self._lock:
            rows = self._db.execute("SELECT record FROM sessions WHERE kind = 'vision'").fetchall()
            for (raw,) in rows:
                record = json.loads(raw)
                if record.get("frames"):
                    record["frames"] = []
                    self._write(record)
        return gone

    # ── each kiosk's looks, by day ────────────────────────────────────────

    def add_looks(self, device_id: str | None, counts: dict[str, int], day: str | None = None) -> None:
        """Looks, empty looks and vision sessions for the kiosk's day (local time)."""
        if not device_id or not any(counts.values()):
            return
        day = day or time.strftime("%Y-%m-%d")
        with self._lock:
            self._db.execute(
                "INSERT INTO vision_days (device_id, day, looks, empty, sessions) VALUES (?,?,?,?,?)"
                " ON CONFLICT (device_id, day) DO UPDATE SET looks = looks + excluded.looks,"
                " empty = empty + excluded.empty, sessions = sessions + excluded.sessions",
                (device_id, day, int(counts.get("looks", 0)), int(counts.get("empty", 0)),
                 int(counts.get("sessions", 0))))

    def looks(self, days: int = 7, device_id: str | None = None) -> dict[str, list[dict[str, Any]]]:
        """Each kiosk's look counts for its last ``days`` days, newest first."""
        since = time.strftime("%Y-%m-%d", time.localtime(time.time() - (days - 1) * 86400))
        sql, args = "SELECT device_id, day, looks, empty, sessions FROM vision_days WHERE day >= ?", [since]
        if device_id:
            sql += " AND device_id = ?"
            args.append(device_id)
        out: dict[str, list[dict[str, Any]]] = {}
        with self._lock:
            for d, day, looks, empty, sessions in self._db.execute(sql + " ORDER BY day DESC", args):
                out.setdefault(d, []).append({"day": day, "looks": looks, "empty": empty, "sessions": sessions})
        return out

    def forget_looks(self, device_id: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM vision_days WHERE device_id = ?", (device_id,))

    def rekey_device(self, old_id: str, new_id: str, name: str | None = None) -> None:
        """Move saved sessions and daily look counts from ``old_id`` to ``new_id``."""
        if not old_id or not new_id or old_id == new_id:
            return
        clean_name = name.strip() if isinstance(name, str) and name.strip() else None
        with self._lock:
            rows = self._db.execute(
                "SELECT id, device_name, listing, record FROM sessions WHERE device_id = ?",
                (old_id,),
            ).fetchall()
            for sid, prev_name, raw_listing, raw_record in rows:
                next_name = clean_name or prev_name
                lst = json.loads(raw_listing)
                rec = json.loads(raw_record)
                lst["device_id"] = new_id
                rec["device_id"] = new_id
                if next_name:
                    lst["device_name"] = next_name
                    rec["device_name"] = next_name
                self._db.execute(
                    "UPDATE sessions SET device_id = ?, device_name = ?, listing = ?, record = ? WHERE id = ?",
                    (new_id, next_name, json.dumps(lst), json.dumps(rec), sid),
                )
            days = self._db.execute(
                "SELECT day, looks, empty, sessions FROM vision_days WHERE device_id = ?",
                (old_id,),
            ).fetchall()
            for day, looks, empty, sess in days:
                self._db.execute(
                    "INSERT INTO vision_days (device_id, day, looks, empty, sessions) VALUES (?,?,?,?,?)"
                    " ON CONFLICT (device_id, day) DO UPDATE SET looks = looks + excluded.looks,"
                    " empty = empty + excluded.empty, sessions = sessions + excluded.sessions",
                    (new_id, day, looks, empty, sess),
                )
            self._db.execute("DELETE FROM vision_days WHERE device_id = ?", (old_id,))

    def rename_device(self, device_id: str, name: str) -> None:
        """Update ``device_name`` on saved sessions for ``device_id`` after a rename."""
        clean_name = name.strip() if isinstance(name, str) else ""
        if not device_id or not clean_name:
            return
        with self._lock:
            rows = self._db.execute(
                "SELECT id, listing, record FROM sessions WHERE device_id = ? AND COALESCE(device_name, '') != ?",
                (device_id, clean_name),
            ).fetchall()
            for sid, raw_listing, raw_record in rows:
                lst = json.loads(raw_listing)
                rec = json.loads(raw_record)
                lst["device_name"] = clean_name
                rec["device_name"] = clean_name
                self._db.execute(
                    "UPDATE sessions SET device_name = ?, listing = ?, record = ? WHERE id = ?",
                    (clean_name, json.dumps(lst), json.dumps(rec), sid),
                )

    def prune(self) -> None:
        with self._lock:
            self._db.execute("DELETE FROM vision_days WHERE day < ?",
                             (time.strftime("%Y-%m-%d", time.localtime(time.time() - LOOK_DAYS * 86400)),))
            cutoff = time.time() - self.keep_days * 86400
            # By the time in the id, like the list's order.
            old = [sid for (sid,) in self._db.execute("SELECT id FROM sessions")
                   if (made := id_time(sid)) is not None and made < cutoff]
            for kind, cap in MAX_SESSIONS.items():
                old += [r[0] for r in self._db.execute(
                    "SELECT id FROM sessions WHERE kind = ? ORDER BY id DESC LIMIT -1 OFFSET ?", (kind, cap))]
            for sid in set(old):
                self.delete(sid)

    def _prune_files(self) -> None:
        """Expired files that no session has, as after an earlier database was restored."""
        cutoff = time.time() - self.keep_days * 86400
        known = set(self._ids())
        for path in self.dir.iterdir():
            m = _FILE.match(path.name)
            if m and m.group(1) not in known and (id_time(m.group(1)) or cutoff) < cutoff:
                path.unlink(missing_ok=True)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ── sessions from earlier versions ────────────────────────────────────

    def _relist(self) -> None:
        """What was said and who a camera recognized, into the listings that an earlier version saved without them."""
        with self._lock:
            if self._db.execute("PRAGMA user_version").fetchone()[0] >= LISTINGS:
                return
            rows = self._db.execute("SELECT id, record FROM sessions WHERE"
                                    " (kind = 'voice' AND record LIKE '%\"transcript\"%')"
                                    " OR (kind = 'vision' AND record LIKE '%\"people\"%')").fetchall()
            self._db.execute("BEGIN")
            self._db.executemany("UPDATE sessions SET listing = ? WHERE id = ?",
                                 [(json.dumps(listing(json.loads(raw))), sid) for sid, raw in rows])
            self._db.execute("COMMIT")
            self._db.execute(f"PRAGMA user_version = {LISTINGS}")

    def _import_json(self) -> None:
        """Sessions saved as ``<id>.json`` files, into the database once."""
        files = sorted(self.dir.glob("*.json"))
        if not files:
            return
        moved = self.dir / "imported-json"
        moved.mkdir(exist_ok=True)
        for f in files:
            try:
                record = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            record.setdefault("id", f.stem)
            if record["id"] != f.stem or not f.stem.isalnum():
                continue
            with self._lock:
                exists = self._db.execute("SELECT 1 FROM sessions WHERE id = ?", (f.stem,)).fetchone()
            if not exists:
                self._write(record)
            f.replace(moved / f.name)
