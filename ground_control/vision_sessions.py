"""Vision sessions: one stretch of activity in front of one kiosk.

A session starts when someone engages with the kiosk (a face looking at it, a
hand gesture or a committed air swipe, with up to ``PREROLL_S`` seconds of
approach frames before it), takes in every look after it and ends ``AWAY_S``
seconds after their face turns away, ``GAP_S`` seconds after the last look
that found them, when the kiosk's vision socket closes or after 30 minutes,
when a new one continues it. Empty looks and faces that stay turned away open
no session: they are only counted per kiosk and day, so the Sessions list
never fills up with empty stretches.

Each session keeps every look's result and times, what the kiosk did with
them (its outcome messages: the screensaver dismissed or postponed, a finger
gesture and the action it ran) and, while Keep frames is on, up to
``MAX_FRAMES`` of the frames as they came in: the first look, the first face
looking at the kiosk, each new finger reading and the last look.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any

from .sessions import new_id

GAP_S = 10.0
"""A session ends this long after the last look that found a face looking at the kiosk or a hand."""
AWAY_S = 3.0
"""A session ends this long after a face turns away with no hand gesture or air swipe."""
PREROLL_S = 2.0
"""Approach looks and burst frames buffered before someone engages with the kiosk."""
MAX_S = 1800.0
"""A longer stretch goes on in a new session."""
MAX_FRAMES = 8


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    return round(v[min(len(v) - 1, int(round(q * (len(v) - 1))))], 1)


def _spread(values: list[float]) -> dict[str, float | None]:
    return {"p50": _pct(values, 0.5), "p95": _pct(values, 0.95), "max": round(max(values), 1) if values else None}


DIRECTIONS = ("left", "right", "up", "down")
OUTCOMES = ("screensaver_dismissed", "screensaver_postponed", "gesture", "air_swipe", "pin_skipped", "lockdown_off",
            "lockdown_on", "face_light")
"""What a kiosk reports doing for a vision session: the screensaver dismissed
or postponed, a finger gesture's action, a Compass air swipe and the view it
moved to, the kiosk or lockdown PIN skipped for a recognized person, Lockdown
Mode turned off or on by faces and the face light turned on for a dark face
(``light``: screen or flashlight)."""


@dataclass
class _Frame:
    n: int
    reason: str
    t: float
    jpeg: bytes
    rotation: int
    boxes: dict[str, Any]


@dataclass
class VisionSession:
    device_id: str | None
    device_name: str | None
    model: str
    on_gpu: bool
    started: float
    continues: str | None = None
    models: dict[str, str] | None = None
    """Each feature's model when they differ (``model`` is then ``mixed``)."""
    id: str = field(default_factory=new_id)
    looks: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    frames: list[_Frame] = field(default_factory=list)
    last: _Frame | None = None
    last_found: float = 0.0
    turned_away_at: float | None = None
    dropped: int = 0
    failed: int = 0
    _facing_seen: bool = False
    _face_seen: bool = False
    _hand_seen: bool = False
    _reading: int | None = None
    _pending: tuple[int, str, float, _Frame | None] | None = None
    _person: str | None = None
    people: dict[str, str] = field(default_factory=dict)
    """Face Recognition: everyone recognized in the session, id to name."""
    """A new finger reading seen on one hand look: (fingers, gesture, t, its frame)."""

    def t(self, now: float) -> float:
        return round(now - self.started, 2)


def look_ms(ms: dict[str, float]) -> float:
    """How long a look took on Ground Control: its ``total``, or the sum of its
    stages for a look saved before stages could overlap."""
    return ms["total"] if "total" in ms else sum(ms.values())


def summarize_look(faces: list[dict[str, Any]] | None, hand: dict[str, Any] | None) -> tuple[dict | None, dict | None]:
    """What a look found, kept small: the largest face and the shown hand."""
    face = None
    if faces:
        top = faces[0]
        face = {"count": len(faces), "frontal": any(f.get("frontal") for f in faces),
                "width": top["box"][2], "yaw": top.get("yaw"), "pitch": top.get("pitch")}
    hand_out = None
    if hand:
        hand_out = {"gesture": hand.get("gesture"), "fingers": hand.get("fingers"), "score": hand.get("score")}
    return face, hand_out


class VisionTracker:
    """The sessions of one kiosk's vision socket.

    ``save(record, frames)`` stores a finished session (``frames``: a list of
    ``(n, jpeg)``), ``keep_frames()`` says whether frames are kept at all and
    ``publish(event)`` tells the web UI's live view. The kiosk's look counts
    for the day add up in ``counts`` until ``take_counts`` hands them over.
    """

    def __init__(self, device_id: str | None, device_name: str | None, model: str, on_gpu: bool,
                 keep_frames, save, publish=None, clock=time.time, models: dict[str, str] | None = None) -> None:
        self.device_id = device_id
        self.device_name = device_name
        self.model = model
        self.models = models
        self.on_gpu = on_gpu
        self._keep_frames = keep_frames
        self._save = save
        self._publish = publish or (lambda event: None)
        self._clock = clock
        self.current: VisionSession | None = None
        self.counts = {"looks": 0, "empty": 0, "sessions": 0}
        self._preroll: list[dict[str, Any]] = []
        self._told: tuple[dict[str, Any] | None, list[dict[str, Any]] | None] = (None, None)
        """Who Face Recognition last named at the kiosk and in view. A session
        that starts while they are still there gets them from here."""

    def take_counts(self) -> dict[str, int]:
        """The looks, empty looks and sessions counted since the last call."""
        out, self.counts = self.counts, {"looks": 0, "empty": 0, "sessions": 0}
        return out

    # ── looks ─────────────────────────────────────────────────────────────

    def look(self, frame_id: Any, want: tuple[str, ...], faces: list[dict[str, Any]] | None,
             hand: dict[str, Any] | None, ms: dict[str, float], jpeg: bytes, rotation: int = 0,
             encode_ms: float | None = None, rtt_ms: float | None = None, now: float | None = None,
             *, air_swipe: str | None = None, swipe_crops: list[list[float]] | None = None,
             prewake: bool = False, burst_start: bool = False) -> None:
        now = self._clock() if now is None else now
        swipe_dir = air_swipe if air_swipe in DIRECTIONS else None
        facing = bool(faces) and any(f.get("frontal") for f in faces)
        away_face = bool(faces) and not facing
        found = ((facing and "face" in want)
                 or (hand is not None and "hands" in want)
                 or swipe_dir is not None)
        active = found or (self.current is not None and facing)
        if not prewake:
            self.counts["looks"] += 1
        s = self.current
        # The kiosk's round trip for its previous frame comes with this one.
        if s is not None and rtt_ms is not None and s.looks:
            s.looks[-1]["rtt"] = round(float(rtt_ms), 1)
        elif s is None and rtt_ms is not None and self._preroll:
            self._preroll[-1]["rtt_ms"] = round(float(rtt_ms), 1)
        if s is not None and not active:
            if s.turned_away_at is not None and now - s.turned_away_at >= AWAY_S:
                self.close("turned_away", now)
                s = None
            elif now - s.last_found > GAP_S:
                self.close("idle", now)
                s = None
        if s is not None and now - s.started > MAX_S:
            prev = s.id
            self.close("long", now)
            s = self._start(now, continues=prev) if found else None
        if s is None:
            if not found:
                while self._preroll and now - self._preroll[0]["now"] > PREROLL_S:
                    self._preroll.pop(0)
                if burst_start and "swipes" in want:
                    self._preroll = [b for b in self._preroll if "swipes" not in b["want"]]
                if ("swipes" in want or away_face) and len(self._preroll) < 20:
                    self._preroll.append({
                        "want": want, "faces": faces, "hand": hand, "ms": ms, "jpeg": jpeg,
                        "rotation": rotation, "encode_ms": encode_ms, "rtt_ms": None,
                        "swipe_crops": swipe_crops, "prewake": prewake, "now": now,
                    })
                if not prewake:
                    # Nothing engaging with the kiosk and no session going on.
                    self.counts["empty"] += 1
                return
            while self._preroll and now - self._preroll[0]["now"] > PREROLL_S:
                self._preroll.pop(0)
            if self._preroll:
                buffered = list(self._preroll)
                self._preroll.clear()
                reclaimed = sum(1 for b in buffered if not b["prewake"])
                self.counts["empty"] = max(0, self.counts["empty"] - reclaimed)
                s = self._start(buffered[0]["now"], recognize_at=now)
                for b in buffered:
                    self._append_look(
                        s, b["want"], b["faces"], b["hand"], b["ms"], b["jpeg"], b["rotation"],
                        b["encode_ms"], b["rtt_ms"], b["now"], None, b["swipe_crops"],
                    )
            else:
                s = self._start(now)
        else:
            self._preroll.clear()
        if active:
            s.last_found = now
            s.turned_away_at = None
        elif away_face and s.turned_away_at is None:
            s.turned_away_at = now
        if prewake and swipe_dir is None and not active:
            return
        self._append_look(s, want, faces, hand, ms, jpeg, rotation, encode_ms, None, now, swipe_dir, swipe_crops,
                          found=active)

    def _append_look(
        self,
        s: VisionSession,
        want: tuple[str, ...],
        faces: list[dict[str, Any]] | None,
        hand: dict[str, Any] | None,
        ms: dict[str, float],
        jpeg: bytes,
        rotation: int,
        encode_ms: float | None,
        next_rtt_ms: float | None,
        now: float,
        swipe_dir: str | None,
        swipe_crops: list[list[float]] | None,
        *,
        found: bool = False,
    ) -> None:
        face, hand_out = summarize_look(faces, hand)
        t = s.t(now)
        entry: dict[str, Any] = {
            "t": t, "want": "".join(w[0] for w in want), "face": face, "hand": hand_out,
            "ms": {k: v for k, v in ms.items()},
        }
        if swipe_dir is not None:
            entry["swipe"] = swipe_dir
        if encode_ms is not None:
            entry["enc"] = round(float(encode_ms), 1)
        if next_rtt_ms is not None:
            entry["rtt"] = round(float(next_rtt_ms), 1)
        s.looks.append(entry)
        if found or swipe_dir is not None:
            s.last_found = now
        boxes: dict[str, Any] = {
            "faces": [[*f["box"], bool(f.get("frontal"))] for f in faces or []],
            "hand": [*hand["box"], hand.get("fingers")] if hand and hand.get("box") else None,
        }
        if swipe_crops:
            boxes["crops"] = swipe_crops
        if swipe_dir is not None:
            boxes["swipe"] = swipe_dir
        frame = _Frame(len(s.looks) - 1, "look", t, jpeg, rotation, boxes) if self._keep_frames() else None
        reasons = self._steps(s, t, face, hand_out, "h" in entry["want"], frame, swipe_dir=swipe_dir)
        self._frame(s, frame, reasons)
        self._publish({"type": "vision_look", "device_id": self.device_id, "session": s.id, "t": t,
                       "want": entry["want"], "face": face, "hand": hand_out, "swipe": swipe_dir, "ms": entry["ms"]})

    def _start(self, now: float, continues: str | None = None,
               *, recognize_at: float | None = None) -> VisionSession:
        s = VisionSession(self.device_id, self.device_name, self.model, self.on_gpu, started=now,
                          continues=continues, last_found=now, models=self.models)
        self.current = s
        self.counts["sessions"] += 1
        self._publish({"type": "vision_start", "device_id": self.device_id, "session": s.id})
        # Someone named before this session began: on its first look, which
        # is recognized before the look opens the session, or in the session
        # this one carries on from.
        self.person(*self._told, now=now if recognize_at is None else recognize_at)
        return s

    def _steps(self, s: VisionSession, t: float, face: dict | None, hand: dict | None, hand_look: bool,
               frame: _Frame | None, *, swipe_dir: str | None = None) -> list[str]:
        """The moments worth a step, and a frame: the first face, the first
        face looking at the kiosk, the first hand and each new finger reading.

        A new reading counts once the next hand look reads the same, and its
        step and frame are the first of the two. A hand moving between two
        shapes is blurred and reads as anything for one look (a closing fist
        as 5 fingers), and the kiosk never acts on one look either: its
        gesture needs the count held."""
        reasons = []
        if face and not s._face_seen:
            s._face_seen = True
            s.events.append({"type": "face", "t": t, "frontal": face["frontal"], "width": face["width"]})
        if face and face["frontal"] and not s._facing_seen:
            s._facing_seen = True
            s.events.append({"type": "facing", "t": t, "width": face["width"]})
            reasons.append("facing")
        if hand and not s._hand_seen:
            s._hand_seen = True
            s.events.append({"type": "hand", "t": t})
        if swipe_dir is not None:
            s.events.append({"type": "swipe_detected", "t": t, "direction": swipe_dir})
            reasons.append("air_swipe")
        if not hand_look:
            return reasons
        fingers = hand["fingers"] if hand else None
        pending = s._pending
        if fingers is None or fingers == s._reading:
            s._pending = None
        elif pending is not None and pending[0] == fingers:
            n, gesture, first_t, first_frame = pending
            s.events.append({"type": "fingers", "t": first_t, "fingers": n, "gesture": gesture})
            s._reading, s._pending = n, None
            if first_frame is not None and len(s.frames) < MAX_FRAMES - 1 \
                    and all(f.n != first_frame.n for f in s.frames):
                first_frame.reason = "reading"
                s.frames.append(first_frame)
        else:
            s._pending = (fingers, hand["gesture"], t, frame)
        return reasons

    def _frame(self, s: VisionSession, frame: _Frame | None, reasons: list[str]) -> None:
        if frame is None:
            return
        n = frame.n
        if reasons:
            frame.reason = reasons[0]
        if n == 0:
            frame.reason = "first"
            s.frames.append(frame)
        elif reasons and len(s.frames) < MAX_FRAMES - 1:
            s.frames.append(frame)
        s.last = frame

    # ── what the kiosk did, and how it went ──────────────────────────────

    def outcome(self, message: dict[str, Any], now: float | None = None) -> None:
        """An outcome message from the kiosk, in the session it belongs to."""
        s = self.current
        if s is None:
            return
        now = self._clock() if now is None else now
        what = message.get("what")
        if what not in OUTCOMES:
            return
        # Postponing repeats while someone stays: the first one says it.
        if what == "screensaver_postponed" and any(e["type"] == what for e in s.events):
            return
        event = {"type": what, "t": s.t(now)}
        if what == "gesture":
            if isinstance(message.get("fingers"), int):
                event["fingers"] = message["fingers"]
            if isinstance(message.get("action"), str):
                event["action"] = message["action"][:120]
        if what == "air_swipe":
            if message.get("direction") in DIRECTIONS:
                event["direction"] = message["direction"]
            if isinstance(message.get("action"), str):
                event["action"] = message["action"][:120]
        if what in ("pin_skipped", "lockdown_off"):
            if isinstance(message.get("name"), str):
                event["name"] = message["name"][:60]
            if what == "pin_skipped":
                event["mode"] = "lockdown" if message.get("mode") == "lockdown" else "kiosk"
        if what == "face_light":
            event["light"] = "flashlight" if message.get("light") == "flashlight" else "screen"
        s.events.append(event)
        # The frame the kiosk acted on: the last look before the outcome.
        if what in ("gesture", "air_swipe", "screensaver_dismissed", "face_light") and s.last is not None \
                and self._keep_frames() and len(s.frames) < MAX_FRAMES - 1:
            kept = next((f for f in s.frames if f.n == s.last.n), None)
            if kept is None:
                s.frames.append(replace(s.last, reason=what))
            elif kept.reason in ("look", "first", "facing", "reading") and what in ("gesture", "air_swipe"):
                kept.reason = what
        self._publish({**event, "type": "vision_outcome", "what": what, "device_id": self.device_id, "session": s.id})

    def person(self, person: dict[str, Any] | None, people: list[dict[str, Any]] | None = None,
               now: float | None = None) -> None:
        """Face Recognition named the person at the kiosk, or nobody, and
        everyone else in view. Each person new to the session, or back at
        the kiosk after someone else, is a ``recognized`` event."""
        self._told = (person, people)
        s = self.current
        if s is None:
            return
        now = self._clock() if now is None else now
        pid = (person or {}).get("id")
        for p in ([person] if pid else []) + [p for p in people or [] if p.get("id") and p["id"] != pid]:
            first = p["id"] not in s.people
            if first or (p["id"] == pid and pid != s._person):
                s.events.append({"type": "recognized", "t": s.t(now), "person_id": p["id"], "name": p.get("name"),
                                 "score": p.get("score"), "at_kiosk": p["id"] == pid})
                s.people[p["id"]] = p.get("name") or p["id"]
        s._person = pid

    def lost(self, kind: str) -> None:
        """A frame that got no result: ``dropped`` or ``failed``."""
        if self.current is not None:
            if kind == "dropped":
                self.current.dropped += 1
            else:
                self.current.failed += 1

    def tick(self, now: float | None = None) -> None:
        """Ends the session once someone turned away for ``AWAY_S`` or nothing was found for ``GAP_S``."""
        now = self._clock() if now is None else now
        s = self.current
        if s is None:
            return
        if s.turned_away_at is not None and now - s.turned_away_at >= AWAY_S:
            self.close("turned_away", now)
        elif now - s.last_found > GAP_S:
            self.close("idle", now)

    def snapshot(self, now: float | None = None) -> dict[str, Any] | None:
        """The session going on right now, without closing it."""
        s = self.current
        if s is None:
            return None
        now = self._clock() if now is None else now
        end_t = max(0.0, s.t(now))
        frames = list(s.frames)
        if s.last is not None and all(f.n != s.last.n for f in frames):
            frames.append(replace(s.last, reason="last"))
        record = self._record(s, end_t, sorted(frames, key=lambda f: f.n), end="live")
        record["live"] = True
        return record

    def frame_bytes(self, sid: str, n: int) -> bytes | None:
        """A kept frame's JPEG while its session is still going on."""
        s = self.current
        if s is None or s.id != sid or not self._keep_frames():
            return None
        for f in s.frames:
            if f.n == n:
                return f.jpeg
        if s.last is not None and s.last.n == n:
            return s.last.jpeg
        return None

    # ── the saved session ─────────────────────────────────────────────────

    def close(self, reason: str, now: float | None = None) -> str | None:
        s, self.current = self.current, None
        if s is None:
            return None
        if reason != "long":
            self._told = (None, None)
        now = self._clock() if now is None else now
        if reason == "idle":
            end_t = s.t(min(now, s.last_found + GAP_S))
        elif reason == "turned_away":
            end_t = s.t(min(now, (s.turned_away_at if s.turned_away_at is not None else s.last_found) + AWAY_S))
        else:
            end_t = s.t(now)
        if s.looks:
            end_t = max(end_t, s.looks[-1]["t"])
        s.events.append({"type": "end", "t": end_t, "reason": reason})
        frames = list(s.frames)
        if s.last is not None and all(f.n != s.last.n for f in frames):
            s.last.reason = "last"
            frames.append(s.last)
        record = self._record(s, end_t, sorted(frames, key=lambda f: f.n))
        self._save(record, [(f.n, f.jpeg) for f in frames])
        self._publish({"type": "vision_end", "device_id": self.device_id, "session": s.id, "reason": reason})
        return s.id

    def _record(self, s: VisionSession, end_t: float, frames: list[_Frame],
                *, end: str | None = None) -> dict[str, Any]:
        looks = list(s.looks)
        events = list(s.events)
        gc = [look_ms(lk["ms"]) for lk in looks]
        readings: dict[str, int] = {}
        for lk in looks:
            n = (lk.get("hand") or {}).get("fingers")
            if n is not None:
                readings[str(n)] = readings.get(str(n), 0) + 1
        stats = {
            "duration_s": end_t,
            "looks": len(looks),
            "face_looks": sum(1 for lk in looks if "f" in lk["want"]),
            "hand_looks": sum(1 for lk in looks if "h" in lk["want"]),
            "swipe_looks": sum(1 for lk in looks if "s" in lk["want"]),
            "faces": sum(1 for lk in looks if lk.get("face")),
            "facing": sum(1 for lk in looks if (lk.get("face") or {}).get("frontal")),
            "hands": sum(1 for lk in looks if lk.get("hand")),
            "swipes": sum(1 for lk in looks if lk.get("swipe")),
            "readings": readings,
            "dropped": s.dropped,
            "failed": s.failed,
            "ms": {
                "ground_control": _spread(gc),
                "decode": _spread([lk["ms"]["decode"] for lk in looks if "decode" in lk["ms"]]),
                "face": _spread([lk["ms"]["face"] for lk in looks if "face" in lk["ms"]]),
                "hands": _spread([lk["ms"]["hands"] for lk in looks if "hands" in lk["ms"]]),
                "swipes": _spread([lk["ms"]["swipes"] for lk in looks if "swipes" in lk["ms"]]),
                "recognize": _spread([lk["ms"]["recognize"] for lk in looks if "recognize" in lk["ms"]]),
                "encode": _spread([lk["enc"] for lk in looks if "enc" in lk]),
                "round_trip": _spread([lk["rtt"] for lk in looks if "rtt" in lk]),
            },
            "end": end or next(e["reason"] for e in reversed(events) if e["type"] == "end"),
        }
        record = {
            "id": s.id, "kind": "vision", "started": s.started,
            "device_id": s.device_id, "device_name": s.device_name,
            "model": s.model, **({"models": s.models} if s.models else {}), "on_gpu": s.on_gpu, "stats": stats,
            "events": events, "looks": looks,
            "frames": [{"n": f.n, "reason": f.reason, "t": f.t, "rotation": f.rotation, **f.boxes}
                       for f in frames],
            "summary": summary(events, stats),
        }
        if s.people:
            record["people"] = [{"id": pid, "name": name} for pid, name in s.people.items()]
        if s.continues:
            record["continues"] = s.continues
        return record


def _collapse_repeats(items: list[str]) -> list[str]:
    counts: dict[str, int] = {}
    for item in items:
        counts[item] = counts.get(item, 0) + 1
    return [f"{item} ×{n}" if n > 1 else item for item, n in counts.items()]


def summary(events: list[dict[str, Any]], stats: dict[str, Any]) -> list[str]:
    """A few words for the Sessions list: who was recognized, what the kiosk did, else what was seen."""
    names = list(dict.fromkeys(e["name"] for e in events if e["type"] == "recognized" and e.get("name")))
    out = [f"{name} recognized" for name in names]
    seen = len(out)
    for e in events:
        if e["type"] == "screensaver_dismissed":
            out.append("Screensaver dismissed")
        elif e["type"] == "screensaver_postponed" and "Screensaver postponed" not in out:
            out.append("Screensaver postponed")
        elif e["type"] == "pin_skipped":
            out.append(f"{'Lockdown' if e.get('mode') == 'lockdown' else 'Kiosk'} PIN skipped")
        elif e["type"] == "lockdown_off":
            out.append("Lockdown off")
        elif e["type"] == "lockdown_on":
            out.append("Lockdown on")
        elif e["type"] == "face_light" and "Face light on" not in out:
            out.append("Face light on")
        elif e["type"] == "gesture":
            n = e.get("fingers")
            what = f"{n} finger{'s' if n != 1 else ''}" if n is not None else "Gesture"
            out.append(f"{what} → {e['action']}" if e.get("action") else what)
        elif e["type"] == "air_swipe":
            d = e.get("direction")
            what = f"Air swipe {d}" if d else "Air swipe"
            out.append(f"{what} → {e['action']}" if e.get("action") else what)
    if len(out) > seen:
        return _collapse_repeats(out)
    for e in events:
        if e["type"] == "swipe_detected":
            d = e.get("direction")
            out.append(f"Air swipe {d}" if d else "Air swipe")
    if len(out) > seen:
        return _collapse_repeats(out)
    if stats["facing"] and not names:
        out.append("Looked at the kiosk")
    elif stats["faces"]:
        out.append("Face turned away")
    if stats["readings"]:
        top = max(stats["readings"].items(), key=lambda kv: kv[1])[0]
        out.append(f"Showed {top} finger{'s' if top != '1' else ''}")
    elif stats["hands"]:
        out.append("Hand seen")
    return out
