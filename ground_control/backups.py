"""Backups of what Ground Control keeps, made weekly or when asked.

Each backup is one zip in ``backups/`` under the data directory, laid out
like the data directory itself, so unpacking it there restores it. It holds
the people with their voices and faces, the kiosks, the settings and the
sessions database. The audio and frames of sessions are left out: they are
by far the largest part and expire after a few days.

``sessions.db`` is copied through SQLite, which gives a whole copy while
sessions are being written. Its bytes are never read directly: closing the
file in this process would drop the locks SQLite holds on it. SQLite copies a
damaged database without an error, so every copy is checked. A damaged one
fails the backup, which leaves the earlier backups in place. The database is
checked at every start too. A damaged one is set aside as
``sessions.db.damaged-<time>`` and the newest backup with a whole one takes
its place.

The weekly schedule is a day and a time in the time zone of the browser that
set it, since a container's own clock is usually on UTC. A backup missed while
the service was off is made when it starts again.
"""

from __future__ import annotations

import asyncio
import calendar
import logging
import os
import re
import shutil
import sqlite3
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_LOG = logging.getLogger(__name__)

FILES = ("people.json", "kiosks.json", "settings.json")
FOLDERS = ("voices", "profiles", "faces", "faceprints", "fleet", "kiosk_backups")
DATABASE = "sessions.db"
KEEP_WEEKLY = 4
"""Weekly backups kept. The ones made by hand stay until someone deletes them."""
CHECK_EVERY_S = 60.0
RETRY_AFTER_S = 6 * 3600.0
"""How long after a weekly backup failed to try again."""

_NAME = re.compile(r"^ground-control-(manual|weekly)-(\d{8}T\d{6})Z\.zip$")
_TIME = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


class BackupError(Exception):
    """Why a backup was not made, in words for the Backup page."""


class _Stopped(Exception):
    """The service is stopping."""


def _is_damage(err: sqlite3.Error) -> bool:
    """Whether SQLite found the file itself broken, rather than locked, missing or on a full disk."""
    return (getattr(err, "sqlite_errorcode", None) or 0) & 0xff in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB)


def _whole(path: Path) -> bool:
    """Whether a database that nothing else has open passes SQLite's check."""
    db = sqlite3.connect(path)
    try:
        return db.execute("PRAGMA integrity_check(1)").fetchall() == [("ok",)]
    except sqlite3.DatabaseError as err:
        if _is_damage(err):
            return False
        raise
    finally:
        db.close()


def _zone(name: Any) -> ZoneInfo | None:
    """None is the machine's own time zone."""
    if not isinstance(name, str) or not name:
        return None
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return None


class Backups:
    def __init__(self, data_dir: Path, schedule: Any = None,
                 save: Callable[[dict[str, Any]], None] = lambda schedule: None) -> None:
        self.data_dir = data_dir
        self.dir = data_dir / "backups"
        saved = schedule if isinstance(schedule, dict) else {}
        self.schedule: dict[str, Any] = {"weekly": False, "day": 6, "time": "03:00", "timezone": None}
        """``day`` counts from Monday, 0, to Sunday, 6."""
        try:
            self.schedule = self._checked(saved)
        except ValueError as err:
            _LOG.warning("the saved backup schedule can't be used: %s", err)
        since = saved.get("since")
        self._since = float(since) if isinstance(since, (int, float)) else 0.0
        """When the schedule was set or last ran: only times after it are due."""
        self._save = save
        self.running: str | None = None
        """The kind of the backup being made now."""
        self.error: dict[str, Any] | None = None
        """Why the last backup failed, until one succeeds."""
        self.restored: dict[str, Any] | None = None
        """Set when the sessions database was damaged at this start: when the
        backup it came back from was made, or None if there was none."""
        self._retry_at = 0.0
        self._stop = threading.Event()
        self._job: asyncio.Task[None] | None = None
        self._timer: asyncio.Task[None] | None = None
        self._clean()

    # ── the backups ───────────────────────────────────────────────────────

    def list(self) -> list[dict[str, Any]]:
        """Newest first."""
        out = []
        for path in self.dir.glob("*.zip") if self.dir.is_dir() else ():
            m = _NAME.match(path.name)
            if m is None:
                continue
            try:
                made = calendar.timegm(time.strptime(m.group(2), "%Y%m%dT%H%M%S"))
                size = path.stat().st_size
            except (ValueError, FileNotFoundError):
                continue
            out.append({"name": path.name, "kind": m.group(1), "created": made, "bytes": size})
        return sorted(out, key=lambda b: (b["created"], b["name"]), reverse=True)

    def path(self, name: str) -> Path | None:
        if _NAME.match(name) is None:
            return None
        path = self.dir / name
        return path if path.is_file() else None

    def delete(self, name: str) -> bool:
        path = self.path(name)
        if path is None:
            return False
        path.unlink(missing_ok=True)
        return True

    def create(self, kind: str) -> str:
        """Make one backup and return its name. Takes a while: never on the event loop."""
        self.dir.mkdir(parents=True, exist_ok=True)
        name = f"ground-control-{kind}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}Z.zip"
        part, copy = self.dir / f"{name}.part", self.dir / f"{DATABASE}.part"
        try:
            self._copy_database(copy)
            with part.open("wb") as f:
                # A machine without a clock battery can have files from 1970, which a zip can't date.
                with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED, strict_timestamps=False) as z:
                    z.write(copy, DATABASE)
                    for path in self._files():
                        if self._stop.is_set():
                            raise _Stopped
                        try:
                            z.write(path, path.relative_to(self.data_dir).as_posix())
                        except FileNotFoundError:
                            continue  # deleted since it was listed
                f.flush()
                os.fsync(f.fileno())
            part.replace(self.dir / name)
        except OSError as err:
            raise BackupError(f"The backup could not be written: {err.strerror or err}.") from err
        finally:
            self._clean()
        for old in [b for b in self.list() if b["kind"] == "weekly"][KEEP_WEEKLY:]:
            self.delete(old["name"])
        return name

    def _files(self) -> Iterator[Path]:
        yield from (p for f in FILES if (p := self.data_dir / f).is_file())
        for folder in FOLDERS:
            for path in sorted((self.data_dir / folder).rglob("*")):
                if path.is_file() and path.suffix not in (".part", ".tmp"):
                    yield path

    def _copy_database(self, to: Path) -> None:
        damaged = (f"The sessions database ({DATABASE}) is damaged, so no backup was made. "
                   "Your earlier backups were kept. Restart Ground Control to restore the database from the newest one.")
        source = target = None
        try:
            source = sqlite3.connect(f"{(self.data_dir / DATABASE).absolute().as_uri()}?mode=ro", uri=True, timeout=30)
            target = sqlite3.connect(to)
            source.backup(target)
            found = target.execute("PRAGMA integrity_check(1)").fetchall()
            if found != [("ok",)]:
                _LOG.error("%s failed its check: %s", DATABASE, found)
                raise BackupError(damaged)
            # One whole file, with no write-ahead log next to it.
            target.execute("PRAGMA journal_mode=DELETE")
        except sqlite3.OperationalError as err:
            # The disk is full, the file is missing or it can't be opened.
            raise BackupError(f"The sessions database could not be copied: {err}.") from err
        except sqlite3.DatabaseError as err:
            _LOG.error("%s could not be read: %s", DATABASE, err)
            raise BackupError(damaged) from err
        finally:
            for db in (target, source):
                if db is not None:
                    db.close()

    def _clean(self) -> None:
        """What an interrupted backup leaves behind."""
        for path in self.dir.glob("*.part*") if self.dir.is_dir() else ():
            path.unlink(missing_ok=True)

    # ── a damaged database ────────────────────────────────────────────────

    def recover(self) -> None:
        """Replace a damaged sessions database. Only at the start, before anything opens it."""
        live = self.data_dir / DATABASE
        try:
            if not live.is_file() or _whole(live):
                return
        except sqlite3.Error as err:
            _LOG.warning("%s could not be checked: %s", DATABASE, err)
            return
        _LOG.error("%s is damaged", DATABASE)
        copy = self.data_dir / f"{DATABASE}.part"
        try:
            source = next((b for b in self.list() if self._extract(b["name"], copy)), None)
            self._set_aside(live)
            if source is not None:
                copy.replace(live)
        finally:
            copy.unlink(missing_ok=True)
        self.restored = {"backup": source["created"] if source is not None else None}
        if source is not None:
            _LOG.warning("%s was restored from %s", DATABASE, source["name"])
        else:
            _LOG.warning("no backup has a whole %s, so it starts empty", DATABASE)

    def _extract(self, name: str, to: Path) -> bool:
        """Unpack a backup's database, if it has a whole one."""
        try:
            with zipfile.ZipFile(self.dir / name) as z, z.open(DATABASE) as packed, to.open("wb") as f:
                shutil.copyfileobj(packed, f, 1 << 20)
                f.flush()
                os.fsync(f.fileno())
            if _whole(to):
                return True
            _LOG.warning("the %s in %s is damaged too", DATABASE, name)
        except Exception as err:  # noqa: BLE001 - whatever is wrong with this one, an older one may do
            _LOG.warning("%s could not be restored from %s: %s", DATABASE, name, err)
        return False

    def _set_aside(self, live: Path) -> None:
        """Keep the damaged database, only the latest one. Its write-ahead log goes
        with it: left behind, it would be replayed into the restored database."""
        for old in self.data_dir.glob(f"{DATABASE}.damaged-*"):
            old.unlink(missing_ok=True)
        aside = f"{DATABASE}.damaged-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}Z"
        for suffix in ("-wal", "-shm", ""):
            path = live.with_name(live.name + suffix)
            if path.exists():
                path.replace(live.with_name(aside + suffix))

    # ── the schedule ──────────────────────────────────────────────────────

    def _checked(self, values: dict[str, Any]) -> dict[str, Any]:
        out = dict(self.schedule)
        if "weekly" in values:
            if not isinstance(values["weekly"], bool):
                raise ValueError("weekly must be true or false")
            out["weekly"] = values["weekly"]
        if "day" in values:
            day = values["day"]
            if not isinstance(day, int) or isinstance(day, bool) or not 0 <= day <= 6:
                raise ValueError("day must be 0 (Monday) to 6 (Sunday)")
            out["day"] = day
        if "time" in values:
            if not isinstance(values["time"], str) or _TIME.match(values["time"]) is None:
                raise ValueError("time must be like 03:00")
            out["time"] = values["time"]
        if "timezone" in values:
            zone = _zone(values["timezone"])
            out["timezone"] = zone.key if zone is not None else None
        return out

    def set_schedule(self, values: dict[str, Any]) -> None:
        checked = self._checked(values)
        if checked == self.schedule:
            return
        self.schedule = checked
        self._done(time.time())

    def _done(self, now: float) -> None:
        self._since, self._retry_at = now, 0.0
        self._save({**self.schedule, "since": now})

    def _slot(self, now: float, weeks: int = 0) -> float:
        """The last scheduled time up to ``now``, moved by ``weeks``."""
        local = datetime.fromtimestamp(now, _zone(self.schedule["timezone"]))
        hour, minute = map(int, self.schedule["time"].split(":"))
        at = local.replace(hour=hour, minute=minute, second=0, microsecond=0, fold=0)
        at -= timedelta(days=(local.weekday() - self.schedule["day"]) % 7)
        if at.timestamp() > now:
            at -= timedelta(days=7)
        return (at + timedelta(days=7 * weeks)).timestamp()

    def due(self, now: float) -> bool:
        return self.schedule["weekly"] and now >= self._retry_at and self._slot(now) > self._since

    def next(self, now: float | None = None) -> float | None:
        """When the next weekly backup is made, or None while the schedule is off."""
        return self._slot(time.time() if now is None else now, 1) if self.schedule["weekly"] else None

    # ── running ───────────────────────────────────────────────────────────

    def begin(self, kind: str) -> bool:
        """Make a backup in the background. False while another one is being made."""
        if self.running is not None or self._stop.is_set():
            return False
        self.running = kind
        self._job = asyncio.get_running_loop().create_task(self._make(kind))
        return True

    async def _make(self, kind: str) -> None:
        t0 = time.monotonic()
        try:
            # Its own thread: the service's pool is for voices and looks.
            name = await asyncio.to_thread(self.create, kind)
            if kind == "weekly":
                self._done(time.time())
            self.error = None
            _LOG.info("%s backup %s made in %.1f s", kind, name, time.monotonic() - t0)
        except _Stopped:
            _LOG.info("the %s backup was left unfinished because Ground Control is stopping", kind)
        except Exception as err:  # noqa: BLE001 - shown on the Backup page
            text = str(err) if isinstance(err, BackupError) else f"The backup failed: {err}."
            self.error = {"kind": kind, "text": text, "at": time.time()}
            if kind == "weekly":
                self._retry_at = time.time() + RETRY_AFTER_S
            _LOG.error("%s backup failed: %s", kind, text, exc_info=not isinstance(err, BackupError))
        finally:
            self.running = None

    async def _watch(self) -> None:
        while True:
            if self.due(time.time()):
                self.begin("weekly")
            await asyncio.sleep(CHECK_EVERY_S)

    def start(self) -> None:
        if self._timer is None:
            self._timer = asyncio.get_running_loop().create_task(self._watch())

    async def close(self) -> None:
        self._stop.set()
        if self._timer is not None:
            self._timer.cancel()
        if self._job is not None:
            await asyncio.wait([self._job])

    def public(self) -> dict[str, Any]:
        return {"backups": self.list(), "running": self.running, "error": self.error,
                "schedule": dict(self.schedule), "next": self.next(), "keep_weekly": KEEP_WEEKLY}
