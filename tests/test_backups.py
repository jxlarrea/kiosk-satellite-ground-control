"""Backups: what is in them, when they are made and that a damaged database never replaces a good one."""

from __future__ import annotations

import asyncio
import dataclasses
import io
import json
import os
import sqlite3
import time
import zipfile
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from ground_control import backups as module
from ground_control.auth import TokenCheck
from ground_control.backups import KEEP_WEEKLY, BackupError, Backups
from ground_control.server import VM, build_app
from ground_control.service import GroundControl
from ground_control.sessions import SessionStore

from .kiosks import CLIENTS, approve

GOOD = {"Authorization": "Bearer good"}
NEW_YORK = ZoneInfo("America/New_York")


@pytest.fixture
async def client(aiohttp_client, cfg):
    async def ask(token):
        return token == "good"

    return await aiohttp_client(build_app(GroundControl(cfg), TokenCheck(cfg.ha_url, ask=ask), clients=CLIENTS))


@pytest.fixture
def store(tmp_path):
    store = SessionStore(tmp_path)
    for i in range(50):
        store.save({"device_name": f"Kiosk {i}", "stats": {}, "events": ["x" * 2000]})
    yield store
    store.close()


def damage(path) -> None:
    data = bytearray(path.read_bytes())
    data[4096:40960] = os.urandom(36864)
    path.write_bytes(data)


def test_a_backup_holds_the_data_without_session_files(tmp_path, store):
    for name in ("people.json", "kiosks.json", "settings.json", "settings.part", "openvino/a.blob", "voices/a/enroll/1.wav",
                 "voices/a/enroll/2.part", "faces/a/1.jpg", "profiles/accurate.json", "faceprints/light.json"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    os.utime(tmp_path / "people.json", (0, 0))  # saved before a machine without a clock battery knew the time
    b = Backups(tmp_path)
    name = b.create("manual")
    z = zipfile.ZipFile(b.path(name))
    assert z.testzip() is None
    assert sorted(z.namelist()) == ["faceprints/light.json", "faces/a/1.jpg", "kiosks.json", "people.json",
                                    "profiles/accurate.json", "sessions.db", "settings.json", "voices/a/enroll/1.wav"]
    # The sessions still in the write-ahead log are in the copy too.
    z.extract("sessions.db", tmp_path / "out")
    db = sqlite3.connect(tmp_path / "out" / "sessions.db")
    assert db.execute("SELECT COUNT(*) FROM sessions").fetchone() == (50,)
    db.close()
    assert os.listdir(b.dir) == [name]


def test_a_damaged_database_fails_the_backup_and_keeps_the_earlier_ones(tmp_path, store):
    b = Backups(tmp_path)
    good = b.create("weekly")
    store.close()
    damage(tmp_path / "sessions.db")
    with pytest.raises(BackupError, match="damaged"):
        b.create("weekly")
    assert os.listdir(b.dir) == [good]


def test_a_missing_database_is_not_backed_up_as_an_empty_one(tmp_path):
    with pytest.raises(BackupError, match="could not be copied"):
        Backups(tmp_path).create("manual")
    assert not (tmp_path / "sessions.db").exists()


def test_only_weekly_backups_are_replaced(tmp_path, store):
    b = Backups(tmp_path)
    b.dir.mkdir()
    for day in range(1, 8):
        for kind in ("weekly", "manual"):
            (b.dir / f"ground-control-{kind}-202611{day:02d}T080000Z.zip").touch()
    (b.dir / "holiday.zip").touch()
    newest = b.create("weekly")
    kept = [x["name"] for x in b.list() if x["kind"] == "weekly"]
    assert len(kept) == KEEP_WEEKLY and kept[0] == newest and "20261107" in kept[1]
    assert sum(x["kind"] == "manual" for x in b.list()) == 7
    assert (b.dir / "holiday.zip").exists()


def test_only_a_backups_own_name_opens_a_file(tmp_path):
    b = Backups(tmp_path)
    b.dir.mkdir()
    (tmp_path / "people.json").touch()
    for name in ("../people.json", "people.json", "", "ground-control-manual-20261101T080000Z.zip/../../people.json"):
        assert b.path(name) is None and not b.delete(name)
    assert (tmp_path / "people.json").exists()


def test_leftovers_of_an_interrupted_backup_are_removed(tmp_path):
    (tmp_path / "backups").mkdir()
    (tmp_path / "backups" / "ground-control-weekly-20261101T080000Z.zip.part").touch()
    (tmp_path / "backups" / "sessions.db.part-journal").touch()
    assert Backups(tmp_path).list() == [] and os.listdir(tmp_path / "backups") == []


def at(*when: int) -> float:
    return datetime(*when, tzinfo=NEW_YORK).timestamp()


def test_a_weekly_backup_is_due_once_a_week_at_the_chosen_time(tmp_path, monkeypatch):
    saved = []
    b = Backups(tmp_path, save=saved.append)
    assert not b.due(time.time()) and b.next() is None
    # Turned on on a Tuesday, for Sundays at 3:00: nothing for the Sunday before.
    monkeypatch.setattr(module.time, "time", lambda: at(2026, 12, 22, 12))
    b.set_schedule({"weekly": True, "day": 6, "time": "03:00", "timezone": "America/New_York"})
    assert not b.due(at(2026, 12, 22, 12)) and not b.due(at(2026, 12, 27, 2, 59))
    assert b.next(at(2026, 12, 22, 12)) == at(2026, 12, 27, 3)
    assert b.due(at(2026, 12, 27, 3))
    # Off at that time: made when the service is back.
    again = Backups(tmp_path, saved[-1])
    assert again.schedule == b.schedule and again.due(at(2026, 12, 29, 9))
    b._done(at(2026, 12, 27, 3, 1))
    assert not b.due(at(2026, 12, 27, 3, 2)) and b.next(at(2026, 12, 27, 3, 2)) == at(2027, 1, 3, 3)
    # Still 3:00 on the clock once daylight saving time starts, on March 14.
    assert b.next(at(2027, 3, 13, 12)) == at(2027, 3, 14, 3) and b.next(at(2027, 3, 15, 12)) == at(2027, 3, 21, 3)


def test_a_wrong_schedule_is_refused_and_a_broken_saved_one_ignored(tmp_path):
    b = Backups(tmp_path, {"weekly": "sometimes", "day": 9, "since": "x"})
    assert b.schedule["weekly"] is False
    for wrong in ({"day": 7}, {"day": True}, {"day": "1"}, {"time": "24:00"}, {"time": "3:00"}, {"time": 3}, {"weekly": 1}):
        with pytest.raises(ValueError):
            b.set_schedule(wrong)
    b.set_schedule({"timezone": "../../etc/passwd", "weekly": True})
    assert b.schedule["timezone"] is None and b.next() > time.time()


async def test_a_failed_weekly_backup_is_tried_again_later(tmp_path, monkeypatch):
    now = at(2026, 12, 22, 12)
    monkeypatch.setattr(module.time, "time", lambda: now)
    b = Backups(tmp_path, {"weekly": True, "since": 0})
    assert b.due(now)
    b.begin("weekly")
    assert not b.begin("manual")
    await b._job
    assert b.error["kind"] == "weekly" and b.running is None
    assert not b.due(now + 3600) and b.due(now + 7 * 3600)
    # It works again: the error goes away and the week is done.
    SessionStore(tmp_path).close()
    b.begin("weekly")
    await b._job
    assert b.error is None and not b.due(now + 7 * 3600)
    # Deleting that backup doesn't bring it back.
    assert b.delete(b.list()[0]["name"]) and not b.due(now + 60)


async def test_the_service_makes_a_due_backup_when_it_starts(aiohttp_client, cfg):
    (cfg.data_dir / "settings.json").write_text(json.dumps({"backup": {"weekly": True, "since": 1.0}, "keep_days": 30}))
    vm = GroundControl(cfg)
    await aiohttp_client(build_app(vm, clients=CLIENTS))
    for _ in range(100):
        if vm.backups.list():
            break
        await asyncio.sleep(0.05)
    assert [x["kind"] for x in vm.backups.list()] == ["weekly"]
    await vm.backups._job
    saved = json.loads((cfg.data_dir / "settings.json").read_text())
    assert saved["backup"]["since"] > time.time() - 60 and saved["keep_days"] == 30


async def test_backups_over_the_api(client, cfg, tmp_path):
    assert (await client.get("/api/backups")).status == 401
    assert (await client.post("/api/backups")).status == 401
    leo = await (await client.post("/api/people", json={"name": "Leo"}, headers=GOOD)).json()
    approve(client)
    client.app[VM].sessions.save({"device_name": "Kitchen", "stats": {}})

    r = await client.patch("/api/backups", json={"weekly": True, "day": 2, "time": "04:30", "timezone": "Europe/Madrid"},
                           headers=GOOD)
    got = await r.json()
    assert got["schedule"] == {"weekly": True, "day": 2, "time": "04:30", "timezone": "Europe/Madrid"} and got["next"]
    assert (await client.patch("/api/backups", json={"day": 8}, headers=GOOD)).status == 400

    r = await client.post("/api/backups", headers=GOOD)
    assert r.status == 202 and (await r.json())["running"] == "manual"
    for _ in range(100):
        got = await (await client.get("/api/backups", headers=GOOD)).json()
        if not got["running"]:
            break
        await asyncio.sleep(0.05)
    assert got["error"] is None and len(got["backups"]) == 1
    path = f"/api/backups/{got['backups'][0]['name']}"
    assert (await client.get(path)).status == 401
    r = await client.get(path, headers=GOOD)
    body = await r.read()
    assert r.headers["Content-Type"] == "application/zip" and got["backups"][0]["name"] in r.headers["Content-Disposition"]
    assert len(body) == got["backups"][0]["bytes"]

    # Unpacked into an empty data folder, everyone and everything is back.
    zipfile.ZipFile(io.BytesIO(body)).extractall(tmp_path)
    back = GroundControl(dataclasses.replace(cfg, data_dir=tmp_path))
    assert [p.id for p in back.people.all()] == [leo["id"]]
    assert back.hub.approved("k1") and [s["device_name"] for s in back.sessions.list()] == ["Kitchen"]
    assert back.backups.schedule["time"] == "04:30"
    back.close()

    assert (await client.delete(path, headers=GOOD)).status == 204
    assert (await client.delete(path, headers=GOOD)).status == 404
    assert (await client.get(path, headers=GOOD)).status == 404


# ── a damaged database at the start ───────────────────────────────────────

def add(folder, name: str) -> None:
    store = SessionStore(folder)
    store.save({"device_name": name, "stats": {}, "events": ["x" * 2000] * 20})
    store.close()


def names(folder) -> list[str]:
    store = SessionStore(folder)
    try:
        return sorted(s["device_name"] for s in store.list())
    finally:
        store.close()


def rename(b: Backups, name: str, day: str) -> str:
    new = name.replace(name.split("-")[-1], f"{day}T080000Z.zip")
    (b.dir / name).rename(b.dir / new)
    return new


def test_a_whole_or_missing_database_is_left_alone(tmp_path):
    b = Backups(tmp_path)
    b.recover()
    assert b.restored is None and not (tmp_path / "sessions.db").exists()
    add(tmp_path, "Now")
    b.create("manual")
    add(tmp_path, "Later")
    b.recover()
    assert b.restored is None and names(tmp_path) == ["Later", "Now"]


@pytest.mark.parametrize("broken", ["pages", "not a database", "cut short"])
def test_a_damaged_database_comes_back_from_the_newest_good_backup(tmp_path, broken):
    b = Backups(tmp_path)
    add(tmp_path, "First")
    rename(b, b.create("weekly"), "20261201")
    add(tmp_path, "Second")
    rename(b, b.create("manual"), "20261208")
    add(tmp_path, "Third")
    # Newer ones that can't be used: a broken zip, one without a database and one with a damaged one.
    (b.dir / "ground-control-weekly-20261215T080000Z.zip").write_bytes(b"PK broken")
    with zipfile.ZipFile(b.dir / "ground-control-weekly-20261216T080000Z.zip", "w") as z:
        z.writestr("people.json", "{}")
    with zipfile.ZipFile(b.dir / "ground-control-weekly-20261217T080000Z.zip", "w") as z:
        z.writestr("sessions.db", b"SQLite format 3\0" + os.urandom(8192))

    live = tmp_path / "sessions.db"
    if broken == "pages":
        damage(live)
    elif broken == "not a database":
        live.write_bytes(os.urandom(50000))
    else:
        live.write_bytes(live.read_bytes()[:-20000])
    (tmp_path / "sessions.db-wal").write_bytes(b"old log")
    (tmp_path / "sessions.db.damaged-20250101T000000Z").touch()
    (tmp_path / "people.json").write_text("newer than the backup")

    b = Backups(tmp_path)
    b.recover()
    assert b.restored == {"backup": module.calendar.timegm((2026, 12, 8, 8, 0, 0))}
    assert names(tmp_path) == ["First", "Second"]
    assert (tmp_path / "people.json").read_text() == "newer than the backup"
    aside = [p.name for p in tmp_path.glob("sessions.db.damaged-*") if not p.name.endswith(("-wal", "-shm"))]
    assert len(aside) == 1 and "20250101" not in aside[0]
    assert not list(tmp_path.glob("*.part*")) and len(b.list()) == 5
    # Fixed for good: the next start finds nothing wrong.
    b = Backups(tmp_path)
    b.recover()
    assert b.restored is None


def test_a_damaged_database_without_a_backup_starts_empty(tmp_path):
    add(tmp_path, "Gone")
    damage(tmp_path / "sessions.db")
    b = Backups(tmp_path)
    b.recover()
    assert b.restored == {"backup": None} and names(tmp_path) == []
    assert len(list(tmp_path.glob("sessions.db.damaged-*"))) == 1


def test_a_database_that_is_only_locked_is_not_replaced(tmp_path, monkeypatch):
    add(tmp_path, "Here")

    def locked(path):
        err = sqlite3.OperationalError("database is locked")
        err.sqlite_errorcode = sqlite3.SQLITE_BUSY
        raise err

    monkeypatch.setattr(module, "_whole", locked)
    b = Backups(tmp_path)
    b.recover()
    assert b.restored is None and names(tmp_path) == ["Here"]


async def test_the_service_starts_with_a_damaged_database(aiohttp_client, cfg):
    add(cfg.data_dir, "Kitchen")
    Backups(cfg.data_dir).create("weekly")
    damage(cfg.data_dir / "sessions.db")
    client = await aiohttp_client(build_app(GroundControl(dataclasses.replace(cfg, auth="none")), clients=CLIENTS))
    status = await (await client.get("/api/status")).json()
    assert status["sessions_restored"]["backup"] > time.time() - 60
    listed = await (await client.get("/api/sessions")).json()
    assert [s["device_name"] for s in listed["sessions"]] == ["Kitchen"]


def test_a_restart_keeps_sessions_as_long_as_the_app_says(cfg):
    (cfg.data_dir / "settings.json").write_text(json.dumps({"keep_days": 30}))
    store = SessionStore(cfg.data_dir, keep_days=30)
    old = f"{int((time.time() - 15 * 86400) * 1e6):014x}abcd"
    store.save({"id": old, "stats": {}})
    store.close()
    vm = GroundControl(cfg)  # its own keep_days is 7
    assert vm.sessions.keep_days == 30 and vm.sessions.get(old) is not None
    vm.close()


def test_files_no_session_has_are_deleted_once_expired(tmp_path):
    add(tmp_path, "Kitchen")
    old, new = (f"{int((time.time() - days * 86400) * 1e6):014x}abcd" for days in (9, 2))
    files = [f"{old}.raw.wav", f"{old}.f3.jpg", f"{new}.raw.wav", f"{new}.f3.jpg", "notes.wav"]
    for name in files:
        (tmp_path / "sessions" / name).touch()
    SessionStore(tmp_path).close()
    assert sorted(os.listdir(tmp_path / "sessions")) == sorted(files[2:])
