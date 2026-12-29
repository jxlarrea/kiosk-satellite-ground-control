"""The enrollment, kiosk and events sockets, saved sessions and the import."""

from __future__ import annotations

import asyncio
import io
import json
import wave

import numpy as np
import pytest
from aiohttp import WSMsgType

from ground_control.audio import float_to_pcm16, read_wav, wav_bytes
from ground_control.auth import TokenCheck
from ground_control.enroll import DEFAULT_PASSAGE
from ground_control.server import VM, build_app
from ground_control.service import GroundControl

from .conftest import SR, chunks
from .kiosks import CLIENTS, approve, hello

GOOD = {"Authorization": "Bearer good"}


@pytest.fixture
async def client(aiohttp_client, cfg):
    async def ask(token):
        return token == "good"

    return await aiohttp_client(build_app(GroundControl(cfg), TokenCheck(cfg.ha_url, ask=ask), clients=CLIENTS))


async def next_of(ws, kind, timeout=10):
    while True:
        msg = await asyncio.wait_for(ws.receive(), timeout)
        if msg.type != WSMsgType.TEXT:
            raise AssertionError(f"socket ended before {kind}")
        data = msg.json()
        if data["type"] == kind:
            return data


async def test_guided_enrollment_saves_a_voice(client, speakers, voice):
    events = await client.ws_connect("/api/events")
    await events.send_json({"type": "listen", "token": "good"})
    await next_of(events, "kiosks")

    ws = await client.ws_connect("/api/enroll")
    await ws.send_json({"type": "start", "token": "good", "ticket": approve(client), "name": "Ana", "device_id": "k1",
                        "target_s": 15})
    ready = await next_of(ws, "ready")
    for c in chunks(voice[speakers[0]]["enroll"][:30 * SR], 4000):
        if ws.closed:
            break
        await ws.send_bytes(float_to_pcm16(c))
    saved = await next_of(ws, "saved")
    assert saved["speech_s"] >= 15
    assert (await next_of(events, "enroll_saved"))["person_id"] == ready["person_id"]
    people = await (await client.get("/api/people", headers=GOOD)).json()
    assert people["people"][0]["name"] == "Ana" and people["people"][0]["has_voice"]


async def test_the_app_gets_the_passage_the_kiosk_shows(client):
    events = await client.ws_connect("/api/events")
    await events.send_json({"type": "listen", "token": "good"})
    await next_of(events, "kiosks")
    passage = ["Enciende las luces de la cocina.", "Buenas noches."]
    ticket = approve(client)
    for name, sent, shown in (("Ana", passage, passage), ("Leo", "not a list", DEFAULT_PASSAGE),
                              ("Mia", [1, 2], DEFAULT_PASSAGE)):
        ws = await client.ws_connect("/api/enroll")
        await ws.send_json({"type": "start", "token": "good", "ticket": ticket, "name": name, "device_id": "k1",
                            "passage": sent})
        await next_of(ws, "ready")
        assert (await next_of(events, "enroll_start")).get("passage") == shown
        await ws.close()
        await next_of(events, "enroll_error")


async def test_enrollment_refuses_a_bad_token(client):
    ws = await client.ws_connect("/api/enroll")
    await ws.send_json({"type": "start", "token": "bad", "name": "Eve"})
    assert (await ws.receive()).json()["code"] == "unauthorized"


async def test_kiosk_gets_people_and_enroll_commands(client):
    kiosk = await client.ws_connect("/api/kiosk")
    await hello(kiosk, name="Kitchen", enroll=True)
    await next_of(kiosk, "pending")
    assert (await client.post("/api/kiosks/k1/access", json={"access": "approved"}, headers=GOOD)).status == 200
    await next_of(kiosk, "ticket")
    first = await next_of(kiosk, "people")
    assert first["people"] == [] and first["app_path"] is None
    r = await client.post("/api/people", json={"name": "Leo"}, headers=GOOD)
    leo = await r.json()
    pushed = await next_of(kiosk, "people")
    assert [p["name"] for p in pushed["people"]] == ["Leo"]
    kiosks = await (await client.get("/api/kiosks", headers=GOOD)).json()
    k = kiosks["kiosks"][0]
    assert k["connected"] and k["name"] == "Kitchen" and k["enroll"]
    r = await client.post("/api/kiosks/k1/enroll", json={"person_id": leo["id"]}, headers=GOOD)
    assert r.status == 200
    cmd = await next_of(kiosk, "enroll")
    assert cmd["person_id"] == leo["id"] and cmd["name"] == "Leo" and cmd["color"] == leo["color"]
    # A face capture stopped from the app.
    assert (await client.post("/api/kiosks/k1/enroll_stop", headers=GOOD)).status == 200
    await next_of(kiosk, "enroll_face_stop")
    assert (await client.post("/api/kiosks/nope/enroll_stop", headers=GOOD)).status == 409

    # A kiosk that can't start says why, and the web UI hears it.
    events = await client.ws_connect("/api/events")
    await events.send_json({"type": "listen", "token": "good"})
    await next_of(events, "kiosks")
    await kiosk.send_json({"type": "enroll_error", "person_id": leo["id"], "code": "busy", "message": "In a voice turn"})
    err = await next_of(events, "enroll_error")
    assert err["person_id"] == leo["id"] and err["code"] == "busy" and err["device_id"] == "k1"

    # Allow enrollment here turned off: no more enrollments there.
    await kiosk.send_json({"type": "settings", "enroll": False})
    assert (await next_of(events, "kiosk"))["enroll"] is False
    assert (await client.post("/api/kiosks/k1/enroll", json={"person_id": leo["id"]},
                              headers=GOOD)).status == 409
    assert (await client.post("/api/kiosks/nope/enroll", json={"person_id": leo["id"]},
                              headers=GOOD)).status == 409


async def test_a_session_is_saved_with_its_audio(client, speakers, voice):
    r = await client.post("/api/people", json={"name": "Ana"}, headers=GOOD)
    ana = await r.json()
    await client.post(f"/api/people/{ana['id']}/enroll", data=wav_bytes(voice[speakers[0]]["enroll"]), headers=GOOD)
    leo = await (await client.post("/api/people", json={"name": "Leo"}, headers=GOOD)).json()

    ws = await client.ws_connect("/api/session")
    await ws.send_json({"type": "start", "token": "good", "ticket": approve(client), "device_id": "k1",
                        "device_name": "Kitchen"})
    await next_of(ws, "ready")
    audio = np.concatenate([voice[speakers[0]]["test"][:4 * SR], voice[speakers[2]]["test"][:4 * SR]])
    for c in chunks(audio):
        await ws.send_bytes(float_to_pcm16(c))
    await ws.send_json({"type": "end"})
    await next_of(ws, "stats")
    await asyncio.sleep(0.3)

    listed = (await (await client.get("/api/sessions", headers=GOOD)).json())["sessions"]
    assert len(listed) == 1 and listed[0]["device_name"] == "Kitchen" and listed[0]["end"] == "other_voice"
    sid = listed[0]["id"]
    record = await (await client.get(f"/api/sessions/{sid}", headers=GOOD)).json()
    assert any(t["kind"] == "check" and t["low"] for t in record["timeline"])
    assert record["stats"]["speaker"]["name"] == "Ana"
    clean = await (await client.get(f"/api/sessions/{sid}/audio/clean", headers=GOOD)).read()
    with wave.open(io.BytesIO(clean)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    cut = next(e for e in record["events"] if e["type"] == "other_voice")["cut"]
    assert np.all(x[int(cut * SR) + 1:] == 0)

    r = await client.post(f"/api/sessions/{sid}/enroll", json={"person_id": leo["id"]}, headers=GOOD)
    assert r.status == 200 and (await r.json())["has_voice"]
    assert (await client.delete(f"/api/sessions/{sid}", headers=GOOD)).status == 204


async def test_enrollment_records_the_kiosk_and_can_be_deleted(client, speakers, voice):
    kiosk = await client.ws_connect("/api/kiosk")
    await hello(kiosk, name="Kitchen", model="Echo Show 8 (2nd gen)")
    await next_of(kiosk, "pending")
    await client.post("/api/kiosks/k1/access", json={"access": "approved"}, headers=GOOD)
    ticket = (await next_of(kiosk, "ticket"))["ticket"]
    await next_of(kiosk, "people")
    ws = await client.ws_connect("/api/enroll")
    await ws.send_json({"type": "start", "token": "good", "ticket": ticket, "name": "Ana", "device_id": "k1",
                        "target_s": 12})
    ready = await next_of(ws, "ready")
    for c in chunks(voice[speakers[0]]["enroll"][:25 * SR], 4000):
        if ws.closed:
            break
        await ws.send_bytes(float_to_pcm16(c))
    await next_of(ws, "saved")
    r = await client.post(f"/api/people/{ready['person_id']}/enroll?device_name=Phone",
                          data=wav_bytes(voice[speakers[0]]["enroll"][25 * SR:40 * SR]), headers=GOOD)
    ana = await r.json()
    assert ana["models"] == ["Echo Show 8 (2nd gen)"]
    by_place = {e["device_name"]: e for e in ana["enrollments"]}
    assert by_place["Kitchen"]["model"] == "Echo Show 8 (2nd gen)" and by_place["Kitchen"]["device_id"] == "k1"
    assert "Phone" in by_place
    r = await client.delete(f"/api/people/{ana['id']}/enrollments/{by_place['Kitchen']['id']}", headers=GOOD)
    after = await r.json()
    assert after["models"] == [] and [e["device_name"] for e in after["enrollments"]] == ["Phone"]
    vm = client.app[VM]
    assert (await vm.run(vm.identify, voice[speakers[0]]["test"]))["name"] == "Ana"
    assert (await client.delete(f"/api/people/{ana['id']}/enrollments/123", headers=GOOD)).status == 404


async def test_follow_sends_only_the_users_speech(client, speakers, voice):
    import base64

    r = await client.post("/api/people", json={"name": "Ana"}, headers=GOOD)
    ana = await r.json()
    await client.post(f"/api/people/{ana['id']}/enroll", data=wav_bytes(voice[speakers[0]]["enroll"]), headers=GOOD)
    user, tv = voice[speakers[0]]["test"], voice[speakers[2]]["test"]
    anchor = voice[speakers[0]]["enroll"][-int(1.2 * SR):]
    ws = await client.ws_connect("/api/session")
    await ws.send_json({"type": "start", "token": "good", "ticket": approve(client), "device_id": "k1", "mode": "follow", "assistant": "assist",
                        "anchor": base64.b64encode(float_to_pcm16(anchor)).decode()})
    await next_of(ws, "ready")
    audio = np.concatenate([tv[:2 * SR], user[:3 * SR], tv[2 * SR:4 * SR], np.zeros(SR, dtype=np.float32)])
    for c in chunks(audio):
        await ws.send_bytes(float_to_pcm16(c))
    got: list[str] = []
    stream = bytearray()
    received = 0
    while "turn_end" not in got:
        msg = await asyncio.wait_for(ws.receive(), 10)
        if msg.type == WSMsgType.BINARY:
            assert "turn_start" in got, "audio before the turn started"
            stream.extend(msg.data)
            received += len(msg.data) // 2
        elif msg.type == WSMsgType.TEXT:
            got.append(msg.json()["type"])
            if got[-1] == "keepalive":
                stream.extend(bytes(msg.json()["ms"] * 32))
        else:
            raise AssertionError("socket ended before turn_end")
    assert "speaker" in got
    # The TV before the user sends no audio, but keeps the stream open (#4).
    assert got.index("keepalive") < got.index("turn_start")
    # The user's 3 s, give or take the edges: not the 4 s of TV around it.
    assert 2.4 * SR <= received <= 3.8 * SR
    await ws.send_json({"type": "end"})
    stats = await next_of(ws, "stats")
    assert stats["turns"] == 1
    await asyncio.sleep(0.3)
    sessions = (await (await client.get("/api/sessions", headers=GOOD)).json())["sessions"]
    assert sessions[0]["mode"] == "follow"
    sid = sessions[0]["id"]
    saved = client.app[VM].sessions.get(sid)
    assert saved["sent_samples"] == len(stream) // 2
    assert saved["sent_padding"][0] == [0, 320]
    assert saved["sent_padding"][-1][1] == 4800
    response = await client.get(f"/api/sessions/{sid}/audio/clean", headers=GOOD)
    with wave.open(io.BytesIO(await response.read()), "rb") as w:
        assert w.readframes(w.getnframes()) == stream


async def test_a_session_keeps_what_the_kiosk_said_about_the_wake_word(client, speakers, voice, monkeypatch):
    """The wake word, what heard it, the assistant and Talk right after the
    wake word are kept with the session. The end of the wake word is left
    out of what goes to the assistant."""
    import base64

    from ground_control.aligner import WakeWordEnd

    vm = client.app[VM]
    asked = []

    class Finds:
        def find(self, anchor, head, phrase, language):
            asked.append((phrase, language, len(head)))
            return WakeWordEnd(samples=int(0.3 * SR), fit=-0.6, rule="next sound", phonemes="ɐlɛksə", ms=4)

    monkeypatch.setattr(vm, "aligner", lambda: Finds())
    user = voice[speakers[0]]["test"]
    probs = vm.vad.stream().feed(user)
    user = user[next(i for i, p in enumerate(probs) if p >= 0.5) * 512:]
    anchor = voice[speakers[0]]["enroll"][-int(1.2 * SR):]
    ws = await client.ws_connect("/api/session")
    await ws.send_json({"type": "start", "token": "good", "ticket": approve(client), "device_id": "k1", "mode": "follow",
                        "anchor": base64.b64encode(float_to_pcm16(anchor)).decode(),
                        "wake_word": "Alexa", "wake_word_engine": "vsWakeWord", "wake_word_model": "alexa",
                        "seamless": True, "assistant": "assist", "language": "fr", "unknown": "ignored"})
    sid = (await next_of(ws, "ready"))["session"]
    for c in chunks(np.concatenate([user[:3 * SR], np.zeros(2 * SR, dtype=np.float32)])):
        await ws.send_bytes(float_to_pcm16(c))
    await ws.send_json({"type": "end"})
    stats = None
    while stats is None:
        msg = await asyncio.wait_for(ws.receive(), 10)
        assert msg.type in (WSMsgType.BINARY, WSMsgType.TEXT), "socket ended before stats"
        if msg.type == WSMsgType.TEXT and msg.json()["type"] == "stats":
            stats = msg.json()
    assert stats["wake_word_s"] == 0.3 and stats["turns"] == 1
    assert asked == [("Alexa", "fr", int(0.8 * SR))]
    await asyncio.sleep(0.3)
    record = await (await client.get(f"/api/sessions/{sid}", headers=GOOD)).json()
    assert record["wake"] == {"wake_word": "Alexa", "wake_word_engine": "vsWakeWord", "wake_word_model": "alexa",
                              "seamless": True, "assistant": "assist", "language": "fr"}
    assert record["released"][0][0] == 0.3 and record["lead_in_s"] == 0.5
    assert [t for t in record["timeline"] if t["kind"] == "wake_word"][0]["found"] is True
    # The sent audio starts with the silence put in front of the command.
    r = await client.get(f"/api/sessions/{sid}/audio/clean", headers=GOOD)
    with wave.open(io.BytesIO(await r.read())) as w:
        sent = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    assert not sent[: int(0.5 * SR)].any() and sent[int(0.5 * SR) + 400: int(0.5 * SR) + 2000].any()


async def test_a_kiosk_turns_the_wake_word_aligner_on_and_off_for_itself(client, speakers, voice, monkeypatch):
    import base64

    vm = client.app[VM]
    made = []
    real = vm.new_follow

    def new_follow(*args, **kw):
        made.append(args[8] if len(args) > 8 else kw)
        return real(*args, **kw)

    monkeypatch.setattr(vm, "new_follow", new_follow)
    anchor = base64.b64encode(float_to_pcm16(voice[speakers[0]]["test"][: int(1.2 * SR)])).decode()
    for extra in ({}, {"wake_word_aligner": False}):
        ws = await client.ws_connect("/api/session")
        await ws.send_json({"type": "start", "token": "good", "ticket": approve(client), "device_id": "k1",
                            "mode": "follow", "anchor": anchor, "wake_word": "Alexa", **extra})
        await next_of(ws, "ready")
        await ws.send_json({"type": "end"})
        await ws.close()
    # On for a kiosk that doesn't say, then as it says.
    assert made == [True, False]


async def test_a_kiosk_that_still_has_the_wake_word_verifier_gets_its_sessions(client, speakers, voice):
    """Kiosk Satellite 2026.12.14 and 2026.12.15 have Wake Word Verifier
    settings. Ground Control no longer has one: it doesn't say it does, so
    such a kiosk never waits for a check, and what the kiosk says about it in
    its settings and its sessions is left alone."""
    import base64

    kiosk = await client.ws_connect("/api/kiosk")
    await hello(kiosk, name="Kitchen", enroll=True)
    await next_of(kiosk, "pending")
    assert (await client.post("/api/kiosks/k1/access", json={"access": "approved"}, headers=GOOD)).status == 200
    await next_of(kiosk, "ticket")
    said = await next_of(kiosk, "people")
    # Without these the kiosk asks for no check before a session.
    assert "wake_word_verify" not in said and "wake_word_verifier" not in said
    await kiosk.send_json({"type": "settings", "enroll": True, "features": {
        "voice_match": True, "trimming": True, "wake_word_verifier": True, "verifier_trusts_enrolled": False,
        "verifier_strictness": 4, "verifier_waits": True, "wake_word_aligner": True}})
    # A check it asks for anyway gets no answer and breaks nothing.
    await kiosk.send_json({"type": "verify", "id": "v1", "clip": "", "tail_ms": 300, "wake_word": "Alexa"})
    await asyncio.sleep(0.2)
    kept = (await (await client.get("/api/kiosks", headers=GOOD)).json())["kiosks"][0]
    assert kept["features"] == {"voice_match": True, "trimming": True, "wake_word_aligner": True}
    assert "trust_enrolled" not in kept
    status = await (await client.get("/api/status", headers=GOOD)).json()
    assert "verifier" not in status

    # The TV's voice as the wake word: the session goes on and ends as any other.
    tv = voice[speakers[2]]["test"]
    ws = await client.ws_connect("/api/session")
    await ws.send_json({"type": "start", "token": "good", "ticket": approve(client), "device_id": "k1", "mode": "follow",
                        "anchor": base64.b64encode(float_to_pcm16(tv[: int(1.2 * SR)])).decode(),
                        "wake_word": "Alexa", "wake_word_engine": "pryon", "language": "en", "interaction": "wake_word",
                        "wake_word_verifier": True, "verifier_trusts_enrolled": False, "verifier_strictness": 4,
                        "wake_verified": "v1"})
    await next_of(ws, "ready")
    for c in chunks(tv[int(1.2 * SR): int(3.2 * SR)]):
        await ws.send_bytes(float_to_pcm16(c))
    await ws.send_json({"type": "end"})
    stats = None
    while stats is None:
        msg = await asyncio.wait_for(ws.receive(), 10)
        assert msg.type in (WSMsgType.BINARY, WSMsgType.TEXT), "socket ended before stats"
        if msg.type == WSMsgType.TEXT:
            assert msg.json()["type"] != "rejected"
            stats = msg.json() if msg.json()["type"] == "stats" else None
    assert stats["end"] != "false_positive" and "wake_word_said" not in stats and not stats["rejected"]
    await asyncio.sleep(0.3)
    sid = (await (await client.get("/api/sessions", headers=GOOD)).json())["sessions"][0]["id"]
    record = client.app[VM].sessions.get(sid)
    assert not [p for p in record["timeline"] if p["kind"] == "wake_check"]
    assert not [e for e in record["events"] if e.get("reason") == "wake_word"]
    await ws.close()
    await kiosk.close()


def test_sessions_an_earlier_wake_word_verifier_stopped_still_list_as_rejected(cfg):
    """Ground Control 2026.12.4 to 2026.12.7 saved the sessions its Wake Word
    Verifier stopped as false positives. They stay under Rejected."""
    from ground_control.sessions import SessionStore

    store = SessionStore(cfg.data_dir)
    old = store.save({"mode": "follow", "device_id": "k1", "started": __import__("time").time(), "timeline": [
        {"t": 0.0, "kind": "wake_check", "said": False, "gap": -1.9, "needs": -1.0}],
        "events": [{"type": "rejected", "t": 0.3, "score": None, "reason": "wake_word"}],
        "stats": {"type": "stats", "mode": "follow", "end": "false_positive", "rejected": True}})
    assert [s["id"] for s in store.list(show="rej")] == [old] and store.list(show="cut") == []
    assert store.get(old)["stats"]["end"] == "false_positive"


async def test_the_wake_word_plays_up_to_its_end_when_the_command_started_in_its_recording(client):
    """An engine that starts the audio when it fires leaves the start of a
    command said in one breath in the wake word's recording. That start goes
    in front of the command, so the recording plays up to where the wake word
    ended. The file stays as the kiosk sent it."""
    store = client.app[VM].sessions
    clip = np.linspace(-0.5, 0.5, 2 * 16000, dtype=np.float32)
    raw = np.zeros(16000, dtype=np.float32)
    cut = store.save({"mode": "follow", "events": [], "timeline": [
        {"t": 0.0, "kind": "wake_word", "found": True, "rule": "next sound", "from_clip_s": 0.3, "clip_end_s": 1.3}]},
        raw=raw, wake=clip)
    whole = store.save({"mode": "follow", "events": [], "timeline": [
        {"t": 0.2, "kind": "wake_word", "found": True, "rule": "next sound"}]}, raw=raw, wake=clip)
    played = read_wav(await (await client.get(f"/api/sessions/{cut}/audio/wake", headers=GOOD)).read())
    assert len(played) == int(1.3 * 16000) and np.allclose(played, clip[:len(played)], atol=1e-4)
    assert len(read_wav(store.audio_path(cut, "wake"))) == len(clip)
    assert len(read_wav(await (await client.get(f"/api/sessions/{whole}/audio/wake", headers=GOOD)).read())) == len(clip)


async def test_an_older_kiosk_says_nothing_about_the_wake_word(client):
    from ground_control.server import wake_details

    assert wake_details({"type": "start", "mode": "follow"}) == {}
    assert wake_details({"wake_word": "  Okay   Nabu ", "seamless": "yes", "assistant": "other", "language": 7,
                         "wake_word_engine": "x" * 200}) == {"wake_word": "Okay Nabu", "wake_word_engine": "x" * 80}
    assert wake_details({"seamless": False, "assistant": "realtime"}) == {"seamless": False, "assistant": "realtime"}
    # How the turn started: one of four, anything else is left out.
    assert wake_details({"interaction": "question"}) == {"interaction": "question"}
    assert wake_details({"interaction": "start_conversation"}) == {"interaction": "start_conversation"}
    assert wake_details({"interaction": "shouted"}) == {}


async def test_a_short_reply_to_a_question_is_taken_and_one_started_by_hand_is_not(client, speakers, voice):
    """The kiosk says how each turn started (#20). On a kiosk that answers
    chosen people, a short reply to a question from Home Assistant goes on.
    The same words in a turn started by hand don't."""
    r = await client.post("/api/people", json={"name": "Ana"}, headers=GOOD)
    ana = await r.json()
    await client.post(f"/api/people/{ana['id']}/enroll", data=wav_bytes(voice[speakers[0]]["enroll"]), headers=GOOD)
    # The recognition threshold out of reach, as for a real "yes" from across
    # a room: this clean recording would be recognized by name in any turn.
    r = await client.patch("/api/settings", json={"threshold": 0.95}, headers=GOOD)
    assert r.status == 200
    user = voice[speakers[0]]["test"]
    probs = client.app[VM].vad.stream().feed(user)
    first = next(i for i, p in enumerate(probs) if p >= 0.5) * 512
    quiet = np.zeros(SR // 2, dtype=np.float32)
    audio = np.concatenate([quiet, user[first:first + int(0.7 * SR)], np.zeros(2 * SR, dtype=np.float32)])
    ended = {}
    for interaction in ("question", "manual"):
        ws = await client.ws_connect("/api/session")
        await ws.send_json({"type": "start", "token": "good", "ticket": approve(client), "device_id": "k1",
                            "mode": "follow", "policy": "people", "people": [ana["id"]],
                            "assistant": "assist", "interaction": interaction})
        sid = (await next_of(ws, "ready"))["session"]
        for c in chunks(audio):
            await ws.send_bytes(float_to_pcm16(c))
        if interaction == "question":
            # The kiosk learns which kind of question it was from what Home
            # Assistant does with the reply, and says so before the end.
            await ws.send_json({"type": "interaction", "interaction": "ask_question"})
            await ws.send_json({"type": "interaction", "interaction": "shouted"})
        await ws.send_json({"type": "end"})
        stats = None
        while stats is None:
            msg = await asyncio.wait_for(ws.receive(), 10)
            assert msg.type in (WSMsgType.BINARY, WSMsgType.TEXT), "socket ended before stats"
            if msg.type == WSMsgType.TEXT and msg.json()["type"] == "stats":
                stats = msg.json()
        ended[interaction] = stats
        await asyncio.sleep(0.3)
        record = await (await client.get(f"/api/sessions/{sid}", headers=GOOD)).json()
        assert record["wake"]["interaction"] == ("ask_question" if interaction == "question" else interaction)
    assert not ended["question"]["rejected"] and ended["question"]["speaker"]["by"] == "answer"
    assert ended["manual"]["rejected"]


async def test_a_follow_up_is_saved_in_the_same_session(client, speakers, voice):
    import base64

    r = await client.post("/api/people", json={"name": "Ana"}, headers=GOOD)
    ana = await r.json()
    await client.post(f"/api/people/{ana['id']}/enroll", data=wav_bytes(voice[speakers[0]]["enroll"]), headers=GOOD)
    user = voice[speakers[0]]["test"]
    anchor = voice[speakers[0]]["enroll"][-int(1.2 * SR):]

    tickets = {"k1": approve(client), "k2": approve(client, "k2", "Hallway")}

    async def turn(device_id="k1", **start):
        ws = await client.ws_connect("/api/session")
        await ws.send_json({"type": "start", "token": "good", "ticket": tickets[device_id], "device_id": device_id,
                            "mode": "follow"} | start)
        sid = (await next_of(ws, "ready"))["session"]
        for c in chunks(np.concatenate([user[:2 * SR], np.zeros(SR, dtype=np.float32)])):
            await ws.send_bytes(float_to_pcm16(c))
        await ws.send_json({"type": "end"})
        while True:
            # Follow mode sends the user's speech back as binary frames.
            msg = await asyncio.wait_for(ws.receive(), 10)
            if msg.type == WSMsgType.TEXT and msg.json()["type"] == "stats":
                break
            assert msg.type in (WSMsgType.TEXT, WSMsgType.BINARY), "socket ended before stats"
        await asyncio.sleep(0.3)
        return sid

    first = await turn(anchor=base64.b64encode(float_to_pcm16(anchor)).decode())
    again = await turn(continues=first, speaker=ana["id"])
    assert again == first
    sessions = (await (await client.get("/api/sessions", headers=GOOD)).json())["sessions"]
    assert [s["id"] for s in sessions] == [first]
    record = await (await client.get(f"/api/sessions/{first}", headers=GOOD)).json()
    assert record["stats"]["turns"] == 2 and len(record["followups"]) == 1
    assert record["wake_s"] == 1.2
    assert (await client.get(f"/api/sessions/{first}/audio/wake", headers=GOOD)).status == 200
    # Another kiosk can't join it.
    other = await turn(continues=first, device_id="k2")
    assert other != first


async def test_a_session_downloads_as_one_zip(client, speakers, voice):
    import io
    import json
    import zipfile

    ws = await client.ws_connect("/api/session")
    await ws.send_json({"type": "start", "token": "good", "ticket": approve(client), "device_id": "k1",
                        "device_name": "Kitchen"})
    await next_of(ws, "ready")
    for c in chunks(voice[speakers[0]]["test"][:3 * SR]):
        await ws.send_bytes(float_to_pcm16(c))
    await ws.send_json({"type": "end"})
    await next_of(ws, "stats")
    await asyncio.sleep(0.3)
    sid = (await (await client.get("/api/sessions", headers=GOOD)).json())["sessions"][0]["id"]
    r = await client.get(f"/api/sessions/{sid}/download", headers=GOOD)
    assert r.status == 200 and r.headers["Content-Type"] == "application/zip"
    assert r.headers["Content-Disposition"] == f'attachment; filename="ground-control-session-{sid}.zip"'
    z = zipfile.ZipFile(io.BytesIO(await r.read()))
    assert "session.json" in z.namelist() and "as-heard.wav" in z.namelist()
    assert json.loads(z.read("session.json"))["id"] == sid
    text = z.read("ground-control.txt").decode()
    assert text.startswith("Kiosk Satellite Ground Control ") and f"Session {sid}" in text and "Kitchen" in text
    assert (await client.get("/api/sessions/nope/download", headers=GOOD)).status == 404


async def test_a_kiosk_answering_people_ground_control_doesnt_have_is_logged_once(client, caplog):
    """As after moving to another Ground Control: every command would be rejected without a word why."""
    from ground_control.server import _session_text

    approve(client)
    ana = client.app[VM].people.add("Ana")
    kiosk = await client.ws_connect("/api/kiosk")
    with caplog.at_level("WARNING", logger="ground_control.server"):
        await hello(kiosk, name="Kitchen", features={"policy": "people", "people": ["gone"]})
        await next_of(kiosk, "people")
        await kiosk.send_json({"type": "settings", "features": {"policy": "people", "people": ["gone"]}})
        await kiosk.send_json({"type": "settings", "features": {"policy": "people", "people": [ana.id]}})
        await kiosk.send_json({"type": "settings", "features": {"policy": "people", "people": [ana.id, "gone"]}})
        await asyncio.sleep(0.3)
    warned = [r.getMessage() for r in caplog.records if "doesn't have" in r.getMessage()]
    assert warned == [
        "kiosk Kitchen answers 1 person Ground Control doesn't have, so it answers nobody: choose them again in "
        "Kiosk Satellite, under Voice Satellite > Ground Control Voice Match > People",
        "kiosk Kitchen answers 1 person Ground Control doesn't have: choose them again in "
        "Kiosk Satellite, under Voice Satellite > Ground Control Voice Match > People",
    ]
    await kiosk.close()
    assert _session_text({"rejected": True, "speaker": {"name": "Ana"}}, []).startswith(
        "rejected Ana, not one of the people this kiosk answers")


def test_what_a_kiosk_signals_is_kept_plain():
    from ground_control.server import end_reason, kiosk_facts, kiosk_signal

    # A name, the time Ground Control heard it at, and plain fields as they come.
    assert kiosk_signal({"type": "signal", "name": "answer_end", "reason": "interrupted", "heard_ms": 1240,
                         "loud": True, "level": 0.12345}, 3.21) == {
        "t": 3.21, "name": "answer_end", "reason": "interrupted", "heard_ms": 1240, "loud": True, "level": 0.123}
    # A signal this version has never heard of is kept the same way.
    assert kiosk_signal({"name": "door_opened", "which": "  the  front one "}, 0) == {
        "t": 0, "name": "door_opened", "which": "the front one"}
    # The time is Ground Control's. A kiosk that learned of it late says how long ago it was.
    assert kiosk_signal({"name": "answer_start", "t": 99, "ago_ms": 500}, 2.0) == {"t": 1.5, "name": "answer_start"}
    assert kiosk_signal({"name": "answer_start", "ago_ms": 5000}, 2.0)["t"] == 0
    # Anything that isn't a true or false, a number or a text is left out, and so is a field with an odd name.
    assert kiosk_signal({"name": "x", "list": [1], "map": {"a": 1}, "none": None, "Bad Name": 1, "nan": float("nan"),
                         "text": "y" * 900}, 1) == {"t": 1, "name": "x", "text": "y" * 500}
    assert len(kiosk_signal({"name": "x"} | {f"f{i}": i for i in range(40)}, 1)) == 2 + 12
    for bad in ({}, {"name": 7}, {"name": ""}, {"name": "Answer Start"}, {"name": "x" * 41}):
        assert kiosk_signal(bad, 1) is None

    assert kiosk_facts({"kiosk": {"echo_cancellation": "software", "volume": 60, "talk_over": True, "junk": [1]}}) == {
        "echo_cancellation": "software", "volume": 60, "talk_over": True}
    assert kiosk_facts({}) == {} and kiosk_facts({"kiosk": "loud"}) == {}

    assert end_reason({"type": "end", "reason": "silence"}) == "silence"
    assert end_reason({"type": "end"}) is None and end_reason({"reason": "It just ended"}) is None


async def test_a_session_keeps_what_the_kiosk_signals(client, speakers, voice):
    """What happened at the kiosk during a session is kept with it, at the
    place in the audio where the kiosk said it. Nothing else changes."""
    user = voice[speakers[0]]["test"]

    async def run(signals: bool, text: str = "what time is it") -> dict:
        ws = await client.ws_connect("/api/session")
        start = {"type": "start", "token": "good", "ticket": approve(client), "device_id": "k1", "mode": "follow"}
        if signals:
            start["kiosk"] = {"echo_cancellation": "software", "volume": 60}
        await ws.send_json(start)
        sid = (await next_of(ws, "ready"))["session"]
        if signals:
            await ws.send_json({"type": "signal", "name": "response_start"})
            await ws.send_json({"type": "signal", "name": "transcript", "text": text})
        for i, c in enumerate(chunks(np.concatenate([user[:2 * SR], np.zeros(2 * SR, dtype=np.float32)]))):
            if signals and i == 25:  # 2.0 s in
                await ws.send_json({"type": "signal", "name": "answer_start"})
            if signals and i == 40:  # 3.2 s in
                await ws.send_json({"type": "signal", "name": "answer_end", "reason": "interrupted", "heard_ms": 900})
                await ws.send_json({"type": "signal", "name": "Not A Name"})
                await ws.send_json({"type": "something_new", "name": "ignored"})
            await ws.send_bytes(float_to_pcm16(c))
        await ws.send_json({"type": "end"} | ({"reason": "silence"} if signals else {}))
        while True:
            msg = await asyncio.wait_for(ws.receive(), 10)
            if msg.type == WSMsgType.TEXT and msg.json()["type"] == "stats":
                break
            assert msg.type in (WSMsgType.TEXT, WSMsgType.BINARY), "socket ended before stats"
        await asyncio.sleep(0.3)
        return await (await client.get(f"/api/sessions/{sid}", headers=GOOD)).json()

    plain, told = await run(False), await run(True)
    assert told["signals"] == [{"t": 0.0, "name": "response_start"},
                               {"t": 0.0, "name": "transcript", "text": "what time is it"}, {"t": 2.0, "name": "answer_start"},
                               {"t": 3.2, "name": "answer_end", "reason": "interrupted", "heard_ms": 900}]
    assert told["kiosk"] == {"echo_cancellation": "software", "volume": 60}
    assert told["ended_by"] == "silence"
    # A kiosk that says none of it, as an older Kiosk Satellite: a session as before.
    assert not {"signals", "kiosk", "ended_by"} & set(plain)
    # These signals come after the only turn, so what was heard and sent is the same.
    assert told["released"] == plain["released"]
    assert [e["type"] for e in told["events"]] == [e["type"] for e in plain["events"]]
    # With audio keeping off, what was said is not kept in words either.
    client.app[VM].sessions.keep_audio = False
    try:
        quiet = await run(True)
    finally:
        client.app[VM].sessions.keep_audio = True
    assert [x["name"] for x in quiet["signals"]] == ["response_start", "answer_start", "answer_end"]


async def test_a_follow_ups_signals_move_with_its_audio(client, speakers, voice):
    user = voice[speakers[0]]["test"]
    ticket = approve(client)

    async def turn(reason: str, **start) -> str:
        ws = await client.ws_connect("/api/session")
        await ws.send_json({"type": "start", "token": "good", "ticket": ticket, "device_id": "k1", "mode": "follow",
                            "kiosk": {"volume": 40 if start else 70}} | start)
        sid = (await next_of(ws, "ready"))["session"]
        for i, c in enumerate(chunks(np.concatenate([user[:2 * SR], np.zeros(SR, dtype=np.float32)]))):
            if i == 10:  # 0.8 s in
                await ws.send_json({"type": "signal", "name": "answer_start"})
            await ws.send_bytes(float_to_pcm16(c))
        await ws.send_json({"type": "end", "reason": reason})
        while True:
            msg = await asyncio.wait_for(ws.receive(), 10)
            if msg.type == WSMsgType.TEXT and msg.json()["type"] == "stats":
                break
            assert msg.type in (WSMsgType.TEXT, WSMsgType.BINARY), "socket ended before stats"
        await asyncio.sleep(0.3)
        return sid

    first = await turn("done")
    assert await turn("silence", continues=first) == first
    record = await (await client.get(f"/api/sessions/{first}", headers=GOOD)).json()
    offset = record["followups"][0]
    assert [s["t"] for s in record["signals"]] == [0.8, round(0.8 + offset, 3)]
    # The conversation ended as its last turn did, and the kiosk is as it said first.
    assert record["ended_by"] == "silence" and record["kiosk"] == {"volume": 70}


async def test_continuing_followup_receives_wake_primer_and_prior_audio(client, speakers, voice, monkeypatch):
    import base64

    from .test_isolator import Heard

    vm = client.app[VM]
    ana = vm.people.add("Ana")
    vm.people.enroll(ana.id, voice[speakers[0]]["enroll"], vm.enroll_models())
    iso = Heard()
    monkeypatch.setattr(vm, "isolator", lambda: iso)
    vm.sessions.keep_audio = False

    user = voice[speakers[0]]["test"]
    anchor = voice[speakers[0]]["enroll"][:2 * SR]
    ticket = approve(client)

    try:
        ws1 = await client.ws_connect("/api/session")
        await ws1.send_json({
            "type": "start", "token": "good", "ticket": ticket, "device_id": "k1", "mode": "follow",
            "anchor": base64.b64encode(float_to_pcm16(anchor)).decode(),
        })
        sid = (await next_of(ws1, "ready"))["session"]
        for c in chunks(np.concatenate([user[:2 * SR], np.zeros(SR, dtype=np.float32)])):
            await ws1.send_bytes(float_to_pcm16(c))
        await ws1.send_json({"type": "end"})
        while True:
            msg = await asyncio.wait_for(ws1.receive(), 10)
            if msg.type == WSMsgType.TEXT and msg.json()["type"] == "stats":
                break
        await asyncio.sleep(0.2)

        # A continuing Assist turn arrives on a new socket with speaker set and no anchor.
        ws2 = await client.ws_connect("/api/session")
        await ws2.send_json({
            "type": "start", "token": "good", "ticket": ticket, "device_id": "k1", "mode": "follow",
            "continues": sid, "speaker": ana.id, "interaction": "follow_up",
        })
        assert (await next_of(ws2, "ready"))["session"] == sid
        short_reply = np.concatenate([np.zeros(int(0.2 * SR), dtype=np.float32), user[3 * SR:int(4.0 * SR)],
                                      np.zeros(SR, dtype=np.float32)])
        for c in chunks(short_reply):
            await ws2.send_bytes(float_to_pcm16(c))
        await ws2.send_json({"type": "end"})
        while True:
            msg = await asyncio.wait_for(ws2.receive(), 10)
            if msg.type == WSMsgType.TEXT and msg.json()["type"] == "stats":
                break
        await asyncio.sleep(0.2)
    finally:
        vm.sessions.keep_audio = True

    assert vm.sessions.audio_path(sid, "wake") is None
    assert len(iso.audio) == 2
    # The second turn's isolator input starts with the first turn's 2 s wake primer and 0.5 s gap.
    assert np.allclose(iso.audio[1][:2 * SR], anchor, atol=1e-4)
    assert not iso.audio[1][2 * SR:int(2.5 * SR)].any()


async def test_continuing_followup_with_resent_anchor_judges_and_drops_tv_turn(client, speakers, voice, monkeypatch):
    """When a kiosk re-sends the initial anchor on an Assist follow-up socket,
    Ground Control keeps the conversation speaker state, judges the follow-up
    against the session's voices and drops a pure-TV turn."""
    import base64

    from .test_isolator import Swaps

    vm = client.app[VM]
    ana = vm.people.add("Ana")
    vm.people.enroll(ana.id, voice[speakers[0]]["enroll"], vm.enroll_models())
    user, tv = voice[speakers[0]]["test"], voice[speakers[2]]["test"]
    anchor_b64 = base64.b64encode(float_to_pcm16(voice[speakers[0]]["enroll"][:int(1.6 * SR)])).decode()
    ticket = approve(client)

    # First turn establishes both the user's voice and the competing TV voice.
    monkeypatch.setattr(vm, "isolator", lambda: Swaps(user[:3 * SR]))
    ws1 = await client.ws_connect("/api/session")
    await ws1.send_json({
        "type": "start", "token": "good", "ticket": ticket, "device_id": "k1", "mode": "follow",
        "anchor": anchor_b64,
    })
    sid = (await next_of(ws1, "ready"))["session"]
    mix1 = np.concatenate([user[:2 * SR], tv[:2 * SR], np.zeros(SR, dtype=np.float32)])
    for c in chunks(mix1):
        await ws1.send_bytes(float_to_pcm16(c))
    await ws1.send_json({"type": "end"})
    while True:
        msg = await asyncio.wait_for(ws1.receive(), 10)
        if msg.type == WSMsgType.TEXT and msg.json()["type"] == "stats":
            assert msg.json()["turns"] == 1
            break
    await asyncio.sleep(0.2)

    # Continuing socket re-sends anchor while a weak turn whose isolated output is the TV gets judged and left out.
    monkeypatch.setattr(vm, "isolator", lambda: Swaps(tv[:3 * SR]))
    ws2 = await client.ws_connect("/api/session")
    await ws2.send_json({
        "type": "start", "token": "good", "ticket": ticket, "device_id": "k1", "mode": "follow",
        "continues": sid, "speaker": ana.id, "anchor": anchor_b64, "interaction": "follow_up",
    })
    assert (await next_of(ws2, "ready"))["session"] == sid
    weak_blend = (0.55 * user[2 * SR:int(3.5 * SR)] + 0.45 * tv[2 * SR:int(3.5 * SR)]).astype(np.float32)
    for c in chunks(np.concatenate([weak_blend, np.zeros(SR, dtype=np.float32)])):
        await ws2.send_bytes(float_to_pcm16(c))
    await ws2.send_json({"type": "end"})
    speaker_ev = None
    stats2 = None
    while stats2 is None:
        msg = await asyncio.wait_for(ws2.receive(), 10)
        if msg.type == WSMsgType.TEXT:
            d = msg.json()
            if d["type"] == "speaker":
                speaker_ev = d
            elif d["type"] == "stats":
                stats2 = d
    assert speaker_ev is not None and speaker_ev["by"] == "conversation"
    assert stats2["turns"] == 0 and stats2.get("left_out") == 1


async def test_counts_since_a_time(client):
    """The Overview counts from midnight in the browser's time zone."""
    store = client.app[VM].sessions
    everything = await (await client.get("/api/sessions/counts", params={"since": "0"}, headers=GOOD)).json()
    assert everything == store.counts(0)
    later = await (await client.get("/api/sessions/counts", params={"since": "99999999999"}, headers=GOOD)).json()
    assert later["voice"]["total"] == 0
    assert (await client.get("/api/sessions/counts", params={"since": "noon"}, headers=GOOD)).status == 400


async def test_follow_closed_mid_turn_does_not_isolate_or_book_held_audio(client, speakers, voice, monkeypatch):
    """When a kiosk ends a session while Isolation still holds a turn, the
    held turn is neither isolated nor saved in SentAudio as if it reached the
    assistant (#56)."""
    import base64

    vm = client.app[VM]
    ana = await (await client.post("/api/people", json={"name": "Ana"}, headers=GOOD)).json()
    await client.post(f"/api/people/{ana['id']}/enroll", data=wav_bytes(voice[speakers[0]]["enroll"]), headers=GOOD)
    user = voice[speakers[0]]["test"]
    anchor_b64 = base64.b64encode(float_to_pcm16(voice[speakers[0]]["enroll"][:int(1.6 * SR)])).decode()
    isolator_calls = 0

    class SpyIsolator:
        on_gpu = False

        def clean(self, audio, voiceprint):
            nonlocal isolator_calls
            isolator_calls += 1
            return audio

    monkeypatch.setattr(vm, "isolator", lambda: SpyIsolator())
    ws = await client.ws_connect("/api/session")
    await ws.send_json({
        "type": "start", "token": "good", "ticket": approve(client), "device_id": "k1",
        "mode": "follow", "assistant": "assist", "anchor": anchor_b64,
    })
    sid = (await next_of(ws, "ready"))["session"]
    # Continuous speech with no trailing silence, then the kiosk closes early.
    for c in chunks(user[:int(2.8 * SR)]):
        await ws.send_bytes(float_to_pcm16(c))
    await ws.send_json({"type": "end", "reason": "done"})

    got_events: list[str] = []
    stream = bytearray()
    stats = None
    while stats is None:
        msg = await asyncio.wait_for(ws.receive(), 10)
        if msg.type == WSMsgType.BINARY:
            assert "end_ack" not in got_events
            stream.extend(msg.data)
        elif msg.type == WSMsgType.TEXT:
            d = msg.json()
            got_events.append(d["type"])
            if d["type"] == "keepalive":
                stream.extend(bytes(d["ms"] * 32))
            elif d["type"] == "stats":
                stats = d
        else:
            raise AssertionError("socket ended before stats")

    assert isolator_calls == 0
    assert "turn_start" in got_events and "turn_end" not in got_events
    assert stats["released_s"] == 0.0 and stats["end"] is None and stats.get("isolated_ms") == 0
    await asyncio.sleep(0.2)
    saved = vm.sessions.get(sid)
    assert saved["released"] == [] and saved["ended_by"] == "done"
    assert saved["sent_samples"] == len(stream) // 2
    clean = await (await client.get(f"/api/sessions/{sid}/audio/clean", headers=GOOD)).read()
    with wave.open(io.BytesIO(clean), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    assert len(pcm) == saved["sent_samples"] and not np.any(pcm)

