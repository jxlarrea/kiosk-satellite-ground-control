"""Vision Match: frames, the models' readouts and the vision socket."""

from __future__ import annotations

import asyncio
import io
import time

import numpy as np
import pytest
from PIL import Image

from ground_control.auth import TokenCheck
from ground_control.models import VISION_FEATURES, default_vision_keys
from ground_control.server import VM, build_app
from ground_control.service import GroundControl
from ground_control.vision import (FACE_3D, FINGERS, FRONTAL_MAX_DEG, PITCH_MAX_DEG, PITCH_MIN_DEG, BadFrame, Look, Vision,
                                   decode, facing, head_angles, head_yaw, nms, turn_of, whole_face)

from .conftest import MODELS
from .kiosks import CLIENTS, approve, receive

GOOD = {"Authorization": "Bearer good"}


def jpeg(rgb: np.ndarray, fmt: str = "JPEG") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format=fmt, quality=95)
    return buf.getvalue()


def halves(w: int = 64, h: int = 32) -> np.ndarray:
    """Red on the left half, blue on the right."""
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[:, : w // 2] = (255, 0, 0)
    rgb[:, w // 2:] = (0, 0, 255)
    return rgb


# ── frames and readouts ───────────────────────────────────────────────────


def test_a_frame_is_turned_upright_clockwise():
    upright = decode(jpeg(halves()), 90)
    assert upright.shape[:2] == (64, 32)
    # Turned 90 degrees clockwise, the left half (red) ends up on top.
    assert upright[8, 16, 0] > 200 and upright[56, 16, 2] > 200


def test_a_frame_that_isnt_a_jpeg_is_refused():
    with pytest.raises(BadFrame):
        decode(jpeg(halves(), "PNG"))
    with pytest.raises(BadFrame):
        decode(b"not an image")
    with pytest.raises(BadFrame):
        decode(jpeg(halves()), 45)


def test_every_finger_count_has_a_gesture():
    assert set(FINGERS.values()) == {0, 1, 2, 3, 4, 5}


def test_overlapping_faces_count_once():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    assert nms(boxes, np.array([0.9, 0.8, 0.7])) == [0, 2]


def _project(yaw_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """The generic face turned ``yaw_deg`` and rolled ``roll_deg``, as a camera sees it."""
    a, b = np.radians(yaw_deg), np.radians(roll_deg)
    yaw = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    roll = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    return (FACE_3D @ yaw.T @ roll.T)[:, :2] * 2 + [320, 240]


def test_a_head_turned_away_is_not_frontal():
    assert head_yaw(_project(0)) < 1
    assert abs(head_yaw(_project(20, roll_deg=25)) - 20) < 1
    assert abs(head_yaw(_project(-50)) - 50) < 1
    assert head_yaw(_project(-50)) > FRONTAL_MAX_DEG > head_yaw(_project(15))


def _seen_from_below(deg: float) -> np.ndarray:
    """The generic face as a camera this many degrees under it sees it (negative: over it)."""
    a = np.radians(deg)
    tilt = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return (FACE_3D @ tilt.T)[:, :2] * 2 + [320, 240]


def _facing(points: np.ndarray):
    return facing(points, _box(points), 640, 480)


def test_a_face_seen_from_far_below_or_above_does_not_look_at_the_kiosk():
    """A tablet lying on a bed saw a chin from below, or the top of a bowed
    head, and took both for a face looking at it."""
    looks, yaw, pitch = _facing(_seen_from_below(0))
    assert looks and yaw < 1 and abs(pitch) < 1
    assert abs(head_angles(_seen_from_below(25))[1] + 25) < 1
    assert abs(head_angles(_seen_from_below(-15))[1] - 15) < 1
    # A kiosk's camera sits under the face, so there is more room that way.
    assert _facing(_seen_from_below(30))[0] and not _facing(_seen_from_below(45))[0]
    assert _facing(_seen_from_below(-15))[0] and not _facing(_seen_from_below(-30))[0]
    assert PITCH_MIN_DEG < 0 < PITCH_MAX_DEG
    # Turned and cut off faces still don't count.
    assert not _facing(_project(-50))[0]
    assert not _facing(_seen_from_below(0) + [300, 0])[0]


def test_the_nose_check_still_applies():
    eye_a, eye_b = np.array([0.0, 0.0]), np.array([10.0, 0.0])
    assert abs(turn_of(eye_a, eye_b, np.array([5.0, 6.0]))) < 0.01
    assert turn_of(eye_a, eye_b, np.array([9.0, 6.0])) > 0.3


def _box(points: np.ndarray, pad: float = 30.0) -> tuple[float, float, float, float]:
    """A face box around five points: the points with room for the forehead, cheeks and chin."""
    return (points[:, 0].min() - pad, points[:, 1].min() - pad, points[:, 0].max() + pad, points[:, 1].max() + pad)


def test_a_face_the_frame_cuts_off_is_not_a_whole_face():
    """A face in the corner of a tablet's frame, less than half of it in view,
    was read as looking at the kiosk and recognized (these are its points)."""
    in_the_corner = np.array([[597, 427], [641, 420], [637, 435], [620, 469], [655, 463]], float)
    chin_below_the_frame = np.array([[564, 445], [612, 428], [599, 452], [589, 484], [624, 470]], float)
    assert not whole_face(in_the_corner, (557, 384, 665, 506), 640, 480)
    assert not whole_face(chin_below_the_frame, (535, 392, 646, 514), 640, 480)
    # Every point just inside, but the chin and a cheek outside: 72% of the box in the frame.
    points_just_inside = np.array([[554, 416], [613, 412], [594, 426], [566, 471], [621, 467]], float)
    assert not whole_face(points_just_inside, (512, 365, 645, 518), 640, 480)
    # The same face further into the frame is whole, and so is one whose box only grazes the edge.
    moved = points_just_inside - [120, 100]
    assert whole_face(moved, (392, 265, 525, 418), 640, 480)
    assert whole_face(moved, (392, 265, 525, 418), 640, 410)   # 8 of the box's 153 rows under the frame
    # The answer goes to the kiosk as JSON, also when the model's own number types come in.
    import json

    as_the_model_gives_them = tuple(np.float32(v) for v in (512, 365, 645, 518))
    looks, yaw, pitch = facing(points_just_inside.astype(np.float32), as_the_model_gives_them, 640, 480)
    assert looks is False and json.dumps({"frontal": looks, "yaw": round(yaw, 1), "pitch": round(pitch, 1)})
    assert facing(moved.astype(np.float32), tuple(np.float32(v) for v in (392, 265, 525, 418)), 640, 480)[0] is True
    # In a portrait frame too.
    assert whole_face(np.array([[150, 200], [330, 200], [240, 320], [170, 420], [310, 420]], float), (100, 120, 380, 500), 480, 640)


@pytest.fixture(scope="module")
def light() -> Vision:
    v = Vision(MODELS, {f: "light" for f in VISION_FEATURES}, threads=2)
    yield v
    v.close()


def test_the_light_models_see_nothing_in_an_empty_frame(light):
    look = light.look(jpeg(np.full((480, 640, 3), 128, np.uint8)))
    assert look.faces == [] and look.hand is None
    assert set(look.ms) == {"decode", "face", "hands", "total"}
    # The hand model runs beside the face model, so the look takes less than its stages added up.
    assert look.ms["total"] >= max(look.ms["face"], look.ms["hands"])
    assert light.max_looks["face"] > 0 and light.max_looks["hands"] > 0 and light.max_looks["swipes"] > 0
    assert set(light.ms) == {"face", "hands", "recognition", "swipes"} and light.label == "light"


def test_a_portrait_frame_and_a_single_look(light):
    look = light.look(jpeg(np.full((640, 480, 3), 90, np.uint8)), rotation=90, want=("face",))
    assert look.faces == [] and look.hand is None and "hands" not in look.ms


def test_a_look_for_both_reads_the_same_as_a_look_for_each(light):
    """Face Detection and Hand Gestures run at the same time in a look for both."""
    rng = np.random.default_rng(3)
    for shape in ((480, 640, 3), (640, 480, 3), (360, 640, 3)):
        frame = jpeg(rng.integers(0, 255, shape, dtype=np.uint8))
        both = light.look(frame)
        face, hands = light.look(frame, want=("face",)), light.look(frame, want=("hands",))
        assert both.faces == face.faces and both.hand == hands.hand
        assert "hands" not in face.ms and "face" not in hands.ms and face.ms["total"] >= face.ms["face"]


def test_a_look_that_fails_on_the_face_does_not_wait_on_the_hand(light, monkeypatch):
    def broken(rgb):
        raise RuntimeError("no face model")

    monkeypatch.setattr(light, "face", broken)
    with pytest.raises(RuntimeError, match="no face model"):
        light.look(jpeg(np.full((480, 640, 3), 128, np.uint8)))
    monkeypatch.undo()
    assert light.look(jpeg(np.full((480, 640, 3), 128, np.uint8))).faces == []


class _Session:
    """Stands in for a GPU session: counts its runs."""

    opened: list["_Session"] = []

    def __init__(self) -> None:
        self.runs: list[tuple[int, int]] = []
        self.options: list[object] = []
        _Session.opened.append(self)

    def run(self, outputs, feed, options=None):
        self.runs.append(next(iter(feed.values())).shape[2:])
        self.options.append(options)
        return []


def test_on_a_gpu_each_frame_shape_has_a_face_session_of_its_own(light, monkeypatch):
    """One session set up again for every change of shape: 80 ms a look with
    a landscape and a portrait kiosk looking in turn."""
    from ground_control import vision

    face = light.face
    _Session.opened = []
    first = _Session()
    monkeypatch.setattr(face, "session", first)
    monkeypatch.setattr(face, "on_gpu", True)
    monkeypatch.setattr(face, "_first", None)
    monkeypatch.setattr(face, "_others", type(face._others)())
    monkeypatch.setattr(vision, "open_session", lambda *a, **k: _Session())
    land, port = np.zeros((1, 3, 480, 640), np.float32), np.zeros((1, 3, 640, 480), np.float32)
    for x in (land, port, land, port, land):
        face._run(x)
    # The first shape keeps the session the model loaded with. Whether it
    # keeps its memory too is KEEP_GPU_MEMORY's choice. The others never do.
    assert first.runs == [(480, 640)] * 3 and all(o is face._after_run for o in first.options)
    assert len(_Session.opened) == 2 and _Session.opened[1].runs == [(640, 480)] * 2
    assert all(o is face._hand_back for o in _Session.opened[1].options)
    # At most FACE_SHAPES sessions: the shape used longest ago gives its place up.
    for side in (352, 384, 416, 448):
        face._run(np.zeros((1, 3, side, 640), np.float32))
    assert len(face._others) == vision.FACE_SHAPES - 1 and (640, 480) not in face._others
    face._run(land)
    assert first.runs[-1] == (480, 640)


def test_gpu_memory_goes_back_after_each_run_unless_it_is_kept():
    """KEEP_GPU_MEMORY: the vision models keep their GPU memory between looks, about 2 ms faster a look."""
    from ground_control.engine import run_options

    shrink = "memory.enable_memory_arena_shrinkage"
    assert run_options(True).get_run_config_entry(shrink) == "gpu:0"
    with pytest.raises(Exception):
        run_options(False).get_run_config_entry(shrink)
    # Nothing to keep on a CPU.
    kept = Vision(MODELS, {f: "light" for f in VISION_FEATURES}, threads=1, keep_memory=True)
    try:
        assert not kept.keeps_memory
        assert kept.look(jpeg(np.full((480, 640, 3), 128, np.uint8))).faces == []
    finally:
        kept.close()


# ── the socket ────────────────────────────────────────────────────────────


class FakeVision:
    """Answers one face and a hand showing three, after ``delay`` seconds."""

    def __init__(self, delay: float = 0.0) -> None:
        self.keys = {f: "light" for f in VISION_FEATURES}
        self.label = "light"
        self.rec_key = "light"
        self.max_looks = {"face": 12.5, "hands": 10.0, "swipes": 120.0}
        self.on_gpu = False
        self.delay = delay
        self.face_embedding = np.eye(8, dtype=np.float32)[0]
        self.face_lit = None
        self.swipe_plan: list[tuple[str | None, bool]] = []

    def new_swipe_session(self):
        return {"frames": 0, "noted_faces": 0}

    def swipe_look(self, session, data, rotation=0, *, burst_start=False, prewake=False, mirror=True,
                   sensitivity=50, require_looking=True, recognize=False):
        decode(data, rotation)
        time.sleep(self.delay)
        session["frames"] += 1
        direction, snooze = self.swipe_plan.pop(0) if self.swipe_plan else (None, False)
        return Look(
            faces=None, hand=None, ms={"decode": 1.0, "swipes": 2.5, "total": 3.5},
            air_swipe=direction, swipe_crops=[[0.125, 0.0, 0.75, 1.0]], swipe_snooze=snooze,
        )

    def look(self, data, rotation=0, want=("face", "hands"), recognize=False, hand_min=0.0):
        decode(data, rotation)
        time.sleep(self.delay)
        face = {"box": [0.4, 0.2, 0.1, 0.15], "score": 0.9, "frontal": True, "yaw": 1.5, "points": []}
        hand = {"box": [0.6, 0.3, 0.05, 0.1], "score": 0.88, "gesture": "three", "fingers": 3}
        self.hand_min = hand_min
        if max(hand["box"][2], hand["box"][3]) < hand_min:
            hand = None
        self.recognized = getattr(self, "recognized", 0) + bool(recognize)
        return Look([face] if "face" in want else None, hand if "hands" in want else None, {"decode": 1.0},
                    [(face["box"], self.face_embedding)] if recognize and "face" in want else None,
                    [self.face_lit] if self.face_lit and recognize and "face" in want else None)


@pytest.fixture
async def client(aiohttp_client, cfg):
    async def ask(token):
        return token == "good"

    return await aiohttp_client(build_app(GroundControl(cfg), TokenCheck(cfg.ha_url, ask=ask), clients=CLIENTS))


def use(client, vision) -> None:
    client.app[VM].vision = lambda: vision


async def open_vision(client, **start):
    ws = await client.ws_connect("/api/vision")
    await ws.send_json({"type": "start", "token": "good", "ticket": approve(client), "device_id": "k1", **start})
    return ws


async def test_a_frame_comes_back_with_its_faces_and_hand(client):
    use(client, FakeVision())
    ws = await open_vision(client)
    ready = await receive(ws, "ready")
    assert ready["model"] == "light" and ready["want"] == ["face", "hands"]
    assert ready["max_looks"] == {"face": 12.5, "hands": 10.0, "swipes": 120.0}
    await ws.send_json({"type": "frame", "id": 7, "rotation": 0})
    await ws.send_bytes(jpeg(halves()))
    result = await receive(ws, "result")
    assert result["id"] == 7 and result["faces"][0]["frontal"] and result["hand"]["fingers"] == 3


async def test_a_frame_can_ask_for_one_look(client):
    use(client, FakeVision())
    ws = await open_vision(client, want=["face"])
    await receive(ws, "ready")
    await ws.send_json({"type": "frame", "id": 1, "want": ["face"]})
    await ws.send_bytes(jpeg(halves()))
    result = await receive(ws, "result")
    assert "faces" in result and "hand" not in result
    await ws.send_json({"type": "frame", "id": 2, "want": ["hands"]})
    assert (await receive(ws, "error"))["code"] == "bad_want"


async def test_a_bad_frame_is_answered_and_the_next_one_works(client):
    use(client, FakeVision())
    ws = await open_vision(client)
    await receive(ws, "ready")
    await ws.send_json({"type": "frame", "id": 1})
    await ws.send_bytes(b"not a jpeg")
    error = await receive(ws, "error")
    assert error["id"] == 1 and error["code"] == "bad_frame"
    await ws.send_json({"type": "frame", "id": 2})
    await ws.send_bytes(jpeg(halves()))
    assert (await receive(ws, "result"))["id"] == 2


async def test_a_frame_waiting_behind_a_newer_one_is_dropped(client):
    use(client, FakeVision(delay=0.3))
    ws = await open_vision(client)
    await receive(ws, "ready")
    for i in (1, 2, 3):
        await ws.send_json({"type": "frame", "id": i})
        await ws.send_bytes(jpeg(halves()))
        await asyncio.sleep(0.05)
    seen = []
    while len(seen) < 3:
        msg = await asyncio.wait_for(ws.receive_json(), 5)
        seen.append((msg["type"], msg["id"]))
    assert seen == [("dropped", 2), ("result", 1), ("result", 3)]


async def test_vision_needs_an_approved_kiosk(client):
    use(client, FakeVision())
    ws = await client.ws_connect("/api/vision")
    await ws.send_json({"type": "start", "token": "good", "ticket": "nope", "device_id": "k1"})
    assert (await receive(ws, "error"))["code"] == "not_approved"


async def test_vision_says_when_its_models_cant_run(client):
    use(client, None)
    ws = await open_vision(client)
    assert (await receive(ws, "error"))["code"] == "vision_unavailable"


def test_the_default_models_follow_the_machine():
    assert default_vision_keys("x86_64", cuda=True) == {
        "face": "accurate", "hands": "accurate", "recognition": "accurate", "swipes": "accurate",
    }
    # An N100 or an i9 and an Apple chip: Accurate for Face Recognition and Air Swipes.
    assert default_vision_keys("x86_64") == {
        "face": "light", "hands": "light", "recognition": "accurate", "swipes": "accurate",
    }
    assert default_vision_keys("aarch64", apple=True)["recognition"] == "accurate"
    assert default_vision_keys("aarch64", apple=True)["swipes"] == "accurate"
    # A Raspberry Pi: Light everywhere.
    assert default_vision_keys("aarch64") == {
        "face": "light", "hands": "light", "recognition": "light", "swipes": "light",
    }


def test_the_vulkan_images_defaults_follow_how_fast_its_gpu_is(cfg):
    from ground_control.service import GroundControl

    everything = {"face": "accurate", "hands": "accurate", "recognition": "accurate", "swipes": "accurate"}
    assert default_vision_keys("x86_64", gpu_accurate=("face", "hands")) == everything
    assert default_vision_keys("x86_64", gpu_accurate=("face",))["hands"] == "light"

    class Gpu:
        """Stands in for ``vulkan.Gpu``: what each Accurate model takes on it, None for one left on the CPU."""
        name = "Test GPU"

        def __init__(self, face, hands):
            self.ms = {"scrfd_10g.onnx": face, "yolov10x_gestures.onnx": hands}

        def time(self, path):
            return self.ms[path.name]

    vm = GroundControl(cfg)
    try:
        cpu = vm._vision_defaults()
        assert cpu["face"] == cpu["hands"] == "light" and vm.gpu == ""
        vm._vulkan = Gpu(13.0, 26.0)                  # an RTX 4000
        vm._vulkan_accurate = vm._time_accurate()
        assert vm._vision_defaults() == {**cpu, "face": "accurate", "hands": "accurate"} and vm.gpu == "vulkan"
        vm._vulkan = Gpu(30.0, 120.0)                 # a GPU that is only fast enough for faces
        vm._vulkan_accurate = vm._time_accurate()
        assert vm._vision_defaults() == {**cpu, "face": "accurate"} and vm.gpu == "vulkan"
        vm._vulkan = Gpu(None, None)                  # an integrated GPU: both run on the CPU
        vm._vulkan_accurate = vm._time_accurate()
        assert vm._vision_defaults() == cpu and vm.gpu == ""
    finally:
        vm._vulkan = None
        vm.close()


async def test_settings_choose_a_model_for_each_feature(client):
    s = await (await client.get("/api/settings", headers=GOOD)).json()
    assert s["vision_models"] == s["vision_defaults"]
    assert all(set(s["vision_choices"][f]) == {"light", "accurate"} for f in VISION_FEATURES)
    r = await client.patch("/api/settings", json={"vision_models": {"hands": "accurate"}}, headers=GOOD)
    assert r.status == 200
    s = await (await client.get("/api/settings", headers=GOOD)).json()
    assert s["vision_models"]["hands"] == "accurate"
    assert s["vision_models"]["face"] == s["vision_defaults"]["face"]
    assert (await client.patch("/api/settings", json={"vision_models": {"hands": "huge"}}, headers=GOOD)).status == 400
    assert (await client.patch("/api/settings", json={"vision_models": {"eyes": "light"}}, headers=GOOD)).status == 400
    # The old single key still sets every feature.
    assert (await client.patch("/api/settings", json={"vision_model": "light"}, headers=GOOD)).status == 200
    s = await (await client.get("/api/settings", headers=GOOD)).json()
    assert set(s["vision_models"].values()) == {"light"}


def test_a_saved_single_model_carries_over_to_every_feature(cfg):
    import json

    from ground_control.service import GroundControl

    (cfg.data_dir / "settings.json").write_text(json.dumps({"vision_model": "accurate"}))
    try:
        assert set(GroundControl(cfg).vision_keys.values()) == {"accurate"}
    finally:
        (cfg.data_dir / "settings.json").unlink()


async def test_a_look_with_a_face_saves_a_vision_session_when_the_socket_closes(client):
    use(client, FakeVision())
    ws = await open_vision(client)
    await receive(ws, "ready")
    await ws.send_json({"type": "frame", "id": 1, "encode_ms": 9.5})
    await ws.send_bytes(jpeg(halves()))
    await receive(ws, "result")
    await ws.send_json({"type": "outcome", "what": "screensaver_dismissed"})
    await ws.send_json({"type": "frame", "id": 2, "rtt_ms": 41})
    await ws.send_bytes(jpeg(halves()))
    await receive(ws, "result")
    await ws.close()
    store = client.app[VM].sessions
    for _ in range(50):
        if store.count(kind="vision"):
            break
        await asyncio.sleep(0.05)
    r = await (await client.get("/api/sessions?kind=vision", headers=GOOD)).json()
    assert r["total"] == 1
    row = r["sessions"][0]
    assert row["kind"] == "vision" and row["summary"] == ["Screensaver dismissed"] and row["looks"] == 2
    record = await (await client.get(f"/api/sessions/{row['id']}", headers=GOOD)).json()
    assert record["looks"][0]["enc"] == 9.5 and record["looks"][0]["rtt"] == 41.0
    assert record["stats"]["end"] == "closed"
    assert [f["reason"] for f in record["frames"]] == ["first", "last"]
    assert record["frames"][0]["faces"][0][4] is True
    frame = await client.get(f"/api/sessions/{row['id']}/frames/0", headers=GOOD)
    assert frame.status == 200 and (await frame.read())[:2] == b"\xff\xd8"
    counts = store.looks(device_id="k1")["k1"][0]
    assert counts["looks"] == 2 and counts["sessions"] == 1 and counts["empty"] == 0


async def test_a_kiosk_with_face_recognition_hears_who_is_in_front_of_it(client):
    from tests.test_faces import FakeEmbedder

    fake = FakeVision()
    use(client, fake)
    vm = client.app[VM]
    ana = vm.people.add("Ana")
    # A faceprint pointing where the fake look's embedding does.
    vm.faces.enroll(ana.id, [np.full((112, 112, 3), 10, np.uint8)], {"light": FakeEmbedder()})
    ws = await open_vision(client, recognize=True)
    assert (await receive(ws, "ready"))["recognize"] is True
    await ws.send_json({"type": "frame", "id": 1, "want": ["face"]})
    await ws.send_bytes(jpeg(halves()))
    result = await receive(ws, "result")
    assert result["person"]["name"] == "Ana" and result["person"]["score"] > 0.9
    assert [p["name"] for p in result["people"]] == ["Ana"]
    assert fake.recognized == 1
    # Who is at the kiosk, for Confirm voices with faces, until the socket closes.
    assert vm.at_kiosk["k1"] == ana.id
    await ws.close()
    for _ in range(50):
        if "k1" not in vm.at_kiosk:
            break
        await asyncio.sleep(0.02)
    assert "k1" not in vm.at_kiosk


async def test_a_new_threshold_applies_to_a_kiosk_that_is_already_connected(client, monkeypatch):
    """The Threshold was read once when the kiosk connected, so a kiosk kept
    recognizing faces under a threshold that had since been raised."""
    from ground_control import faces
    from tests.test_faces import FakeEmbedder

    monkeypatch.setattr(faces, "RECHECK_S", 0.0)
    fake = FakeVision()
    use(client, fake)
    vm = client.app[VM]
    ana = vm.people.add("Ana")
    vm.faces.enroll(ana.id, [np.full((112, 112, 3), 10, np.uint8)], {"light": FakeEmbedder()})
    # A face that scores 0.6 against Ana's faceprint.
    fake.face_embedding = np.array([0.6, 0.8, 0, 0, 0, 0, 0, 0], np.float32)
    ws = await open_vision(client, recognize=True)
    await receive(ws, "ready")

    async def look(frame_id: int) -> dict:
        await ws.send_json({"type": "frame", "id": frame_id, "want": ["face"]})
        await ws.send_bytes(jpeg(halves()))
        return await receive(ws, "result")

    await look(1)
    named = await look(2)
    assert named["person"]["name"] == "Ana" and named["person"]["score"] == pytest.approx(0.6, abs=0.01)
    vm.update_settings({"face_threshold": 0.7})
    after = await look(3)
    assert after["person"]["id"] is None and after["people"] == []
    assert vm.at_kiosk["k1"] is None
    await ws.close()


async def test_a_kiosk_with_a_face_light_hears_when_a_light_would_help(client, monkeypatch):
    from ground_control import faces
    from tests.test_faces import FakeEmbedder

    monkeypatch.setattr(faces, "LIGHT_AFTER_S", 0.0)
    fake = FakeVision()
    use(client, fake)
    vm = client.app[VM]
    vm.faces.enroll(vm.people.add("Ana").id, [np.full((112, 112, 3), 10, np.uint8)], {"light": FakeEmbedder()})
    # A dark face close to the kiosk that scores 0.25 against Ana's faceprint, under the Threshold.
    fake.face_embedding = np.array([0.25, 0.968, 0, 0, 0, 0, 0, 0], np.float32)
    fake.face_lit = (12.0, 0.2)

    async def looks(ws) -> list[dict]:
        out = []
        for frame_id in (1, 2):
            await ws.send_json({"type": "frame", "id": frame_id, "want": ["face"]})
            await ws.send_bytes(jpeg(halves()))
            out.append(await receive(ws, "result"))
        return out

    ws = await open_vision(client, recognize=True, light=True)
    assert (await receive(ws, "ready"))["light"] is True
    first, second = await looks(ws)
    assert "light" not in first and second["light"] is True and second["person"]["id"] is None
    # The kiosk says it turned its light on and the session shows it.
    await ws.send_json({"type": "outcome", "what": "face_light", "light": "flashlight"})
    # In good light the same face gets no light.
    fake.face_lit = (120.0, 0.2)
    await ws.send_json({"type": "frame", "id": 3, "want": ["face"]})
    await ws.send_bytes(jpeg(halves()))
    assert "light" not in await receive(ws, "result")
    await ws.close()
    store = vm.sessions
    for _ in range(50):
        if store.count(kind="vision"):
            break
        await asyncio.sleep(0.05)
    row = (await (await client.get("/api/sessions?kind=vision", headers=GOOD)).json())["sessions"][0]
    assert row["summary"] == ["Face light on"]
    record = await (await client.get(f"/api/sessions/{row['id']}", headers=GOOD)).json()
    assert {"type": "face_light", "light": "flashlight"}.items() <= next(
        e for e in record["events"] if e["type"] == "face_light").items()
    assert "face_light" in [f["reason"] for f in record["frames"]]

    # A kiosk that did not ask for it hears nothing about a light.
    fake.face_lit = (12.0, 0.2)
    plain = await open_vision(client, recognize=True)
    assert (await receive(plain, "ready"))["light"] is False
    assert all("light" not in r for r in await looks(plain))
    await plain.close()


async def test_without_asking_for_it_a_kiosk_gets_no_recognition(client):
    fake = FakeVision()
    use(client, fake)
    vm = client.app[VM]
    from tests.test_faces import FakeEmbedder

    vm.faces.enroll(vm.people.add("Ana").id, [np.full((112, 112, 3), 10, np.uint8)], {"light": FakeEmbedder()})
    ws = await open_vision(client)
    assert (await receive(ws, "ready"))["recognize"] is False
    await ws.send_json({"type": "frame", "id": 1})
    await ws.send_bytes(jpeg(halves()))
    assert "person" not in await receive(ws, "result")
    assert fake.recognized == 0


async def test_a_face_is_enrolled_through_the_guided_capture(client, monkeypatch):
    from ground_control import faces
    from tests.test_faces import FakeEmbedder, _face

    monkeypatch.setattr(faces, "MIN_GAP_S", 0.0)
    plan = ([_face(2, 0.15)] * 4 + [_face(25, 0.15)] * 3 + [_face(25, 0.15, flip=True)] * 3 + [_face(2, 0.07)] * 3)
    fake = FakeVision()
    fake.recognizer = FakeEmbedder()
    fake.face = lambda rgb: [plan.pop(0)] if plan else []
    use(client, fake)
    vm = client.app[VM]
    ws = await client.ws_connect("/api/face_enroll")
    await ws.send_json({"type": "start", "token": "good", "ticket": approve(client), "device_id": "k1", "name": "Mia"})
    ready = await receive(ws, "ready")
    assert [s["step"] for s in ready["steps"]] == ["look", "side_a", "side_b", "far"]
    for i in range(13):
        await ws.send_json({"type": "frame", "id": i, "rotation": 0})
        await ws.send_bytes(jpeg(halves()))
        progress = await receive(ws, "progress")
        assert progress["hint"] == "ok", progress
    saved = await receive(ws, "saved")
    assert saved["crops"] == 13 and saved["complete"]
    mia = next(p for p in vm.people.all() if p.name == "Mia")
    people = (await (await client.get("/api/people", headers=GOOD)).json())["people"]
    person = next(p for p in people if p["id"] == mia.id)
    assert person["has_face"] and person["face_enrollments"][0]["crops"] == 13
    eid = person["face_enrollments"][0]["id"]
    crop = await client.get(f"/api/people/{mia.id}/faces/{eid}/00.jpg", headers=GOOD)
    assert crop.status == 200 and (await crop.read())[:2] == b"\xff\xd8"
    r = await client.delete(f"/api/people/{mia.id}/faces/{eid}", headers=GOOD)
    assert r.status == 200 and not (await r.json())["has_face"]


async def test_hand_sensitivity_sets_the_smallest_hand_counted(client):
    vm = client.app[VM]
    assert vm.hand_sensitivity == 50 and vm.hand_min_size == pytest.approx(0.09)
    r = await client.patch("/api/settings", json={"hand_sensitivity": 0}, headers=GOOD)
    assert r.status == 400
    r = await client.patch("/api/settings", json={"hand_sensitivity": 1}, headers=GOOD)
    assert r.status == 200 and vm.hand_min_size == pytest.approx(0.188)
    settings = await (await client.get("/api/settings", headers=GOOD)).json()
    assert settings["hand_sensitivity"] == 1 and settings["hand_min_size"] == 0.188
    # The fake hand is 10% of the frame on its longer side: too small now.
    fake = FakeVision()
    use(client, fake)
    ws = await open_vision(client)
    await receive(ws, "ready")
    await ws.send_json({"type": "frame", "id": 1, "want": ["hands"]})
    await ws.send_bytes(jpeg(halves()))
    result = await receive(ws, "result")
    assert result["hand"] is None and fake.hand_min == pytest.approx(0.188)
    await client.patch("/api/settings", json={"hand_sensitivity": 100}, headers=GOOD)
    assert vm.hand_min_size == 0.0


async def test_pipelined_air_swipe_burst_frames_run_in_order_and_save_a_session(client):
    fake = FakeVision(delay=0.02)
    fake.swipe_plan = [(None, False), (None, False), (None, False), ("left", False), (None, False)]
    use(client, fake)
    ws = await open_vision(client, want=["face", "hands"], swipes=True)
    ready = await receive(ws, "ready")
    assert ready["swipes"] is True and ready["want"] == ["face", "hands", "swipes"]

    # Send 5 pipelined 15 fps burst frames back to back without waiting for individual RTTs.
    for idx in range(5):
        await ws.send_json({
            "type": "frame",
            "id": 100 + idx,
            "want": ["swipes"],
            "burst_start": idx == 0,
            "prewake": idx == 0,
            "mirror": True,
            "sensitivity": 60,
            "require_looking": True,
            "encode_ms": 2.4,
        })
        await ws.send_bytes(jpeg(halves()))

    results = [await receive(ws, "result") for _ in range(5)]
    assert [r["id"] for r in results] == [100, 101, 102, 103, 104]
    assert [r.get("air_swipe") for r in results] == [None, None, None, "left", None]
    await ws.send_json({"type": "outcome", "what": "air_swipe", "direction": "left", "action": "Calendar"})
    await ws.close()

    store = client.app[VM].sessions
    for _ in range(50):
        if store.count(kind="vision"):
            break
        await asyncio.sleep(0.05)
    row = (await (await client.get("/api/sessions?kind=vision", headers=GOOD)).json())["sessions"][0]
    assert row["summary"] == ["Air swipe left → Calendar"]
    record = await (await client.get(f"/api/sessions/{row['id']}", headers=GOOD)).json()
    assert record["stats"]["swipe_looks"] == 5 and record["stats"]["swipes"] == 1
    assert record["stats"]["dropped"] == 0
    assert "air_swipe" in [f["reason"] for f in record["frames"]]
    searched = await (await client.get("/api/sessions?q=Calendar", headers=GOOD)).json()
    assert [s["id"] for s in searched["sessions"]] == [row["id"]]


async def test_an_active_vision_session_is_listed_and_viewable_before_it_closes(client):
    fake = FakeVision()
    fake.swipe_plan = [(None, False), ("right", False)]
    use(client, fake)
    ws = await open_vision(client, want=["face", "hands"], swipes=True, device_name="Desk Tablet")
    await receive(ws, "ready")

    raw_jpg = jpeg(halves())
    await ws.send_json({"type": "frame", "id": 1, "want": ["swipes"], "burst_start": True, "prewake": True})
    await ws.send_bytes(raw_jpg)
    await ws.send_json({"type": "frame", "id": 2, "want": ["swipes"]})
    await ws.send_bytes(raw_jpg)
    await receive(ws, "result")
    res = await receive(ws, "result")
    assert res.get("air_swipe") == "right"
    await ws.send_json({"type": "outcome", "what": "air_swipe", "direction": "right", "action": "Music Library"})
    await asyncio.sleep(0.05)

    # While the kiosk socket is still open and someone is at the desk, /api/sessions shows the live session.
    page = await (await client.get("/api/sessions?q=Music", headers=GOOD)).json()
    assert page["total"] == 1 and page["sessions"][0]["live"] is True
    sid = page["sessions"][0]["id"]
    assert page["sessions"][0]["summary"] == ["Air swipe right → Music Library"]

    live_rec = await (await client.get(f"/api/sessions/{sid}", headers=GOOD)).json()
    assert live_rec["live"] is True and live_rec["stats"]["end"] == "live"
    frame_resp = await client.get(f"/api/sessions/{sid}/frames/1", headers=GOOD)
    assert frame_resp.status == 200 and await frame_resp.read() == raw_jpg

    await ws.close()
    for _ in range(50):
        if client.app[VM].sessions.get(sid) is not None:
            break
        await asyncio.sleep(0.05)
    saved_page = await (await client.get("/api/sessions?kind=vision", headers=GOOD)).json()
    assert saved_page["total"] == 1 and "live" not in saved_page["sessions"][0]
    assert saved_page["sessions"][0]["id"] == sid


def test_air_swipe_session_snoozes_when_head_is_turned_away(light):
    turned_away = [{"box": [0.4, 0.25, 0.14, 0.20], "score": 0.9, "frontal": False, "yaw": 58.0, "pitch": -5.0, "points": []}]
    session = light.new_swipe_session()
    session._face_fn = lambda _rgb: turned_away
    frame = np.full((480, 640, 3), 120, np.uint8)
    step = session.step(frame, now=10.0, burst_start=True, require_looking=True)
    assert step.snooze is True and step.direction is None and "swipes" not in step.ms


def test_both_light_and_accurate_air_swipe_models_load_and_run_through_vision():
    frame = jpeg(halves(640, 480))
    for mode in ("light", "accurate"):
        v = Vision(MODELS, {"face": "light", "hands": "light", "recognition": "light", "swipes": mode}, threads=2)
        try:
            assert v.keys["swipes"] == mode and v.max_looks["swipes"] > 0
            sess = v.new_swipe_session()
            pre = v.swipe_look(sess, frame, burst_start=True, prewake=True, require_looking=False)
            assert pre.air_swipe is None and "swipes" in pre.ms
            step = v.swipe_look(sess, frame, burst_start=False, prewake=False, require_looking=False)
            assert step.swipe_crops == [[0.0, 0.0, 1.0, 1.0]] and "swipes" in step.ms
        finally:
            v.close()


def test_accurate_air_swipes_keeps_full_4_3_fov_at_desk_and_zooms_only_in_far_field():
    from ground_control.air_swipes import choose_crops

    # Desk distance (fw=0.135) uses a single face-anchored 4:3 gesture window and ignores grabbing return hands.
    desk_face = [0.49, 0.28, 0.135, 0.19]
    edge_hand = [0.05, 0.42, 0.14, 0.18]
    desk_crops = choose_crops(desk_face, edge_hand, accurate=True)
    assert len(desk_crops) == 1 and 0.68 <= desk_crops[0][2] <= 1.0

    # Far field (2.5 m, fw=0.055, small hand hw=0.06) adds a second zoomed 4:3 stream in Accurate mode.
    far_face = [0.62, 0.30, 0.055, 0.08]
    far_hand = [0.74, 0.44, 0.06, 0.07]
    far_crops = choose_crops(far_face, far_hand, accurate=True)
    assert len(far_crops) == 2 and far_crops[0][2] >= 0.68 and 0.46 <= far_crops[1][2] <= 0.64
    assert len(choose_crops(far_face, far_hand, accurate=False)) == 1


def test_air_swipe_session_blocks_hand_resets_after_missed_swipes_and_instant_reversals():
    from ground_control.air_swipes import (
        AirSwipeSession,
        CLS_NO_GESTURE,
        CLS_SWIPE_LEFT,
        CLS_SWIPE_RIGHT,
        NUM_CLASSES,
    )

    class ScriptedSwipeModel:
        def __init__(self):
            self.next_dir = 0
            self.next_prob = 0.0

        def step(self, _x, shifts):
            logits = np.full((NUM_CLASSES,), -20.0, dtype=np.float32)
            if self.next_dir == 1 and self.next_prob > 0.5:
                logits[CLS_SWIPE_LEFT] = 6.0
                logits[CLS_NO_GESTURE] = 1.0
            elif self.next_dir == 1 and self.next_prob > 0.0:
                logits[CLS_SWIPE_LEFT] = 1.0
                logits[CLS_NO_GESTURE] = 2.5
            elif self.next_dir == 2:
                logits[CLS_SWIPE_RIGHT] = 6.0
                logits[CLS_NO_GESTURE] = 1.0
            else:
                logits[CLS_NO_GESTURE] = 6.0
            return logits, shifts

    def paint_blob(cx_norm: float, cy_norm: float, w_px: int = 86, h_px: int = 96) -> np.ndarray:
        img = np.full((480, 640, 3), 30, dtype=np.uint8)
        if cx_norm >= 0.0:
            x0 = max(0, min(640 - w_px, int(round(cx_norm * 640 - w_px / 2))))
            y0 = max(0, min(480 - h_px, int(round(cy_norm * 480 - h_px / 2))))
            img[y0:y0 + h_px, x0:x0 + w_px] = 225
        return img

    dt = 1.0 / 15.0

    # 1. Three missed LEFT swipes followed by brisk RIGHT hand-position resets must not commit RIGHT.
    model = ScriptedSwipeModel()
    sess = AirSwipeSession(model, accurate=False)
    now = 10.0
    events: list[str] = []

    def feed(img: np.ndarray) -> None:
        nonlocal now
        res = sess.step(img, now=now, mirror=True, require_looking=False)
        if res.direction:
            events.append(res.direction)
        now += dt

    for _ in range(5):
        feed(paint_blob(-1.0, -1.0))
    for _ in range(3):
        model.next_dir, model.next_prob = 1, 0.18
        for x in (0.30, 0.42, 0.56, 0.68):
            feed(paint_blob(x, 0.52))
        model.next_dir, model.next_prob = 0, 0.0
        for _ in range(3):
            feed(paint_blob(-1.0, -1.0))
        model.next_dir, model.next_prob = 2, 0.98
        for k, x in enumerate((0.68, 0.57, 0.46, 0.36)):
            feed(paint_blob(x, 0.52 + 0.02 * k, w_px=96, h_px=104))
        model.next_dir, model.next_prob = 0, 0.0
        for _ in range(4):
            feed(paint_blob(-1.0, -1.0))

    model.next_dir, model.next_prob = 1, 0.98
    for x in (0.28, 0.43, 0.59, 0.72):
        feed(paint_blob(x, 0.52, w_px=96, h_px=104))
    model.next_dir, model.next_prob = 0, 0.0
    for _ in range(3):
        feed(paint_blob(-1.0, -1.0))
    model.next_dir, model.next_prob = 2, 0.98
    for k, x in enumerate((0.72, 0.61, 0.50, 0.40)):
        feed(paint_blob(x, 0.52 + 0.03 * k, w_px=96, h_px=104))
    assert events == ["left"]

    # 2. Immediate 1 Hz LEFT reversal right after a RIGHT swipe must not phase-lock into repeated RIGHT resets.
    model2 = ScriptedSwipeModel()
    sess2 = AirSwipeSession(model2, accurate=False)
    now = 20.0
    events2: list[str] = []

    def feed2(img: np.ndarray) -> None:
        nonlocal now
        res = sess2.step(img, now=now, mirror=True, require_looking=False)
        if res.direction:
            events2.append(res.direction)
        now += dt

    for _ in range(5):
        feed2(paint_blob(-1.0, -1.0))
    model2.next_dir, model2.next_prob = 2, 0.98
    for x in (0.74, 0.58, 0.41, 0.27):
        feed2(paint_blob(x, 0.52, w_px=96, h_px=104))
    model2.next_dir, model2.next_prob = 0, 0.0
    for _ in range(3):
        feed2(paint_blob(-1.0, -1.0))
    for _ in range(3):
        model2.next_dir, model2.next_prob = 1, 0.98
        for x in (0.28, 0.44, 0.61, 0.74):
            feed2(paint_blob(x, 0.52, w_px=96, h_px=104))
        model2.next_dir, model2.next_prob = 0, 0.0
        for _ in range(2):
            feed2(paint_blob(-1.0, -1.0))
        model2.next_dir, model2.next_prob = 2, 0.98
        for k, x in enumerate((0.72, 0.61, 0.50, 0.40)):
            feed2(paint_blob(x, 0.52 + 0.025 * k, w_px=90, h_px=96))
        model2.next_dir, model2.next_prob = 0, 0.0
        for _ in range(2):
            feed2(paint_blob(-1.0, -1.0))
    assert events2 == ["right", "left", "left"]




