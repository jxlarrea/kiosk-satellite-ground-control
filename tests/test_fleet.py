"""Fleet Management on Ground Control: Settings Sync and Automatic Backups."""

from __future__ import annotations

import hashlib
import zipfile

import pytest

from ground_control.auth import TokenCheck
from ground_control import server
from ground_control.fleet import admin_url, dashboard_rev
from ground_control.server import VM, build_app
from ground_control.service import GroundControl

from .kiosks import CLIENTS, approve, hello, receive

GOOD = {"Authorization": "Bearer good"}


def _kiosk_headers(device_id: str, ticket: str) -> dict[str, str]:
    return {
        "Authorization": "Bearer good",
        "X-Kiosk-Device": device_id,
        "X-Kiosk-Ticket": ticket,
    }


@pytest.fixture
async def client(aiohttp_client, cfg):
    async def ask(token):
        return token == "good"

    vm = GroundControl(cfg)
    return await aiohttp_client(build_app(vm, TokenCheck(cfg.ha_url, ask=ask), clients=CLIENTS))


async def _connect_approved(client, device_id: str, name: str, *, fleet_id: str = "",
                            version: str = "2026.12.28", leader: bool = False,
                            sync: bool = True, backups: bool = True):
    approve(client, device_id, name)
    ws = await client.ws_connect("/api/kiosk")
    await hello(
        ws,
        device_id=device_id,
        name=name,
        version=version,
        fleet_id=fleet_id or device_id,
        features={
            "fleet_management": True,
            "settings_sync": sync,
            "automatic_backups": backups,
            "fleet_leader": leader,
        },
    )
    ticket = (await receive(ws, "ticket"))["ticket"]
    await receive(ws, "people")
    return ws, ticket


async def test_leader_sync_offline_follower_pull_and_dashboard_cas(client):
    leader_ws, leader_ticket = await _connect_approved(
        client, "living-room", "KS Living Room", fleet_id="FID_LEADER", leader=True, backups=False,
    )
    follower_ws, follower_ticket = await _connect_approved(
        client, "office-show", "KS Office Show", fleet_id="FID_OFFICE", leader=False, backups=False,
    )

    plugin_bytes = b"PK\x03\x04fake-plugin-zip"
    plugin_sha = hashlib.sha256(plugin_bytes).hexdigest()
    r = await client.put(
        f"/api/fleet/kiosk/blobs/{plugin_sha}",
        data=plugin_bytes,
        headers=_kiosk_headers("living-room", leader_ticket),
    )
    assert r.status == 200

    dash_home = {"id": "home", "path": "home", "title": "Home", "views": []}
    dash_home_rev = dashboard_rev(dash_home)

    sync_body = {
        "fleet_id": "FID_LEADER",
        "ks_version": "2026.12.28",
        "auto_update": True,
        "master_settings": {"screensaver.mode": "clock", "calendar.first_day": "monday"},
        "profiles": [{"id": "default", "name": "Default", "categories": ["Screensaver"], "nativeDashboards": True}],
        "profile_payloads": {
            "default": {
                "revision": "rev1",
                "settings": {"screensaver.mode": "clock"},
                "plugins": [{"id": "demo.plugin", "name": "Demo", "sha256": plugin_sha, "enabled": True, "config": {}}],
                "share_dashboards": True,
                "sync_wake_models": False,
            },
        },
        "followers": [
            {
                "id": "FID_OFFICE",
                "name": "KS Office Show",
                "address": "192.168.1.41",
                "port": 2324,
                "token": "tok_office",
                "profile": None,
                "version": "2026.12.28",
            },
        ],
        "all_plugins": [{"id": "demo.plugin", "name": "Demo", "sha256": plugin_sha}],
        "wake_models": {},
        "roster": [
            {"id": "FID_LEADER", "name": "KS Living Room", "version": "2026.12.28", "address": "192.168.1.30", "port": 2324},
            {"id": "FID_OFFICE", "name": "KS Office Show", "version": "2026.12.28", "address": "192.168.1.41", "port": 2324},
        ],
        "dashboards": [{"doc": dash_home, "rev": dash_home_rev}],
    }
    r = await client.post(
        "/api/fleet/kiosk/leader/sync",
        json=sync_body,
        headers=_kiosk_headers("living-room", leader_ticket),
    )
    assert r.status == 200
    sync_out = await r.json()
    assert sync_out["ok"] is True and sync_out["missing_blobs"] == []
    leader_mark = sync_out["dashboards_at"]

    # Disconnect the physical leader completely to verify offline resilience.
    await leader_ws.close()

    # Follower pulls settings, plugin blob and Native Dashboards while leader is offline.
    r = await client.post(
        "/api/fleet/kiosk/follower/status",
        json={"fleet_id": "FID_OFFICE", "report": {"version": "2026.12.28", "appliedRevision": None, "dirty": False}},
        headers=_kiosk_headers("office-show", follower_ticket),
    )
    assert r.status == 200
    fdata = (await r.json())["data"]
    assert fdata["role"] == "follower"
    assert fdata["apply"]["settings"] == {"screensaver.mode": "clock"}
    assert fdata["apply"]["dashboards"] == [dash_home]

    blob_r = await client.get(
        f"/api/fleet/kiosk/blobs/{plugin_sha}",
        headers=_kiosk_headers("office-show", follower_ticket),
    )
    assert blob_r.status == 200 and (await blob_r.read()) == plugin_bytes

    # Follower reports it is in sync -> next check needs no apply unless drifted.
    r = await client.post(
        "/api/fleet/kiosk/follower/status",
        json={"fleet_id": "FID_OFFICE", "report": {"version": "2026.12.28", "appliedRevision": "rev1", "dirty": False}},
        headers=_kiosk_headers("office-show", follower_ticket),
    )
    assert "apply" not in (await r.json())["data"]

    # Follower drifts locally -> Ground Control immediately resends apply to overwrite drift.
    r = await client.post(
        "/api/fleet/kiosk/follower/status",
        json={"fleet_id": "FID_OFFICE", "report": {"version": "2026.12.28", "appliedRevision": None, "dirty": True}},
        headers=_kiosk_headers("office-show", follower_ticket),
    )
    assert (await r.json())["data"]["apply"]["settings"] == {"screensaver.mode": "clock"}

    # Follower edits a Native Dashboard while the leader is offline.
    updated_home = {"id": "home", "path": "home", "title": "Home Updated", "views": [{"id": "v1"}]}
    r = await client.post(
        "/api/fleet/kiosk/dashboards",
        json={"fleet_id": "FID_OFFICE", "doc": updated_home, "base": dash_home_rev},
        headers=_kiosk_headers("office-show", follower_ticket),
    )
    assert r.status == 200
    saved_dash = (await r.json())["data"]
    assert saved_dash["doc"]["title"] == "Home Updated"

    # Stale base revision fails with 409 fleet_changed.
    r = await client.post(
        "/api/fleet/kiosk/dashboards",
        json={"fleet_id": "FID_OFFICE", "doc": updated_home, "base": dash_home_rev},
        headers=_kiosk_headers("office-show", follower_ticket),
    )
    assert r.status == 409 and "fleet_changed:" in (await r.json())["error"]

    # Leader reconnects later with its old dashboard mark -> GC preserves offline edits and returns newer_dashboards.
    leader_ws2, leader_ticket2 = await _connect_approved(
        client, "living-room", "KS Living Room", fleet_id="FID_LEADER", leader=True, backups=False,
    )
    r = await client.post(
        "/api/fleet/kiosk/leader/sync",
        json={**sync_body, "base_dashboards_mark": leader_mark},
        headers=_kiosk_headers("living-room", leader_ticket2),
    )
    res2 = await r.json()
    assert res2["ok"] is True
    assert res2["newer_dashboards"]["docs"][0]["title"] == "Home Updated"

    await leader_ws2.close()
    await follower_ws.close()


async def test_leader_promotion_and_old_leader_step_down(client):
    leader_ws, leader_ticket = await _connect_approved(
        client, "living-room", "KS Living Room", fleet_id="FID_30", leader=True, backups=False,
    )
    entrance_ws, entrance_ticket = await _connect_approved(
        client, "entrance", "KS Entrance", fleet_id="FID_31", leader=False, backups=False,
    )

    r = await client.post(
        "/api/fleet/kiosk/leader/sync",
        json={
            "fleet_id": "FID_30",
            "ks_version": "2026.12.28",
            "auto_update": False,
            "master_settings": {"screensaver.mode": "immich"},
            "profiles": [{"id": "default", "name": "Default", "categories": ["Screensaver"]}],
            "profile_payloads": {"default": {"revision": "r1", "settings": {"screensaver.mode": "immich"}}},
            "followers": [{"id": "FID_31", "name": "KS Entrance", "address": "192.168.1.31", "port": 2324, "token": "t31"}],
            "dashboards": [],
        },
        headers=_kiosk_headers("living-room", leader_ticket),
    )
    assert r.status == 200
    await leader_ws.close()

    # Promote Entrance to fleet leader from the Ground Control web UI API.
    r = await client.post("/api/fleet/promote", json={"device_id": "entrance"}, headers=GOOD)
    assert r.status == 200
    msg = await receive(entrance_ws, "fleet_promote")
    assert msg["fleet_id"] == "FID_31"

    r = await client.get(
        "/api/fleet/kiosk/leader/promote",
        headers=_kiosk_headers("entrance", entrance_ticket),
    )
    assert r.status == 200
    bundle = (await r.json())["data"]
    assert bundle["master_settings"] == {"screensaver.mode": "immich"}
    assert bundle["followers"] == []

    # Old leader comes back online and tries to sync as leader -> stepped down without clobbering Entrance.
    old_ws, old_ticket = await _connect_approved(
        client, "living-room", "KS Living Room", fleet_id="FID_30", leader=True, backups=False,
    )
    r = await client.post(
        "/api/fleet/kiosk/leader/sync",
        json={"fleet_id": "FID_30", "ks_version": "2026.12.28", "master_settings": {"screensaver.mode": "clock"}},
        headers=_kiosk_headers("living-room", old_ticket),
    )
    out = await r.json()
    assert out["ok"] is False and out["step_down"] is True and out["leader_name"] == "KS Entrance"
    step_msg = await receive(old_ws, "fleet_step_down")
    assert step_msg["leader_device_id"] == "entrance"

    await old_ws.close()
    await entrance_ws.close()


async def test_automatic_and_manual_kiosk_backups_and_archive_inclusion(client):
    ws, ticket = await _connect_approved(
        client, "tablet-s8", "KS Test Tablet", fleet_id="FID_5", leader=False, sync=False, backups=True,
    )
    # Initial connection with automatic_backups on triggers an immediate overdue automatic backup request.
    req = await receive(ws, "fleet_backup_request")
    assert req["kind"] == "automatic"

    r = await client.patch("/api/fleet/settings", json={"keep_backups": 2, "interval_hours": 12}, headers=GOOD)
    assert r.status == 200 and (await r.json())["config"]["keep_backups"] == 2

    # Upload 3 automatic backups and 1 manual backup -> only newest 2 automatic + the manual backup stay.
    for i in range(3):
        r = await client.post(
            "/api/fleet/kiosk/backup",
            json={
                "kind": "automatic",
                "version": "2026.12.28",
                "config": {"kind": "kiosk-satellite-config", "deviceName": "KS Test Tablet", "seq": i},
            },
            headers=_kiosk_headers("tablet-s8", ticket),
        )
        assert r.status == 200

    # Trigger manual backup from Web UI API.
    r = await client.post("/api/kiosks/tablet-s8/backups", json={}, headers=GOOD)
    assert r.status == 202
    manual_req = await receive(ws, "fleet_backup_request")
    assert manual_req["kind"] == "manual"

    r = await client.post(
        "/api/fleet/kiosk/backup",
        json={
            "kind": "manual",
            "version": "2026.12.28",
            "config": {"kind": "kiosk-satellite-config", "deviceName": "KS Test Tablet", "seq": 99},
        },
        headers=_kiosk_headers("tablet-s8", ticket),
    )
    assert r.status == 200

    r = await client.get("/api/kiosks/tablet-s8/backups", headers=GOOD)
    assert r.status == 200
    backups = (await r.json())["backups"]
    assert len(backups) == 3
    assert sum(1 for b in backups if b["kind"] == "automatic") == 2
    assert sum(1 for b in backups if b["kind"] == "manual") == 1

    # Download and verify content.
    newest = backups[0]["name"]
    dl = await client.get(f"/api/kiosks/tablet-s8/backups/{newest}", headers=GOOD)
    assert dl.status == 200
    assert (await dl.json())["seq"] == 99

    # Verify Ground Control's main ZIP backup includes kiosk_backups/.
    vm = client.app[VM]
    zip_name = await vm.run(vm.backups.create, "manual")
    zip_path = vm.backups.path(zip_name)
    assert zip_path is not None
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        assert any(n.startswith("kiosk_backups/tablet-s8/kiosk-backup-") for n in names)

    # Delete one kiosk backup.
    del_r = await client.delete(f"/api/kiosks/tablet-s8/backups/{newest}", headers=GOOD)
    assert del_r.status == 204
    r2 = await client.get("/api/kiosks/tablet-s8/backups", headers=GOOD)
    assert len((await r2.json())["backups"]) == 2

    await ws.close()


async def test_multiple_independent_fleets_display_and_headless(client):
    # Fleet 1: Wall tablets / displays
    disp_leader_ws, disp_leader_tkt = await _connect_approved(
        client, "living-room", "KS Living Room", fleet_id="FID_DISP_L", leader=True, backups=False,
    )
    disp_fol_ws, disp_fol_tkt = await _connect_approved(
        client, "office-show", "KS Office Show", fleet_id="FID_DISP_F", leader=False, backups=False,
    )

    # Fleet 2: Headless Echo Dots
    dot_leader_ws, dot_leader_tkt = await _connect_approved(
        client, "dot-kitchen", "KS Echo Dot Kitchen", fleet_id="FID_DOT_L", leader=True, backups=False,
    )
    dot_fol_ws, dot_fol_tkt = await _connect_approved(
        client, "dot-bedroom", "KS Echo Dot Bedroom", fleet_id="FID_DOT_F", leader=False, backups=False,
    )
    spare_ws, _ = await _connect_approved(
        client, "dot-spare", "KS Echo Dot Spare", fleet_id="FID_DOT_S", leader=False, backups=False,
    )

    dash_home = {"id": "home", "path": "home", "title": "Wall Home", "views": []}
    r1 = await client.post(
        "/api/fleet/kiosk/leader/sync",
        json={
            "fleet_id": "FID_DISP_L",
            "ks_version": "2026.12.28",
            "auto_update": True,
            "master_settings": {"screensaver.mode": "immich"},
            "profiles": [{"id": "default", "name": "Default", "categories": ["Screensaver"], "nativeDashboards": True}],
            "profile_payloads": {
                "default": {
                    "revision": "disp_r1",
                    "settings": {"screensaver.mode": "immich"},
                    "plugins": [],
                    "share_dashboards": True,
                    "sync_wake_models": False,
                },
            },
            "followers": [{"id": "FID_DISP_F", "name": "KS Office Show", "address": "192.168.1.41", "port": 2324, "token": "t_disp"}],
            "dashboards": [{"doc": dash_home, "rev": dashboard_rev(dash_home)}],
        },
        headers=_kiosk_headers("living-room", disp_leader_tkt),
    )
    assert r1.status == 200
    out1 = await r1.json()
    assert out1["ok"] is True

    # Second leader syncs its own headless fleet without stepping down or colliding with Display Fleet.
    r2 = await client.post(
        "/api/fleet/kiosk/leader/sync",
        json={
            "fleet_id": "FID_DOT_L",
            "ks_version": "2026.12.28",
            "auto_update": False,
            "master_settings": {"audio.mic_gain_db": 19},
            "profiles": [{"id": "default", "name": "Default", "categories": ["Audio"], "nativeDashboards": False}],
            "profile_payloads": {
                "default": {
                    "revision": "dot_r1",
                    "settings": {"audio.mic_gain_db": 19},
                    "plugins": [],
                    "share_dashboards": False,
                    "sync_wake_models": False,
                },
            },
            "followers": [{"id": "FID_DOT_F", "name": "KS Echo Dot Bedroom", "address": "192.168.1.44", "port": 2324, "token": "t_dot"}],
            "dashboards": [],
        },
        headers=_kiosk_headers("dot-kitchen", dot_leader_tkt),
    )
    assert r2.status == 200
    out2 = await r2.json()
    assert out2["ok"] is True
    assert out2["vault_id"] != out1["vault_id"]

    # Rename both fleets in Ground Control ("Wall tablets" and "Headless speakers").
    ren1 = await client.patch(f"/api/fleet/{out1['vault_id']}", json={"name": "Wall tablets"}, headers=GOOD)
    assert ren1.status == 200
    ren2 = await client.patch(f"/api/fleet/{out2['vault_id']}", json={"name": "Headless speakers"}, headers=GOOD)
    assert ren2.status == 200

    # Web UI sees both fleets with isolated followers, dashboards and promotable kiosks.
    pub = await (await client.get("/api/fleet", headers=GOOD)).json()
    assert len(pub["fleets"]) == 2
    by_vid = {fl["vault_id"]: fl for fl in pub["fleets"]}
    disp_fl = by_vid[out1["vault_id"]]
    dot_fl = by_vid[out2["vault_id"]]
    assert disp_fl["name"] == "Wall tablets"
    assert dot_fl["name"] == "Headless speakers"
    assert disp_fl["dashboards_count"] == 1
    assert dot_fl["dashboards_count"] == 0
    disp_promotable = {k["device_id"] for k in disp_fl["promotable_kiosks"]}
    dot_promotable = {k["device_id"] for k in dot_fl["promotable_kiosks"]}
    assert disp_promotable == {"office-show", "dot-spare"}
    assert dot_promotable == {"dot-bedroom", "dot-spare"}

    # Candidates requested by Headless leader show Display leader as leader and Display follower with human leader name.
    cands = (await (await client.get(
        "/api/fleet/kiosk/candidates",
        headers=_kiosk_headers("dot-kitchen", dot_leader_tkt),
    )).json())["data"]
    by_dev = {c["device_id"]: c for c in cands}
    assert "dot-bedroom" not in by_dev
    assert by_dev["living-room"]["leader"] is True
    assert by_dev["office-show"]["follows"] == "KS Living Room"
    assert by_dev["dot-spare"]["leader"] is False and by_dev["dot-spare"]["follows"] is None

    # Each follower receives only its own fleet's settings.
    f_disp = (await (await client.post(
        "/api/fleet/kiosk/follower/status",
        json={"fleet_id": "FID_DISP_F", "report": {"version": "2026.12.28", "appliedRevision": None, "dirty": False}},
        headers=_kiosk_headers("office-show", disp_fol_tkt),
    )).json())["data"]
    assert f_disp["apply"]["settings"] == {"screensaver.mode": "immich"}
    assert len(f_disp["apply"]["dashboards"]) == 1

    f_dot = (await (await client.post(
        "/api/fleet/kiosk/follower/status",
        json={"fleet_id": "FID_DOT_F", "report": {"version": "2026.12.28", "appliedRevision": None, "dirty": False}},
        headers=_kiosk_headers("dot-bedroom", dot_fol_tkt),
    )).json())["data"]
    assert f_dot["apply"]["settings"] == {"audio.mic_gain_db": 19}
    assert "dashboards" not in f_dot["apply"]

    # Cross-fleet promotion is refused (office-show cannot be promoted to lead Headless fleet).
    bad_promo = await client.post(
        "/api/fleet/promote",
        json={"device_id": "office-show", "vault_id": out2["vault_id"]},
        headers=GOOD,
    )
    assert bad_promo.status == 409

    # Promoting dot-bedroom in Headless fleet steps down dot-kitchen while leaving living-room untouched.
    await dot_leader_ws.close()
    ok_promo = await client.post(
        "/api/fleet/promote",
        json={"device_id": "dot-bedroom", "vault_id": out2["vault_id"]},
        headers=GOOD,
    )
    assert ok_promo.status == 200
    promo_msg = await receive(dot_fol_ws, "fleet_promote")
    assert promo_msg["vault_id"] == out2["vault_id"]

    # Display leader continues syncing normally without interference.
    r1_again = await client.post(
        "/api/fleet/kiosk/leader/sync",
        json={"fleet_id": "FID_DISP_L", "ks_version": "2026.12.28", "master_settings": {"screensaver.mode": "clock"}},
        headers=_kiosk_headers("living-room", disp_leader_tkt),
    )
    assert (await r1_again.json())["ok"] is True

    # Disbanding Headless fleet leaves Display fleet active and notifies offline/former headless followers on check-in.
    disb = await client.post(
        "/api/fleet/kiosk/leader/disband",
        json={"fleet_id": "FID_DOT_F"},
        headers=_kiosk_headers("dot-bedroom", dot_fol_tkt),
    )
    assert disb.status == 200
    pub_after = await (await client.get("/api/fleet", headers=GOOD)).json()
    assert len(pub_after["fleets"]) == 1
    assert pub_after["fleets"][0]["vault_id"] == out1["vault_id"]

    removed_check = (await (await client.post(
        "/api/fleet/kiosk/follower/status",
        json={"fleet_id": "FID_DOT_S", "follows_id": "FID_DOT_L"},
        headers=_kiosk_headers("dot-spare", (await _connect_approved(
            client, "dot-spare", "KS Echo Dot Spare", fleet_id="FID_DOT_S", leader=False, backups=False,
        ))[1]),
    )).json())["data"]
    assert removed_check["removed"] is True

    await disp_leader_ws.close()
    await disp_fol_ws.close()
    await dot_fol_ws.close()
    await spare_ws.close()


def test_legacy_single_fleet_migration(tmp_path):
    from ground_control.fleet import FleetStore, _write_json_atomic

    legacy_dir = tmp_path / "fleet"
    _write_json_atomic(legacy_dir / "state.json", {
        "envelope_version": 1,
        "fleet_id": "edd8d2865c666072",
        "leader_device_id": "edd8d2865c666072",
        "leader_fleet_id": "edd8d2865c666072",
        "leader_name": "KS Living Room Tablet",
        "ks_version": "2026.12.42",
        "followers": [{"id": "59643d286fad603b", "name": "KS Test Tablet", "token": "tok5"}],
    })
    _write_json_atomic(legacy_dir / "dashboards.json", {
        "run": "abc123",
        "n": 3,
        "order": ["home"],
        "items": {"home": {"doc": {"id": "home", "title": "Home"}, "rev": "1234567890ab"}},
    })

    store = FleetStore(tmp_path)
    assert not (legacy_dir / "state.json").exists()
    assert not (legacy_dir / "dashboards.json").exists()
    assert "edd8d2865c666072" in store.fleets
    migrated = store.fleets["edd8d2865c666072"]
    assert migrated["state"]["leader_name"] == "KS Living Room Tablet"
    assert len(migrated["dashboards"]["items"]) == 1


def test_admin_url():
    """The Admin URL first, then the certificate's name, then the address the kiosk connects from."""
    known = {"id": "A", "address": "192.168.1.30", "port": 2324}
    assert admin_url(None) is None
    assert admin_url(None, "192.168.1.9") == "http://192.168.1.9:2324"
    assert admin_url(known) == "http://192.168.1.30:2324"
    assert admin_url({**known, "port": 8080}, "192.168.1.31") == "http://192.168.1.31:8080"
    assert admin_url({**known, "tls": True}) == "https://192.168.1.30:2324"
    assert admin_url({**known, "tls": True, "dnsName": "hall.example.com"}) == "https://hall.example.com:2324"
    assert admin_url({**known, "dnsName": "hall.example.com"}) == "http://192.168.1.30:2324"
    assert admin_url({**known, "adminUrl": "https://hall.example.com"}, "192.168.1.31") == "https://hall.example.com"
    assert admin_url(None, "fd00::5") == "http://[fd00::5]:2324"
    # It ends up in a link, so anything that is not a plain web address is left out.
    for bad in ("javascript:alert(1)", "https://a.b/path", "https://user@a.b", "https://a.b\nx", "//a.b"):
        assert admin_url({**known, "adminUrl": bad}) == "http://192.168.1.30:2324"
    assert admin_url({**known, "port": True}) == "http://192.168.1.30:2324"
    assert admin_url({"address": "nope", "port": 2324}) is None


async def test_admin_url_of_kiosks_and_fleet_members(client, monkeypatch):
    monkeypatch.setattr(server, "_kiosk_address", lambda request: "192.168.1.77")
    leader_ws, ticket = await _connect_approved(client, "ks-leader", "Leader", fleet_id="FID_L", leader=True)
    alone_ws, _ = await _connect_approved(client, "ks-alone", "Alone")
    r = await client.post("/api/fleet/kiosk/leader/sync", headers=_kiosk_headers("ks-leader", ticket), json={
        "fleet_id": "FID_L", "ks_version": "2026.12.28", "master_settings": {}, "profiles": [], "profile_payloads": {},
        "followers": [{"id": "FID_F", "name": "Follower", "address": "192.168.1.41", "port": 2325, "token": "t"}],
        "roster": [{"id": "FID_L", "name": "Leader", "address": "192.168.1.77", "port": 2324, "tls": True},
                   {"id": "FID_F", "name": "Follower", "address": "192.168.1.41", "port": 2325}]})
    assert r.status == 200
    urls = {k["device_id"]: k["admin_url"] for k in (await (await client.get("/api/kiosks", headers=GOOD)).json())["kiosks"]}
    assert urls == {"ks-leader": "https://192.168.1.77:2324", "ks-alone": "http://192.168.1.77:2324"}
    fleet = (await (await client.get("/api/fleet", headers=GOOD)).json())["fleets"][0]
    assert fleet["leader"]["admin_url"] == "https://192.168.1.77:2324"
    # Not connected to this Ground Control, but its leader knows where it is.
    assert [f["admin_url"] for f in fleet["followers"]] == ["http://192.168.1.41:2325"]
    await leader_ws.close()
    await alone_ws.close()


def test_kiosk_address(monkeypatch):
    from aiohttp.test_utils import make_mocked_request

    def seen(remote, headers=None):
        request = make_mocked_request("GET", "/api/kiosk", headers=headers or {})
        return server._kiosk_address(request.clone(remote=remote))

    monkeypatch.setattr(server, "_default_gateway", lambda: "172.17.0.1")
    assert seen("192.168.1.30") == "192.168.1.30"
    assert seen("::ffff:192.168.1.30") == "192.168.1.30"
    assert seen("172.17.0.1") == ""  # a published Docker port
    assert seen("127.0.0.1") == ""
    assert seen("fe80::1") == ""
    assert seen("192.168.1.2", {"X-Forwarded-For": "192.168.1.30"}) == ""
