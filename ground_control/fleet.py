"""Fleet Management on Ground Control: Settings Sync and Automatic Backups.

Settings Sync keeps an opaque copy of each leader kiosk's settings snapshot,
profiles, follower payloads, Native Dashboards and binary blobs (plugin ZIPs,
custom wake word models and uploaded APKs). Multiple independent fleets can
run side by side on the same Ground Control instance, such as one fleet for
wall tablets and a second fleet for headless speakers. Followers sync against
Ground Control and save Native Dashboard edits even while their leader kiosk is
offline. Promoting another connected kiosk in the web UI transfers leadership
of that fleet without re-inviting its followers and steps the previous leader
down if it reconnects.

Automatic Backups asks each opted-in kiosk for a full configuration export on
the configured interval and keeps the most recent automatic backups per kiosk.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
import hashlib
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import secrets
import shutil
import threading
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .hub import Hub, Kiosk

_LOG = logging.getLogger(__name__)

INTERVAL_CHOICES = (12, 24, 72, 168)
DEFAULT_INTERVAL_HOURS = 24
DEFAULT_KEEP_BACKUPS = 7
MAX_KEEP_BACKUPS = 30
MAX_BLOB_BYTES = 250 * 1024 * 1024
BLOB_GRACE_S = 1800.0
CHECK_EVERY_S = 60.0
BACKUP_COOLDOWN_S = 300.0
AUTO_UPDATE_FIRST_WAIT_S = 900.0
AUTO_UPDATE_MAX_WAIT_S = 12 * 3600.0

_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_REV12 = re.compile(r"^[a-f0-9]{12}$")
_BACKUP_NAME = re.compile(r"^kiosk-backup-(automatic|manual)-(\d{8}T\d{6})Z\.json$")
_SAFE_SLUG = re.compile(r"[^a-z0-9-]+")
_SAFE_ID = re.compile(r"[^a-zA-Z0-9._-]+")
_HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)*[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", re.I)
_ADMIN_ORIGIN = re.compile(rf"https?://{_HOST.pattern}(?::\d{{1,5}})?/?", re.I)
ADMIN_PORT = 2324
"""Kiosk Satellite's remote admin, unless its Server port was changed."""


class FleetError(Exception):
    """A fleet operation could not run."""


class FleetDashboardError(Exception):
    """Why a Native Dashboard save or delete was refused."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"fleet_{code}: {detail}")
        self.code = code
        self.detail = detail


def version_name(version: str) -> str:
    return (version or "").split("+")[0].strip()


def is_newer(a: str, b: str) -> bool:
    def nums(v: str) -> list[int]:
        return [int(m.group(0)) for m in list(re.finditer(r"\d+", version_name(v)))[:3]]

    ra, rb = nums(a), nums(b)
    for i in range(3):
        xa = ra[i] if i < len(ra) else 0
        xb = rb[i] if i < len(rb) else 0
        if xa != xb:
            return xa > xb
    return False


def admin_url(known: dict[str, Any] | None, address: str = "") -> str | None:
    """Where a kiosk's remote admin opens. ``known`` is what its fleet says about it and ``address`` where
    it last connected from. Its Admin URL comes first, as in Kiosk Satellite's own kiosk switcher."""
    known = known or {}
    own = str(known.get("adminUrl") or "").strip()
    if len(own) <= 240 and _ADMIN_ORIGIN.fullmatch(own):
        return own.rstrip("/")
    tls = known.get("tls") is True
    dns = str(known.get("dnsName") or "")
    try:
        ip = ipaddress.ip_address(address or str(known.get("address") or ""))
        host = f"[{ip}]" if ip.version == 6 else str(ip)
    except ValueError:
        host = ""
    if tls and _HOST.fullmatch(dns):
        # A certificate for a name is not valid for the IP address.
        host = dns
    if not host:
        return None
    port = known.get("port")
    if type(port) is not int or not 0 < port < 65536:
        port = ADMIN_PORT
    return f"{'https' if tls else 'http'}://{host}:{port}"


def dashboard_rev(doc: dict[str, Any]) -> str:
    encoded = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:12]


def unique_dashboard_path(base: str, taken: set[str]) -> str:
    clean = _SAFE_SLUG.sub("-", (base or "dashboard").strip().lower()).strip("-") or "dashboard"
    if clean not in taken:
        return clean
    i = 2
    while f"{clean}-{i}" in taken:
        i += 1
    return f"{clean}-{i}"


def _clean_vault_id(raw: str) -> str:
    cleaned = _SAFE_ID.sub("_", (raw or "").strip()).strip("._-")
    return cleaned[:80] or secrets.token_hex(8)


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.part")
    payload = json.dumps(data, ensure_ascii=False)
    with tmp.open("w", encoding="utf-8") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        _LOG.warning("could not read %s: %s", path, err)
        return default


class FleetStore:
    def __init__(
        self,
        data_dir: Path,
        saved_settings: Any = None,
        save_settings: Callable[[dict[str, Any]], None] = lambda s: None,
    ) -> None:
        self.data_dir = data_dir
        self.fleet_dir = data_dir / "fleet"
        self.fleets_dir = self.fleet_dir / "fleets"
        self.meta_file = self.fleet_dir / "meta.json"
        self.blobs_dir = self.fleet_dir / "blobs"
        self.kiosk_backups_dir = data_dir / "kiosk_backups"
        self._lock = threading.RLock()
        self._save_settings = save_settings
        self.config = self._checked_config(saved_settings if isinstance(saved_settings, dict) else {})
        self.disbanded_fleet_ids: set[str] = set()
        self.fleets: dict[str, dict[str, Any]] = {}
        self._load_all_fleets()
        self._backup_asked_at: dict[str, float] = {}
        self._update_tries: dict[str, tuple[str, int, float]] = {}
        self._timer: asyncio.Task[None] | None = None

    # ── settings ──────────────────────────────────────────────────────────

    def _checked_config(self, raw: dict[str, Any], base: dict[str, Any] | None = None) -> dict[str, Any]:
        cur = dict(base or {"auto_backups": True, "interval_hours": DEFAULT_INTERVAL_HOURS,
                            "keep_backups": DEFAULT_KEEP_BACKUPS})
        if "auto_backups" in raw:
            cur["auto_backups"] = bool(raw["auto_backups"])
        if "interval_hours" in raw:
            hours = int(raw["interval_hours"])
            if hours not in INTERVAL_CHOICES:
                raise ValueError(f"interval_hours must be one of {', '.join(str(x) for x in INTERVAL_CHOICES)}")
            cur["interval_hours"] = hours
        if "keep_backups" in raw:
            keep = int(raw["keep_backups"])
            if not 1 <= keep <= MAX_KEEP_BACKUPS:
                raise ValueError(f"keep_backups must be 1 to {MAX_KEEP_BACKUPS}")
            cur["keep_backups"] = keep
        return cur

    def update_config(self, values: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.config = self._checked_config(values, self.config)
            saved = dict(self.config)
        self._save_settings(saved)
        return saved

    # ── multi-fleet persistence ───────────────────────────────────────────

    def _vault_dir(self, vault_id: str) -> Path:
        return self.fleets_dir / vault_id

    def _empty_state(self, vault_id: str = "") -> dict[str, Any]:
        return {
            "envelope_version": 1,
            "vault_id": vault_id,
            "fleet_name": "",
            "fleet_id": "",
            "past_fleet_ids": [],
            "superseded_leaders": [],
            "leader_device_id": "",
            "leader_fleet_id": "",
            "leader_name": "",
            "ks_version": "",
            "updated_at": 0.0,
            "auto_update": False,
            "master_settings": {},
            "profiles": [],
            "profile_payloads": {},
            "followers": [],
            "all_plugins": [],
            "wake_models": {},
            "roster": [],
            "leader_dashboards_at": None,
            "pending_promotion_for": "",
            "pending_apk": None,
            "follower_reports": {},
        }

    def _parse_state(self, raw: Any, vault_id: str) -> dict[str, Any]:
        base = self._empty_state(vault_id)
        if not isinstance(raw, dict):
            return base
        for k in base:
            if k == "vault_id":
                continue
            if k in raw and type(raw[k]) is type(base[k]):
                base[k] = raw[k]
            elif k in ("leader_dashboards_at", "pending_apk") and isinstance(raw.get(k), dict):
                base[k] = raw[k]
        base["past_fleet_ids"] = [str(x) for x in base["past_fleet_ids"] if isinstance(x, str) and x]
        base["superseded_leaders"] = [str(x) for x in base["superseded_leaders"] if isinstance(x, str) and x]
        return base

    def _empty_dashboards(self) -> dict[str, Any]:
        return {"run": secrets.token_hex(8), "n": 0, "order": [], "items": {}}

    def _parse_dashboards(self, raw: Any) -> dict[str, Any]:
        if not isinstance(raw, dict) or not isinstance(raw.get("items"), dict):
            return self._empty_dashboards()
        run = str(raw.get("run") or secrets.token_hex(8))
        n = int(raw.get("n") or 0)
        items: dict[str, dict[str, Any]] = {}
        for doc_id, entry in raw["items"].items():
            if isinstance(doc_id, str) and isinstance(entry, dict) and isinstance(entry.get("doc"), dict):
                rev = str(entry.get("rev") or "")
                items[doc_id] = {
                    "doc": entry["doc"],
                    "rev": rev if _REV12.match(rev) else dashboard_rev(entry["doc"]),
                }
        order = [i for i in (raw.get("order") or []) if isinstance(i, str) and i in items]
        for doc_id in items:
            if doc_id not in order:
                order.append(doc_id)
        return {"run": run, "n": n, "order": order, "items": items}

    def _load_all_fleets(self) -> None:
        meta = _read_json(self.meta_file, {})
        if isinstance(meta, dict) and isinstance(meta.get("disbanded_fleet_ids"), list):
            self.disbanded_fleet_ids = {
                str(x) for x in meta["disbanded_fleet_ids"] if isinstance(x, str) and x
            }

        # Migrate legacy single-fleet files (data/fleet/state.json & dashboards.json) if present.
        legacy_state_file = self.fleet_dir / "state.json"
        legacy_dash_file = self.fleet_dir / "dashboards.json"
        if legacy_state_file.is_file():
            raw_state = _read_json(legacy_state_file, None)
            if isinstance(raw_state, dict) and raw_state.get("leader_device_id"):
                vid = _clean_vault_id(str(raw_state.get("fleet_id") or raw_state["leader_device_id"]))
                state = self._parse_state(raw_state, vid)
                dash = self._parse_dashboards(_read_json(legacy_dash_file, None))
                vdir = self._vault_dir(vid)
                _write_json_atomic(vdir / "state.json", state)
                _write_json_atomic(vdir / "dashboards.json", dash)
            legacy_state_file.unlink(missing_ok=True)
            legacy_dash_file.unlink(missing_ok=True)

        self.fleets.clear()
        if not self.fleets_dir.is_dir():
            return
        for folder in sorted(self.fleets_dir.iterdir()):
            if not folder.is_dir():
                continue
            vid = _clean_vault_id(folder.name)
            if vid != folder.name:
                continue
            state = self._parse_state(_read_json(folder / "state.json", None), vid)
            if not state["leader_device_id"]:
                continue
            dash = self._parse_dashboards(_read_json(folder / "dashboards.json", None))
            self.fleets[vid] = {"state": state, "dashboards": dash}

    def _save_meta(self) -> None:
        _write_json_atomic(self.meta_file, {"disbanded_fleet_ids": sorted(self.disbanded_fleet_ids)})

    def _save_vault_state(self, entry: dict[str, Any]) -> None:
        vid = entry["state"]["vault_id"]
        _write_json_atomic(self._vault_dir(vid) / "state.json", entry["state"])

    def _save_vault_dashboards(self, entry: dict[str, Any]) -> None:
        vid = entry["state"]["vault_id"]
        _write_json_atomic(self._vault_dir(vid) / "dashboards.json", entry["dashboards"])

    def _alloc_vault_id(self, preferred: str) -> str:
        base = _clean_vault_id(preferred)
        if base not in self.fleets:
            return base
        i = 2
        while f"{base}-{i}" in self.fleets:
            i += 1
        return f"{base}-{i}"

    @staticmethod
    def _dashboards_mark(dash: dict[str, Any]) -> dict[str, Any]:
        return {"run": dash["run"], "n": dash["n"]}

    @staticmethod
    def _dashboard_docs(dash: dict[str, Any]) -> list[dict[str, Any]]:
        items = dash["items"]
        return [items[i]["doc"] for i in dash["order"] if i in items]

    def has_fleet(self) -> bool:
        with self._lock:
            return bool(self.fleets)

    def rename_fleet(self, vault_id: str, name: str) -> bool:
        with self._lock:
            entry = self.fleets.get(vault_id)
            if entry is None:
                return False
            entry["state"]["fleet_name"] = name.strip()[:80]
            self._save_vault_state(entry)
            return True

    def clear_fleet(self, vault_id: str | None = None) -> bool:
        with self._lock:
            if vault_id:
                entry = self.fleets.pop(vault_id, None)
                if entry is None:
                    return False
                shutil.rmtree(self._vault_dir(vault_id), ignore_errors=True)
                return True
            self.fleets.clear()
            self.disbanded_fleet_ids.clear()
            self._update_tries.clear()
            if self.fleet_dir.is_dir():
                shutil.rmtree(self.fleet_dir, ignore_errors=True)
            return True

    # ── lookup helpers across fleets ──────────────────────────────────────

    def _resolve_fleet_id(self, kiosk: Kiosk, explicit: Any = None) -> str:
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
        return kiosk.fleet_id or kiosk.device_id

    def _entry_led_by(self, device_id: str) -> dict[str, Any] | None:
        for entry in self.fleets.values():
            if entry["state"]["leader_device_id"] == device_id:
                return entry
        return None

    def fleet_led_by(self, device_id: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._entry_led_by(device_id)
            return dict(entry["state"]) if entry is not None else None

    def pending_promotion_for_device(self, device_id: str) -> dict[str, str] | None:
        with self._lock:
            entry = self._entry_led_by(device_id)
            if entry is None:
                return None
            st = entry["state"]
            if st.get("pending_promotion_for") == device_id:
                return {"vault_id": st["vault_id"], "fleet_id": st["fleet_id"]}
            return None

    def observe_kiosk(self, kiosk: Kiosk) -> None:
        """Clear superseded-leader tombstones once an old leader has stepped down."""
        if (kiosk.features or {}).get("fleet_leader") is True:
            return
        with self._lock:
            for entry in self.fleets.values():
                sup = entry["state"]["superseded_leaders"]
                if kiosk.device_id in sup:
                    sup.remove(kiosk.device_id)
                    self._save_vault_state(entry)

    def superseded_step_down(self, kiosk: Kiosk) -> dict[str, str] | None:
        """If this kiosk still has Lead this fleet on for a fleet whose leader was replaced, return step-down info."""
        if (kiosk.features or {}).get("fleet_leader") is not True:
            return None
        with self._lock:
            if self._entry_led_by(kiosk.device_id) is not None:
                return None
            for entry in self.fleets.values():
                st = entry["state"]
                if kiosk.device_id in st["superseded_leaders"] and st["leader_device_id"] != kiosk.device_id:
                    return {
                        "leader_device_id": st["leader_device_id"],
                        "leader_name": st["leader_name"],
                    }
            return None

    @staticmethod
    def _find_follower_in_state(
        st: dict[str, Any],
        kiosk: Kiosk,
        follower_fid: str,
        bind_device: bool = True,
    ) -> dict[str, Any] | None:
        for f in st["followers"]:
            if not isinstance(f, dict):
                continue
            if str(f.get("id")) == follower_fid or (
                kiosk.device_id and str(f.get("device_id") or "") == kiosk.device_id
            ):
                if bind_device and kiosk.device_id:
                    f["device_id"] = kiosk.device_id
                return f
        return None

    @staticmethod
    def _matches_fleet_id(st: dict[str, Any], fid: str) -> bool:
        if not fid:
            return False
        return fid == st["fleet_id"] or fid == st["vault_id"] or fid in st["past_fleet_ids"]

    def _match_follower_fleet(
        self,
        kiosk: Kiosk,
        follower_fid: str,
        follows_id: str = "",
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Locate the (fleet_entry, follower_dict) for a non-leader kiosk across all fleets."""
        # 1. Explicit follows_id matching a fleet where the kiosk is an active or invited follower.
        if follows_id:
            for entry in self.fleets.values():
                st = entry["state"]
                if self._matches_fleet_id(st, follows_id):
                    f = self._find_follower_in_state(st, kiosk, follower_fid)
                    if f is not None and (f.get("token") or f.get("invite")):
                        return entry, f

        # 2. Active accepted follower (has token) in any fleet (e.g. right after leader failover).
        for entry in self.fleets.values():
            f = self._find_follower_in_state(entry["state"], kiosk, follower_fid)
            if f is not None and f.get("token"):
                return entry, f

        # 3. Pending invitation in any fleet (most recently updated fleet wins if >1).
        invited: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
        for entry in self.fleets.values():
            f = self._find_follower_in_state(entry["state"], kiosk, follower_fid)
            if f is not None and f.get("invite"):
                invited.append((float(entry["state"].get("updated_at") or 0.0), entry, f))
        if invited:
            invited.sort(key=lambda x: x[0], reverse=True)
            return invited[0][1], invited[0][2]

        # 4. follows_id points to a known fleet on Ground Control where this kiosk was removed or left.
        if follows_id:
            for entry in self.fleets.values():
                st = entry["state"]
                if self._matches_fleet_id(st, follows_id):
                    f = self._find_follower_in_state(st, kiosk, follower_fid)
                    return entry, f

        # 5. Declined or left record in any fleet.
        for entry in self.fleets.values():
            f = self._find_follower_in_state(entry["state"], kiosk, follower_fid)
            if f is not None:
                return entry, f

        return None, None

    def fleet_for_follower(self, kiosk: Kiosk, follower_fid: str) -> dict[str, Any] | None:
        """Return state copy of the fleet this kiosk actively follows or is invited to, if any."""
        with self._lock:
            for entry in self.fleets.values():
                f = self._find_follower_in_state(entry["state"], kiosk, follower_fid, bind_device=False)
                if f is not None and (f.get("token") or f.get("invite")):
                    return dict(entry["state"])
            return None

    def fleet_member_device_ids(
        self,
        hub: Hub,
        vault_id: str | None = None,
        extra_fids: Iterable[str] = (),
    ) -> set[str]:
        """Device IDs in ``hub`` belonging to ``vault_id`` (or all fleets when ``vault_id`` is None)."""
        with self._lock:
            entries = (
                [self.fleets[vault_id]]
                if vault_id and vault_id in self.fleets
                else list(self.fleets.values())
            )
            by_fid = {(k.fleet_id or k.device_id): k.device_id for k in hub.kiosks.values()}
            out: set[str] = set()
            for entry in entries:
                st = entry["state"]
                if st["leader_device_id"]:
                    out.add(st["leader_device_id"])
                for f in st["followers"]:
                    if not isinstance(f, dict):
                        continue
                    dev_id = str(f.get("device_id") or "")
                    if dev_id and dev_id in hub.kiosks:
                        out.add(dev_id)
                    fid = str(f.get("id") or "")
                    if fid in by_fid:
                        out.add(by_fid[fid])
            for fid in extra_fids:
                if fid in by_fid:
                    out.add(by_fid[fid])
                elif fid in hub.kiosks:
                    out.add(fid)
            return out

    # ── blobs (shared content-addressed pool across all fleets) ───────────

    def valid_sha256(self, sha256_hex: str) -> bool:
        return bool(_SHA256.match(sha256_hex or ""))

    def blob_path(self, sha256_hex: str) -> Path | None:
        if not self.valid_sha256(sha256_hex):
            return None
        path = self.blobs_dir / sha256_hex
        return path if path.is_file() else None

    def missing_blobs(self, hashes: Iterable[str]) -> list[str]:
        out = []
        for h in hashes:
            if isinstance(h, str) and self.valid_sha256(h) and not (self.blobs_dir / h).is_file():
                out.append(h)
        return sorted(set(out))

    def put_blob(self, sha256_hex: str, data: bytes) -> None:
        if not self.valid_sha256(sha256_hex):
            raise ValueError("sha256 must be a 64-character lowercase hex digest")
        if len(data) > MAX_BLOB_BYTES:
            raise ValueError("blob exceeds maximum size")
        actual = hashlib.sha256(data).hexdigest()
        if actual != sha256_hex:
            raise ValueError("blob SHA-256 does not match")
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        target = self.blobs_dir / sha256_hex
        if target.is_file():
            return
        tmp = self.blobs_dir / f"{sha256_hex}.{secrets.token_hex(4)}.part"
        try:
            with tmp.open("wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)

    @staticmethod
    def _state_blobs(st: dict[str, Any]) -> set[str]:
        refs: set[str] = set()
        for p in st.get("all_plugins") or ():
            if isinstance(p, dict) and isinstance(p.get("sha256"), str):
                refs.add(p["sha256"])
        for payload in (st.get("profile_payloads") or {}).values():
            if isinstance(payload, dict):
                for p in payload.get("plugins") or ():
                    if isinstance(p, dict) and isinstance(p.get("sha256"), str):
                        refs.add(p["sha256"])
        for h in (st.get("wake_models") or {}).values():
            if isinstance(h, str):
                refs.add(h)
        apk = st.get("pending_apk")
        if isinstance(apk, dict) and isinstance(apk.get("sha256"), str):
            refs.add(apk["sha256"])
        return refs

    def _referenced_blobs(self) -> set[str]:
        refs: set[str] = set()
        for entry in self.fleets.values():
            refs |= self._state_blobs(entry["state"])
        return refs

    def gc_blobs(self) -> None:
        if not self.blobs_dir.is_dir():
            return
        with self._lock:
            keep = self._referenced_blobs()
        cutoff = time.time() - BLOB_GRACE_S
        for path in self.blobs_dir.iterdir():
            if path.suffix == ".part":
                try:
                    if path.stat().st_mtime < cutoff:
                        path.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            if path.name in keep:
                continue
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink(missing_ok=True)
            except OSError:
                pass

    # ── leader sync, disband & promotion ──────────────────────────────────

    def leader_sync(self, kiosk: Kiosk, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            # Did another kiosk replace this leader while it was offline?
            for other in self.fleets.values():
                ost = other["state"]
                if kiosk.device_id in ost["superseded_leaders"] and ost["leader_device_id"] != kiosk.device_id:
                    return {
                        "ok": False,
                        "step_down": True,
                        "leader_device_id": ost["leader_device_id"],
                        "leader_name": ost["leader_name"],
                    }

            leader_fid = self._resolve_fleet_id(kiosk, body.get("fleet_id"))
            entry = self._entry_led_by(kiosk.device_id)
            if entry is None:
                vid = self._alloc_vault_id(leader_fid)
                entry = {
                    "state": self._empty_state(vid),
                    "dashboards": self._empty_dashboards(),
                }
                self.fleets[vid] = entry

            if leader_fid in self.disbanded_fleet_ids:
                self.disbanded_fleet_ids.discard(leader_fid)
                self._save_meta()

            # A kiosk leading its own fleet cannot stay listed as a follower of another fleet.
            for other_vid, other in self.fleets.items():
                if other is entry:
                    continue
                ost = other["state"]
                before_len = len(ost["followers"])
                ost["followers"] = [
                    f for f in ost["followers"]
                    if not (
                        isinstance(f, dict)
                        and (str(f.get("id")) == leader_fid or str(f.get("device_id") or "") == kiosk.device_id)
                    )
                ]
                ost["follower_reports"].pop(leader_fid, None)
                if len(ost["followers"]) != before_len:
                    self._save_vault_state(other)

            st = entry["state"]
            dash = entry["dashboards"]
            vid = st["vault_id"]
            before_follower_sig = (
                st["ks_version"],
                st["auto_update"],
                {k: v.get("revision") for k, v in (st.get("profile_payloads") or {}).items() if isinstance(v, dict)},
                [
                    (f.get("id"), f.get("profile"), bool(f.get("token")), f.get("invite"), bool(f.get("declined")))
                    for f in st["followers"] if isinstance(f, dict)
                ],
                dict(st.get("wake_models") or {}),
                list(st.get("roster") or ()),
                self._dashboards_mark(dash),
            )
            ks_version = str(body.get("ks_version") or kiosk.version or "")
            if st["fleet_id"] and st["fleet_id"] != leader_fid and st["fleet_id"] not in st["past_fleet_ids"]:
                st["past_fleet_ids"].append(st["fleet_id"])
            st["leader_device_id"] = kiosk.device_id
            st["leader_fleet_id"] = leader_fid
            st["fleet_id"] = leader_fid
            st["leader_name"] = kiosk.name
            st["ks_version"] = ks_version
            st["updated_at"] = time.time()
            st["auto_update"] = body.get("auto_update") is True
            if kiosk.device_id in st["superseded_leaders"]:
                st["superseded_leaders"].remove(kiosk.device_id)
            if isinstance(body.get("master_settings"), dict):
                st["master_settings"] = body["master_settings"]
            if isinstance(body.get("profiles"), list):
                st["profiles"] = [p for p in body["profiles"] if isinstance(p, dict)]
            if isinstance(body.get("profile_payloads"), dict):
                st["profile_payloads"] = {
                    str(k): v for k, v in body["profile_payloads"].items() if isinstance(v, dict)
                }

            prev_follower_ids = {
                str(f.get("id")) for f in st["followers"] if isinstance(f, dict) and f.get("id")
            }
            if isinstance(body.get("followers"), list):
                merged_followers = []
                prev_by_id = {
                    str(f.get("id")): f for f in st["followers"] if isinstance(f, dict) and f.get("id")
                }
                for f in body["followers"]:
                    if not isinstance(f, dict) or not f.get("id"):
                        continue
                    fid = str(f["id"])
                    f_entry = dict(f)
                    old = prev_by_id.get(fid)
                    if old is not None:
                        if old.get("device_id") and not f_entry.get("device_id"):
                            f_entry["device_id"] = old["device_id"]
                        # Preserve invite acceptance/decline or leave recorded on Ground Control before the leader heard.
                        if f_entry.get("invite") and old.get("invite") is None:
                            if old.get("token"):
                                f_entry["invite"] = None
                                f_entry["token"] = old["token"]
                                f_entry["declined"] = False
                            elif old.get("declined"):
                                f_entry["invite"] = None
                                f_entry["declined"] = True
                        elif old.get("left_on_gc") and f_entry.get("token") == old.get("left_token"):
                            f_entry["token"] = None
                        elif old.get("refreshed_token") and f_entry.get("token") and f_entry.get("token") != old["token"]:
                            f_entry["token"] = old["token"]
                    merged_followers.append(f_entry)
                st["followers"] = merged_followers

            if isinstance(body.get("all_plugins"), list):
                st["all_plugins"] = [p for p in body["all_plugins"] if isinstance(p, dict)]
            if isinstance(body.get("wake_models"), dict):
                st["wake_models"] = {
                    str(k): str(v) for k, v in body["wake_models"].items()
                    if isinstance(k, str) and isinstance(v, str) and self.valid_sha256(v)
                }
            if isinstance(body.get("roster"), list):
                st["roster"] = [d for d in body["roster"] if isinstance(d, dict)]
            if st["pending_promotion_for"] == kiosk.device_id:
                st["pending_promotion_for"] = ""

            newer_dashboards = None
            incoming_dash = body.get("dashboards")
            base_mark = body.get("base_dashboards_mark")
            cur_mark = self._dashboards_mark(dash)
            if isinstance(incoming_dash, list):
                has_existing = dash["n"] > 0
                base_matches = (
                    isinstance(base_mark, dict)
                    and base_mark.get("run") == cur_mark["run"]
                    and int(base_mark.get("n", -1)) == cur_mark["n"]
                )
                if not has_existing or base_matches or body.get("force_dashboards") is True:
                    self._apply_leader_dashboards(entry, incoming_dash)
                    cur_mark = self._dashboards_mark(dash)
                    st["leader_dashboards_at"] = cur_mark
                else:
                    newer_dashboards = {"docs": self._dashboard_docs(dash), "at": cur_mark}

            active_ids = {str(f.get("id")) for f in st["followers"] if isinstance(f, dict) and f.get("id")}
            removed_fids = sorted(prev_follower_ids - active_ids)
            st["follower_reports"] = {
                fid: r for fid, r in st["follower_reports"].items() if fid in active_ids
            }
            self._save_vault_state(entry)
            after_follower_sig = (
                st["ks_version"],
                st["auto_update"],
                {k: v.get("revision") for k, v in (st.get("profile_payloads") or {}).items() if isinstance(v, dict)},
                [
                    (f.get("id"), f.get("profile"), bool(f.get("token")), f.get("invite"), bool(f.get("declined")))
                    for f in st["followers"] if isinstance(f, dict)
                ],
                dict(st.get("wake_models") or {}),
                list(st.get("roster") or ()),
                cur_mark,
            )
            nudge_followers = (after_follower_sig != before_follower_sig) or bool(removed_fids)
            needed = self.missing_blobs(self._state_blobs(st))
            return {
                "ok": True,
                "vault_id": vid,
                "fleet_id": st["fleet_id"],
                "dashboards_at": cur_mark,
                "newer_dashboards": newer_dashboards,
                "missing_blobs": needed,
                "followers": st["followers"],
                "follower_reports": st["follower_reports"],
                "removed_fids": removed_fids,
                "nudge_followers": nudge_followers,
            }

    def leader_disband(self, kiosk: Kiosk) -> dict[str, Any] | None:
        with self._lock:
            entry = self._entry_led_by(kiosk.device_id)
            if entry is None:
                return None
            st = entry["state"]
            vid = st["vault_id"]
            if st["fleet_id"]:
                self.disbanded_fleet_ids.add(st["fleet_id"])
            for past in st["past_fleet_ids"]:
                if past:
                    self.disbanded_fleet_ids.add(past)
            self._save_meta()
            fids = [str(f.get("id")) for f in st["followers"] if isinstance(f, dict) and f.get("id")]
            dev_ids = [str(f.get("device_id")) for f in st["followers"] if isinstance(f, dict) and f.get("device_id")]
            self.fleets.pop(vid, None)
            shutil.rmtree(self._vault_dir(vid), ignore_errors=True)
            return {"vault_id": vid, "follower_fids": fids, "follower_device_ids": dev_ids}

    def _apply_leader_dashboards(self, entry: dict[str, Any], raw_list: list[Any]) -> None:
        dash = entry["dashboards"]
        new_items: dict[str, dict[str, Any]] = {}
        new_order: list[str] = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            doc = item.get("doc") if isinstance(item.get("doc"), dict) else item
            doc_id = str(doc.get("id") or "").strip()
            if not doc_id:
                continue
            rev = str(item.get("rev") or "")
            if not _REV12.match(rev):
                rev = dashboard_rev(doc)
            if doc_id not in new_items:
                new_order.append(doc_id)
            new_items[doc_id] = {"doc": doc, "rev": rev}
        old_items = dash["items"]
        old_order = dash["order"]
        changed = (
            new_order != old_order
            or set(new_items) != set(old_items)
            or any(new_items[k]["rev"] != old_items[k]["rev"] for k in new_items)
        )
        if changed or dash["n"] == 0:
            dash["items"] = new_items
            dash["order"] = new_order
            dash["n"] += 1
            self._save_vault_dashboards(entry)

    def promote_leader(self, target: Kiosk, vault_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            if not self.fleets:
                raise FleetError("No fleet is synced to Ground Control yet")
            if target.access != "approved":
                raise FleetError("Approve that kiosk first")
            if not target.connected:
                raise FleetError("That kiosk must be connected to become the fleet leader")
            features = target.features or {}
            if not (features.get("fleet_management") and features.get("settings_sync")):
                raise FleetError("Turn on Fleet Management and Settings Sync on that kiosk first")

            target_fid = self._resolve_fleet_id(target)
            if vault_id:
                entry = self.fleets.get(vault_id)
                if entry is None:
                    raise FleetError("No such fleet on Ground Control")
            elif len(self.fleets) == 1:
                entry = next(iter(self.fleets.values()))
            else:
                entry, _ = self._match_follower_fleet(target, target_fid, str(features.get("fleet_follows") or ""))
                if entry is None:
                    raise FleetError("Choose which fleet that kiosk should lead")

            st = entry["state"]
            if target.device_id == st["leader_device_id"]:
                raise FleetError("That kiosk already leads this fleet")
            existing_led = self._entry_led_by(target.device_id)
            if existing_led is not None and existing_led is not entry:
                raise FleetError("That kiosk already leads another fleet")
            for other in self.fleets.values():
                if other is entry:
                    continue
                of = self._find_follower_in_state(other["state"], target, target_fid, bind_device=False)
                if of is not None and of.get("token"):
                    raise FleetError("That kiosk follows another fleet")

            old_leader_device_id = st["leader_device_id"]
            old_fleet_id = st["fleet_id"]
            if old_fleet_id and old_fleet_id != target_fid and old_fleet_id not in st["past_fleet_ids"]:
                st["past_fleet_ids"].append(old_fleet_id)
            if (
                old_leader_device_id
                and old_leader_device_id != target.device_id
                and old_leader_device_id not in st["superseded_leaders"]
            ):
                st["superseded_leaders"].append(old_leader_device_id)
            if target.device_id in st["superseded_leaders"]:
                st["superseded_leaders"].remove(target.device_id)
            if target_fid in self.disbanded_fleet_ids:
                self.disbanded_fleet_ids.discard(target_fid)
                self._save_meta()

            st["followers"] = [
                f for f in st["followers"]
                if str(f.get("id")) != target_fid and str(f.get("device_id") or "") != target.device_id
            ]
            st["follower_reports"].pop(target_fid, None)
            st["leader_device_id"] = target.device_id
            st["leader_fleet_id"] = target_fid
            st["fleet_id"] = target_fid
            st["leader_name"] = target.name
            st["pending_promotion_for"] = target.device_id
            st["updated_at"] = time.time()
            self._save_vault_state(entry)
            return {
                "vault_id": st["vault_id"],
                "old_leader_device_id": old_leader_device_id,
                "new_leader_device_id": target.device_id,
                "new_leader_name": target.name,
                "fleet_id": target_fid,
            }

    def promotion_bundle(self, kiosk: Kiosk) -> dict[str, Any] | None:
        with self._lock:
            entry = self._entry_led_by(kiosk.device_id)
            if entry is None:
                return None
            st = entry["state"]
            dash = entry["dashboards"]
            return {
                "vault_id": st["vault_id"],
                "fleet_id": st["fleet_id"] or self._resolve_fleet_id(kiosk),
                "ks_version": st["ks_version"],
                "auto_update": st["auto_update"],
                "master_settings": st["master_settings"],
                "profiles": st["profiles"],
                "followers": st["followers"],
                "all_plugins": st["all_plugins"],
                "wake_models": st["wake_models"],
                "dashboards": self._dashboard_docs(dash),
                "dashboards_at": self._dashboards_mark(dash),
            }

    # ── follower sync & invitations ───────────────────────────────────────

    @staticmethod
    def _profile_id_for(st: dict[str, Any], follower: dict[str, Any]) -> str:
        raw = follower.get("profile")
        if isinstance(raw, str) and raw and raw in st["profile_payloads"]:
            return raw
        return "default"

    def _effective_revision(self, entry: dict[str, Any], payload: dict[str, Any]) -> str:
        base_rev = str(payload.get("revision") or "")
        if not payload.get("share_dashboards"):
            return base_rev
        cur_mark = self._dashboards_mark(entry["dashboards"])
        leader_mark = entry["state"].get("leader_dashboards_at")
        if (
            isinstance(leader_mark, dict)
            and leader_mark.get("run") == cur_mark["run"]
            and leader_mark.get("n") == cur_mark["n"]
        ):
            return base_rev
        tag = f"{base_rev}:{cur_mark['run']}:{cur_mark['n']}"
        return hashlib.md5(tag.encode("utf-8")).hexdigest()

    def follower_exchange(
        self,
        kiosk: Kiosk,
        follower_fid: str,
        report: dict[str, Any] | None = None,
        follows_id: str = "",
        new_token: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            led_entry = self._entry_led_by(kiosk.device_id)
            if led_entry is not None:
                st = led_entry["state"]
                return {
                    "role": "leader",
                    "vault_id": st["vault_id"],
                    "promote": st["pending_promotion_for"] == kiosk.device_id,
                    "dashboards_at": self._dashboards_mark(led_entry["dashboards"]),
                }

            step_down = self.superseded_step_down(kiosk)
            if step_down is not None:
                return {"role": "step_down", **step_down}
            self.observe_kiosk(kiosk)

            if not self.fleets:
                if follows_id and follows_id in self.disbanded_fleet_ids:
                    return {"role": "standalone", "removed": True, "leader": None}
                return {"role": "none"}

            entry, follower = self._match_follower_fleet(kiosk, follower_fid, follows_id)
            if entry is None:
                removed = bool(follows_id and follows_id in self.disbanded_fleet_ids)
                return {"role": "standalone", "removed": removed, "leader": None}

            st = entry["state"]
            dash = entry["dashboards"]
            leader_roster = next(
                (
                    d for d in (st.get("roster") or ())
                    if isinstance(d, dict) and str(d.get("id") or "") == st["fleet_id"]
                ),
                None,
            )
            leader_addr = str((leader_roster or {}).get("address") or "").strip()
            leader_port = (leader_roster or {}).get("port")
            leader_meta: dict[str, Any] = {
                "id": st["fleet_id"],
                "name": st["leader_name"],
                "version": st["ks_version"],
                "address": leader_addr or "Ground Control",
                **({"port": int(leader_port)} if isinstance(leader_port, int) and leader_port > 0 else {}),
                "gc": True,
            }
            if follower is None:
                removed = bool(follows_id and self._matches_fleet_id(st, follows_id))
                return {
                    "role": "standalone",
                    "removed": removed,
                    "leader": leader_meta if removed else None,
                    "leader_device_id": st["leader_device_id"],
                }

            if follower.get("declined"):
                return {"role": "declined", "leader_device_id": st["leader_device_id"]}

            invite = follower.get("invite")
            if isinstance(invite, str) and invite:
                return {
                    "role": "invited",
                    "invite": invite,
                    "leader": leader_meta,
                    "leader_device_id": st["leader_device_id"],
                }

            if not follower.get("token"):
                return {"role": "left", "removed": False, "leader_device_id": st["leader_device_id"]}

            state_dirty = False
            notify_leader = False
            if isinstance(new_token, str) and new_token and follower.get("token") != new_token:
                follower["token"] = new_token
                follower["refreshed_token"] = True
                state_dirty = True
                notify_leader = True

            now = time.time()
            if isinstance(report, dict):
                prev_report = st["follower_reports"].get(str(follower["id"])) or {}
                report_keys = ("appliedRevision", "dirty", "version", "plugins", "pluginErrors", "update")
                if not prev_report or any(prev_report.get(k) != report.get(k) for k in report_keys):
                    notify_leader = True
                applied = report.get("appliedRevision")
                if isinstance(applied, str) and applied:
                    follower["lastSyncAt"] = int(now * 1000)
                if isinstance(report.get("version"), str) and report["version"]:
                    follower["version"] = report["version"]
                st["follower_reports"][str(follower["id"])] = {
                    **prev_report,
                    **report,
                    "device_id": kiosk.device_id,
                    "reportedAt": now,
                }
                state_dirty = True
            if state_dirty:
                self._save_vault_state(entry)

            pid = self._profile_id_for(st, follower)
            payload = st["profile_payloads"].get(pid)
            out: dict[str, Any] = {
                "role": "follower",
                "vault_id": st["vault_id"],
                "leader": leader_meta,
                "leader_device_id": st["leader_device_id"],
                "notify_leader": notify_leader,
                "roster": st["roster"],
            }
            kiosk_ver = version_name(str((report or {}).get("version") or kiosk.version or ""))
            vault_ver = version_name(st["ks_version"])
            if vault_ver and kiosk_ver and kiosk_ver != vault_ver:
                out["held"] = "version"
                out["target_version"] = st["ks_version"]
                if st["auto_update"] and is_newer(st["ks_version"], kiosk_ver):
                    out["auto_update_target"] = st["ks_version"]
                return out

            if isinstance(payload, dict):
                share_dash = payload.get("share_dashboards") is True
                eff_rev = self._effective_revision(entry, payload)
                rep = st["follower_reports"].get(str(follower["id"])) or {}
                dirty = rep.get("dirty") is True
                applied_rev = rep.get("appliedRevision")
                if dirty or applied_rev != eff_rev or report is None:
                    out["apply"] = {
                        "revision": eff_rev,
                        "version": st["ks_version"],
                        "settings": payload.get("settings") or {},
                        "plugins": payload.get("plugins") or [],
                        **(
                            {
                                "dashboards": self._dashboard_docs(dash),
                                "dashboardToken": f"gc:{follower['id']}",
                                "dashboardsAt": self._dashboards_mark(dash),
                            }
                            if share_dash
                            else {}
                        ),
                    }
                if payload.get("sync_wake_models") is True:
                    out["wake_models"] = st["wake_models"]
            if st.get("pending_apk"):
                out["pending_apk"] = st["pending_apk"]
            return out

    def respond_invite(
        self,
        kiosk: Kiosk,
        follower_fid: str,
        nonce: str,
        accepted: bool,
        token: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            matched_entry = None
            matched_follower = None
            for entry in self.fleets.values():
                f = self._find_follower_in_state(entry["state"], kiosk, follower_fid)
                if f is not None and f.get("invite") == nonce:
                    matched_entry = entry
                    matched_follower = f
                    break
            if matched_entry is None or matched_follower is None:
                raise FleetError("That invitation is no longer waiting")
            matched_follower["invite"] = None
            if accepted:
                matched_follower["declined"] = False
                matched_follower["left_on_gc"] = False
                matched_follower["token"] = token or secrets.token_hex(24)
            else:
                matched_follower["declined"] = True
                matched_follower["token"] = None
            self._save_vault_state(matched_entry)
            return {
                "ok": True,
                "accepted": accepted,
                "vault_id": matched_entry["state"]["vault_id"],
                "leader_device_id": matched_entry["state"]["leader_device_id"],
            }

    def follower_leave(self, kiosk: Kiosk, follower_fid: str, follows_id: str = "") -> str | None:
        with self._lock:
            entry, follower = self._match_follower_fleet(kiosk, follower_fid, follows_id)
            if entry is None or follower is None:
                return None
            follower["left_token"] = follower.get("token")
            follower["left_on_gc"] = True
            follower["token"] = None
            follower["invite"] = None
            entry["state"]["follower_reports"].pop(str(follower["id"]), None)
            self._save_vault_state(entry)
            return str(entry["state"]["leader_device_id"] or "") or None

    def set_pending_apk(self, leader_device_id: str, sha256_hex: str, version: str, build_number: int) -> None:
        with self._lock:
            entry = self._entry_led_by(leader_device_id)
            if entry is None:
                raise FleetError("Not a fleet leader")
            entry["state"]["pending_apk"] = {
                "sha256": sha256_hex,
                "version": version,
                "buildNumber": build_number,
                "at": time.time(),
            }
            self._save_vault_state(entry)

    # ── Native Dashboards CAS per fleet ───────────────────────────────────

    def _resolve_dashboard_fleet(self, kiosk: Kiosk, follower_fid: str) -> dict[str, Any]:
        led = self._entry_led_by(kiosk.device_id)
        if led is not None:
            return led
        follows_id = str((kiosk.features or {}).get("fleet_follows") or "")
        entry, follower = self._match_follower_fleet(kiosk, follower_fid, follows_id)
        if entry is None or follower is None or not follower.get("token"):
            raise FleetDashboardError("refused", "Not a member of this fleet")
        st = entry["state"]
        pid = self._profile_id_for(st, follower)
        payload = st["profile_payloads"].get(pid)
        if not isinstance(payload, dict) or payload.get("share_dashboards") is not True:
            raise FleetDashboardError("refused", "Its profile does not share native dashboards")
        return entry

    def can_edit_dashboards(self, kiosk: Kiosk, follower_fid: str) -> bool:
        with self._lock:
            try:
                self._resolve_dashboard_fleet(kiosk, follower_fid)
                return True
            except FleetDashboardError:
                return False

    def member_save_dashboard(
        self,
        kiosk: Kiosk,
        follower_fid: str,
        doc: Any,
        base: str | None,
        rev: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            entry = self._resolve_dashboard_fleet(kiosk, follower_fid)
            dash = entry["dashboards"]
            if not isinstance(doc, dict):
                raise FleetDashboardError("invalid", "doc must be an object")
            doc = dict(doc)
            doc_id = str(doc.get("id") or "").strip()
            if not doc_id:
                raise FleetDashboardError("invalid", "dashboard id required")
            path = str(doc.get("path") or doc_id).strip() or doc_id
            items = dash["items"]
            old = items.get(doc_id)
            if base is not None and (old is None or old["rev"] != base):
                raise FleetDashboardError("changed", "the dashboard changed on another kiosk")
            if base is None:
                old = None
            clash_id = next(
                (cid for cid, item in items.items() if str(item["doc"].get("path") or cid) == path),
                None,
            )
            if old is not None and clash_id is not None and clash_id != doc_id:
                raise FleetDashboardError("invalid", f"another dashboard has the path {path}")
            moved = False
            if old is None and (clash_id is not None or doc_id in items):
                taken = set(items.keys()) | {str(e["doc"].get("path") or cid) for cid, e in items.items()}
                slug = unique_dashboard_path(path, taken)
                doc["id"] = slug
                doc["path"] = slug
                doc_id = slug
                moved = True
            new_rev = rev if (not moved and isinstance(rev, str) and _REV12.match(rev)) else dashboard_rev(doc)
            if doc_id not in items:
                dash["order"].append(doc_id)
            items[doc_id] = {"doc": doc, "rev": new_rev}
            dash["n"] += 1
            self._save_vault_dashboards(entry)
            return {
                "doc": doc,
                "rev": new_rev,
                "at": self._dashboards_mark(dash),
                "vault_id": entry["state"]["vault_id"],
            }

    def member_delete_dashboard(
        self,
        kiosk: Kiosk,
        follower_fid: str,
        doc_id: str,
        base: str | None,
    ) -> dict[str, Any]:
        with self._lock:
            entry = self._resolve_dashboard_fleet(kiosk, follower_fid)
            dash = entry["dashboards"]
            items = dash["items"]
            old = items.get(doc_id)
            if old is None:
                return {"at": self._dashboards_mark(dash), "vault_id": entry["state"]["vault_id"]}
            if old["rev"] != base:
                raise FleetDashboardError("changed", "the dashboard changed on another kiosk")
            items.pop(doc_id, None)
            dash["order"] = [i for i in dash["order"] if i != doc_id]
            dash["n"] += 1
            self._save_vault_dashboards(entry)
            return {"at": self._dashboards_mark(dash), "vault_id": entry["state"]["vault_id"]}

    # ── Automatic & manual kiosk backups ──────────────────────────────────

    def _device_backup_dir(self, device_id: str) -> Path:
        safe = _SAFE_ID.sub("_", device_id.strip()) or "unknown"
        return self.kiosk_backups_dir / safe

    def _load_backup_index(self, folder: Path) -> list[dict[str, Any]]:
        index_path = folder / "index.json"
        raw = _read_json(index_path, None)
        if isinstance(raw, list):
            valid = [
                e for e in raw
                if isinstance(e, dict)
                and isinstance(e.get("name"), str)
                and _BACKUP_NAME.match(e["name"])
                and (folder / e["name"]).is_file()
            ]
            return sorted(valid, key=lambda b: (b.get("created", 0), b["name"]), reverse=True)
        out = []
        for path in folder.glob("*.json") if folder.is_dir() else ():
            m = _BACKUP_NAME.match(path.name)
            if m is None:
                continue
            try:
                stat = path.stat()
                data = json.loads(path.read_text(encoding="utf-8"))
                out.append({
                    "name": path.name,
                    "kind": m.group(1),
                    "created": int(stat.st_mtime),
                    "bytes": stat.st_size,
                    "ks_version": str(data.get("appVersion") or data.get("version") or ""),
                    "device_name": str(data.get("deviceName") or ""),
                })
            except (OSError, ValueError):
                continue
        out.sort(key=lambda b: (b["created"], b["name"]), reverse=True)
        if folder.is_dir():
            _write_json_atomic(index_path, out)
        return out

    def list_kiosk_backups(self, device_id: str) -> list[dict[str, Any]]:
        with self._lock:
            folder = self._device_backup_dir(device_id)
            if not folder.is_dir():
                return []
            return self._load_backup_index(folder)

    def kiosk_backup_path(self, device_id: str, name: str) -> Path | None:
        if _BACKUP_NAME.match(name or "") is None:
            return None
        path = self._device_backup_dir(device_id) / name
        return path if path.is_file() else None

    def delete_kiosk_backup(self, device_id: str, name: str) -> bool:
        with self._lock:
            path = self.kiosk_backup_path(device_id, name)
            if path is None:
                return False
            folder = path.parent
            path.unlink(missing_ok=True)
            entries = [e for e in self._load_backup_index(folder) if e["name"] != name]
            _write_json_atomic(folder / "index.json", entries)
            return True

    def save_kiosk_backup(
        self,
        kiosk: Kiosk,
        config_data: dict[str, Any],
        kind: str = "automatic",
        ks_version: str = "",
    ) -> dict[str, Any]:
        if config_data.get("kind") != "kiosk-satellite-config":
            raise ValueError("Invalid Kiosk Satellite configuration export")
        clean_kind = "manual" if kind == "manual" else "automatic"
        now = int(time.time())
        payload = json.dumps(config_data, indent=2, ensure_ascii=False).encode("utf-8")
        with self._lock:
            folder = self._device_backup_dir(kiosk.device_id)
            folder.mkdir(parents=True, exist_ok=True)
            entries = self._load_backup_index(folder)
            if entries:
                now = max(now, max(int(e.get("created") or 0) for e in entries) + 1)
            stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(now))
            name = f"kiosk-backup-{clean_kind}-{stamp}Z.json"
            target = folder / name
            while target.exists():
                now += 1
                stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(now))
                name = f"kiosk-backup-{clean_kind}-{stamp}Z.json"
                target = folder / name
            tmp = folder / f"{name}.part"
            try:
                with tmp.open("wb") as f:
                    f.write(payload)
                    f.flush()
                    os.fsync(f.fileno())
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)
            record = {
                "name": name,
                "kind": clean_kind,
                "created": now,
                "bytes": len(payload),
                "ks_version": ks_version or kiosk.version or str(config_data.get("appVersion") or ""),
                "device_name": kiosk.name,
            }
            entries = [e for e in entries if e["name"] != name]
            entries.insert(0, record)
            entries.sort(key=lambda b: (b["created"], b["name"]), reverse=True)
            keep = int(self.config["keep_backups"])
            auto_seen = 0
            kept: list[dict[str, Any]] = []
            for item in entries:
                if item["kind"] == "automatic":
                    auto_seen += 1
                    if auto_seen > keep:
                        (folder / item["name"]).unlink(missing_ok=True)
                        continue
                kept.append(item)
            _write_json_atomic(folder / "index.json", kept)
            return record

    def last_backup_at(self, device_id: str, kind: str | None = None) -> int:
        for b in self.list_kiosk_backups(device_id):
            if kind is None or b.get("kind") == kind:
                return int(b.get("created") or 0)
        return 0

    def backup_due(self, kiosk: Kiosk, now: float | None = None) -> bool:
        t = time.time() if now is None else now
        with self._lock:
            if not self.config["auto_backups"]:
                return False
            if kiosk.access != "approved" or not kiosk.connected:
                return False
            f = kiosk.features or {}
            if not (f.get("fleet_management") and f.get("automatic_backups")):
                return False
            if t - self._backup_asked_at.get(kiosk.device_id, 0.0) < BACKUP_COOLDOWN_S:
                return False
            last_auto = self.last_backup_at(kiosk.device_id, kind="automatic")
            return (t - last_auto) >= int(self.config["interval_hours"]) * 3600

    def mark_backup_asked(self, device_id: str, now: float | None = None) -> None:
        with self._lock:
            self._backup_asked_at[device_id] = time.time() if now is None else now

    # ── migration & rename hooks ──────────────────────────────────────────

    def migrate_device(self, old_id: str, new_id: str, name: str) -> None:
        with self._lock:
            for entry in self.fleets.values():
                st = entry["state"]
                changed = False
                if st["leader_device_id"] == old_id:
                    st["leader_device_id"] = new_id
                    st["leader_name"] = name
                    changed = True
                if st["pending_promotion_for"] == old_id:
                    st["pending_promotion_for"] = new_id
                    changed = True
                if old_id in st["superseded_leaders"]:
                    st["superseded_leaders"] = [
                        new_id if x == old_id else x for x in st["superseded_leaders"]
                    ]
                    changed = True
                for f in st["followers"]:
                    if isinstance(f, dict) and f.get("device_id") == old_id:
                        f["device_id"] = new_id
                        changed = True
                if changed:
                    self._save_vault_state(entry)

            old_dir = self._device_backup_dir(old_id)
            new_dir = self._device_backup_dir(new_id)
            if old_dir.is_dir() and old_dir != new_dir:
                new_dir.mkdir(parents=True, exist_ok=True)
                for path in old_dir.glob("*.json"):
                    if _BACKUP_NAME.match(path.name) and not (new_dir / path.name).exists():
                        path.replace(new_dir / path.name)
                shutil.rmtree(old_dir, ignore_errors=True)
                self._load_backup_index(new_dir)

    def rename_device(self, device_id: str, name: str) -> None:
        with self._lock:
            for entry in self.fleets.values():
                st = entry["state"]
                if st["leader_device_id"] == device_id and st["leader_name"] != name:
                    st["leader_name"] = name
                    self._save_vault_state(entry)

    # ── public web UI summary ─────────────────────────────────────────────

    def _directory(self) -> dict[str, dict[str, Any]]:
        """What the leaders say about how to reach each kiosk, by its fleet id. The newest fleet wins."""
        out: dict[str, dict[str, Any]] = {}
        for entry in sorted(self.fleets.values(), key=lambda e: e["state"]["updated_at"] or 0):
            st = entry["state"]
            for d in (*st["followers"], *st["roster"]):
                if isinstance(d, dict) and d.get("id"):
                    out[str(d["id"])] = d
        return out

    def admin_urls(self, hub: Hub) -> dict[str, str | None]:
        """The remote admin of each kiosk, by device id."""
        with self._lock:
            known = self._directory()
            return {k.device_id: admin_url(known.get(k.fleet_id or k.device_id), k.address) for k in hub.kiosks.values()}

    def public(self, hub: Hub) -> dict[str, Any]:
        with self._lock:
            known = self._directory()
            kiosks_by_fid = {(k.fleet_id or k.device_id): k for k in hub.kiosks.values()}
            all_leader_dev_ids = {entry["state"]["leader_device_id"] for entry in self.fleets.values()}
            fleet_by_dev: dict[str, str] = {}
            fleet_by_fid: dict[str, str] = {}
            for vid, entry in self.fleets.items():
                st = entry["state"]
                for f in st["followers"]:
                    if not isinstance(f, dict) or not (f.get("token") or f.get("invite")):
                        continue
                    fid = str(f.get("id") or "")
                    if fid:
                        fleet_by_fid[fid] = vid
                    dev_id = str(f.get("device_id") or "")
                    if dev_id:
                        fleet_by_dev[dev_id] = vid

            fleets_out: list[dict[str, Any]] = []
            for vid, entry in self.fleets.items():
                st = entry["state"]
                dash = entry["dashboards"]
                leader_dev = hub.kiosks.get(st["leader_device_id"]) if st["leader_device_id"] else None
                leader_name = (leader_dev.name if leader_dev else None) or st["leader_name"]
                profiles_by_id = {
                    str(p.get("id")): str(p.get("name") or p.get("id"))
                    for p in st["profiles"]
                    if isinstance(p, dict) and p.get("id")
                }
                profiles_by_id.setdefault("default", "Default")
                profiles_by_id.setdefault("updates-only", "Updates only")

                followers_out = []
                member_dev_ids: set[str] = set()
                for f in st["followers"]:
                    if not isinstance(f, dict) or not f.get("id"):
                        continue
                    fid = str(f["id"])
                    dev_id = str(f.get("device_id") or "")
                    k = hub.kiosks.get(dev_id) if dev_id else kiosks_by_fid.get(fid)
                    resolved_dev_id = k.device_id if k else (dev_id or None)
                    if resolved_dev_id and f.get("token"):
                        member_dev_ids.add(resolved_dev_id)
                    rep = st["follower_reports"].get(fid) or {}
                    pid = str(f.get("profile") or "default")
                    payload = st["profile_payloads"].get(pid) or st["profile_payloads"].get("default")
                    eff_rev = self._effective_revision(entry, payload) if isinstance(payload, dict) else ""
                    ver = str(rep.get("version") or (k.version if k else "") or f.get("version") or "")
                    online = bool(k and k.connected)
                    if f.get("declined"):
                        phase = "Declined"
                    elif f.get("invite"):
                        phase = "Waiting for acceptance"
                    elif not f.get("token"):
                        phase = "Left the fleet"
                    elif not online:
                        phase = "Offline"
                    elif ver and st["ks_version"] and version_name(ver) != version_name(st["ks_version"]):
                        phase = f"Needs {version_name(st['ks_version'])}"
                    elif eff_rev and rep.get("appliedRevision") == eff_rev and not rep.get("dirty"):
                        phase = "In sync"
                    else:
                        phase = "Syncing"
                    followers_out.append({
                        "id": fid,
                        "device_id": resolved_dev_id,
                        "name": (k.name if k else None) or str(f.get("name") or fid),
                        "version": ver,
                        "connected": online,
                        "admin_url": admin_url(known.get(fid), k.address if k else ""),
                        "profile": pid,
                        "profile_name": profiles_by_id.get(pid, pid),
                        "phase": phase,
                        "last_sync_at": f.get("lastSyncAt") or 0,
                    })

                eligible = []
                for k in hub.kiosks.values():
                    kf = k.features or {}
                    if not (
                        k.access == "approved"
                        and k.connected
                        and kf.get("fleet_management")
                        and kf.get("settings_sync")
                    ):
                        continue
                    if k.device_id in all_leader_dev_ids or kf.get("fleet_leader") is True:
                        continue
                    k_fid = k.fleet_id or k.device_id
                    assigned_vid = fleet_by_dev.get(k.device_id) or fleet_by_fid.get(k_fid)
                    if assigned_vid is not None and assigned_vid != vid:
                        continue
                    ext_follows = str(kf.get("fleet_follows") or "")
                    if assigned_vid is None and ext_follows and not self._matches_fleet_id(st, ext_follows):
                        continue
                    in_this_fleet = k.device_id in member_dev_ids or assigned_vid == vid
                    eligible.append({
                        "device_id": k.device_id,
                        "name": k.name,
                        "version": k.version,
                        "in_fleet": in_this_fleet,
                    })
                eligible.sort(key=lambda item: (0 if item["in_fleet"] else 1, item["name"].lower()))

                custom_name = str(st.get("fleet_name") or "").strip()
                display_name = custom_name or f"{leader_name} fleet"
                fleets_out.append({
                    "vault_id": vid,
                    "name": display_name,
                    "custom_name": custom_name,
                    "fleet_id": st["fleet_id"],
                    "leader": {
                        "device_id": st["leader_device_id"],
                        "name": leader_name,
                        "connected": bool(leader_dev and leader_dev.connected),
                        "admin_url": admin_url(known.get(st["leader_fleet_id"] or st["fleet_id"]),
                                               leader_dev.address if leader_dev else ""),
                        "version": st["ks_version"],
                        "updated_at": st["updated_at"],
                        "auto_update": st["auto_update"],
                        "pending_promotion": bool(st["pending_promotion_for"]),
                    },
                    "profiles_count": len(st["profiles"]),
                    "dashboards_count": len(dash["items"]),
                    "followers": followers_out,
                    "promotable_kiosks": eligible,
                })

            fleets_out.sort(key=lambda fl: (fl["name"].lower(), fl["vault_id"]))
            first = fleets_out[0] if fleets_out else None
            return {
                "config": dict(self.config),
                "interval_choices": list(INTERVAL_CHOICES),
                "has_fleet": bool(fleets_out),
                "fleets": fleets_out,
                "fleet_id": first["fleet_id"] if first else "",
                "leader": first["leader"] if first else None,
                "profiles_count": first["profiles_count"] if first else 0,
                "dashboards_count": first["dashboards_count"] if first else 0,
                "followers": first["followers"] if first else [],
                "promotable_kiosks": first["promotable_kiosks"] if first else [],
            }

    # ── background loop (backups & auto-update nudges) ────────────────────

    def start(self, hub: Hub) -> None:
        if self._timer is not None:
            return
        self._timer = asyncio.get_running_loop().create_task(self._watch(hub))

    async def close(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            try:
                await self._timer
            except asyncio.CancelledError:
                pass
            self._timer = None

    async def check_kiosk(self, hub: Hub, device_id: str) -> None:
        k = hub.kiosks.get(device_id)
        if k is None or k.access != "approved" or not k.connected:
            return
        if self.backup_due(k):
            self.mark_backup_asked(device_id)
            await hub.send(device_id, {"type": "fleet_backup_request", "kind": "automatic"})
        await self._maybe_nudge_auto_update(hub, k)

    async def _maybe_nudge_auto_update(self, hub: Hub, k: Kiosk) -> None:
        f = k.features or {}
        if not (f.get("fleet_management") and f.get("settings_sync")):
            return
        with self._lock:
            if self._entry_led_by(k.device_id) is not None:
                return
            fid = self._resolve_fleet_id(k)
            entry, follower = self._match_follower_fleet(k, fid, str(f.get("fleet_follows") or ""))
            if entry is None or follower is None or not follower.get("token"):
                return
            st = entry["state"]
            if not st["auto_update"]:
                return
            target = version_name(st["ks_version"])
            cur = version_name(k.version)
            if not target or not cur or not is_newer(target, cur):
                self._update_tries.pop(k.device_id, None)
                return
            now = time.time()
            prev = self._update_tries.get(k.device_id)
            if prev is not None and prev[0] == target:
                _, tries, last_at = prev
                wait = min(AUTO_UPDATE_MAX_WAIT_S, AUTO_UPDATE_FIRST_WAIT_S * (2 ** max(0, tries - 1)))
                if now - last_at < wait:
                    return
                self._update_tries[k.device_id] = (target, tries + 1, now)
            else:
                self._update_tries[k.device_id] = (target, 1, now)
        await hub.send(k.device_id, {"type": "fleet_auto_update", "target_version": target})

    async def _watch(self, hub: Hub) -> None:
        while True:
            await asyncio.sleep(CHECK_EVERY_S)
            try:
                self.gc_blobs()
                for k in list(hub.kiosks.values()):
                    await self.check_kiosk(hub, k.device_id)
            except Exception as err:  # noqa: BLE001
                _LOG.warning("fleet background check failed: %s", err)
