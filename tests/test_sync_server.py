"""CPU tests for the E2EE sync endpoints (/v1/web/sync/*).

No GPU / no model load: builds a FastAPI app with ONLY the sync router, a temp
storage dir, and an overridden auth dependency that sets current_api_key from
the x-api-key header. Covers salt set-once, per-key isolation, manifest
optimistic concurrency (409), record roundtrip, quota enforcement (507),
token validation, delete, and status.

Run on the rig (venv has the deps):
    cd ~/exl2work/tabbyAPI-Fork && ~/exl2work/venv/bin/python tests/test_sync_server.py
"""

import base64
import os
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
os.chdir(pathlib.Path(__file__).resolve().parent.parent)

from fastapi import FastAPI, Header
from fastapi.testclient import TestClient

import common.auth as auth
from common.tabby_config import config
from endpoints.web.sync import router as sync_router

_pass = 0
_fail = 0


def ok(cond, label):
    global _pass, _fail
    if cond:
        _pass += 1
    else:
        _fail += 1
        print("FAIL:", label)


def main():
    tmp = tempfile.mkdtemp(prefix="sync_test_")
    config.web.enable = True
    config.web.sync_enable = True
    config.web.sync_dir = tmp
    config.web.sync_default_quota_mb = 1  # 1 MB for the quota test
    auth.AUTH_KEYS = None  # sync_quota_for_key falls back to the config default

    async def fake_auth(x_api_key: str = Header(None)):
        auth.current_api_key.set(x_api_key or "testkey")
        return x_api_key

    async def fake_admin(x_admin_key: str = Header(None)):
        auth.current_api_key.set("admin")
        return x_admin_key

    app = FastAPI()
    app.include_router(sync_router)
    app.dependency_overrides[auth.check_api_key] = fake_auth
    app.dependency_overrides[auth.check_admin_key] = fake_admin
    client = TestClient(app)
    H1 = {"x-api-key": "key-one"}
    H2 = {"x-api-key": "key-two"}

    # ---- salt: set-once + isolation ----
    ok(client.get("/v1/web/sync/salt", headers=H1).json()["salt"] is None, "salt: initially null")
    salt = base64.b64encode(os.urandom(16)).decode()
    ok(client.put("/v1/web/sync/salt", json={"salt": salt}, headers=H1).status_code == 200, "salt: set ok")
    ok(client.put("/v1/web/sync/salt", json={"salt": salt}, headers=H1).status_code == 409, "salt: set-once (409)")
    ok(client.get("/v1/web/sync/salt", headers=H1).json()["salt"] == salt, "salt: read back")
    ok(client.get("/v1/web/sync/salt", headers=H2).json()["salt"] is None, "salt: per-key isolation")
    ok(client.put("/v1/web/sync/salt", json={"salt": "!" * 24}, headers=H2).status_code == 400, "salt: invalid base64 rejected")
    ok(client.put("/v1/web/sync/salt", json={"salt": base64.b64encode(os.urandom(20)).decode()}, headers=H2).status_code == 400, "salt: wrong length rejected")
    ok(client.put("/v1/web/sync/salt", json={"salt": "short"}, headers=H2).status_code == 422, "salt: too-short string -> pydantic 422")

    # ---- keyring: set-once + isolation ----
    ok(client.get("/v1/web/sync/keyring", headers=H1).json()["keyring"] is None, "keyring: initially null")
    kr = base64.b64encode(os.urandom(200)).decode()
    ok(client.put("/v1/web/sync/keyring", json={"keyring": kr}, headers=H1).status_code == 200, "keyring: set ok")
    ok(client.put("/v1/web/sync/keyring", json={"keyring": kr}, headers=H1).status_code == 409, "keyring: set-once (409)")
    ok(client.get("/v1/web/sync/keyring", headers=H1).json()["keyring"] == kr, "keyring: read back")
    ok(client.get("/v1/web/sync/keyring", headers=H2).json()["keyring"] is None, "keyring: per-key isolation")

    # ---- manifest: optimistic concurrency ----
    ok(client.get("/v1/web/sync/manifest", headers=H1).status_code == 404, "manifest: initially 404")
    r = client.put("/v1/web/sync/manifest", json={"data": "AAAA", "version": 0}, headers=H1)
    ok(r.status_code == 200 and r.json()["version"] == 1, "manifest: create -> version 1")
    ok(client.put("/v1/web/sync/manifest", json={"data": "BBBB", "version": 0}, headers=H1).status_code == 409, "manifest: stale version -> 409")
    r = client.put("/v1/web/sync/manifest", json={"data": "BBBB", "version": 1}, headers=H1)
    ok(r.status_code == 200 and r.json()["version"] == 2, "manifest: correct version -> 2")
    r = client.get("/v1/web/sync/manifest", headers=H1)
    ok(r.json()["data"] == "BBBB" and r.json()["version"] == 2, "manifest: read back")
    ok(client.get("/v1/web/sync/manifest", headers=H2).status_code == 404, "manifest: per-key isolation")

    # ---- records: roundtrip + isolation + validation ----
    token = "a" * 32
    ok(client.put(f"/v1/web/sync/rec/{token}", content=b"ciphertext-bytes", headers=H1).status_code == 200, "rec: put ok")
    ok(client.get(f"/v1/web/sync/rec/{token}", headers=H1).content == b"ciphertext-bytes", "rec: roundtrip")
    ok(client.get(f"/v1/web/sync/rec/{token}", headers=H2).status_code == 404, "rec: per-key isolation")
    ok(client.put("/v1/web/sync/rec/nothex!", content=b"x", headers=H1).status_code == 400, "rec: invalid token rejected")
    ok(client.put("/v1/web/sync/rec/" + "a" * 31, content=b"x", headers=H1).status_code == 400, "rec: short token rejected")
    ok(client.get("/v1/web/sync/rec/" + "b" * 32, headers=H1).status_code == 404, "rec: missing -> 404")

    # ---- quota: 1 MB default enforced (507) ----
    big = b"x" * (1024 * 1024 + 1)
    ok(client.put(f"/v1/web/sync/rec/{'c' * 32}", content=big, headers=H1).status_code == 507, "quota: over-quota -> 507")
    ok(client.get(f"/v1/web/sync/rec/{'c' * 32}", headers=H1).status_code == 404, "quota: rejected record not stored")
    # A small record fits.
    ok(client.put(f"/v1/web/sync/rec/{'d' * 32}", content=b"small", headers=H1).status_code == 200, "quota: small record fits")

    # ---- delete + status ----
    ok(client.delete(f"/v1/web/sync/rec/{token}", headers=H1).status_code == 200, "rec: delete ok")
    ok(client.get(f"/v1/web/sync/rec/{token}", headers=H1).status_code == 404, "rec: deleted -> 404")
    r = client.get("/v1/web/sync/status", headers=H1).json()
    ok(r["quota_mb"] == 1, "status: quota reported")
    ok(r["records"] == 1 and r["bytes"] == 5, "status: counts remaining record")
    ok(r["exists"] is True, "status: exists")

    # ---- admin clear/reset (clear_key_sync helper, as the admin endpoints call it) ----
    from endpoints.web.sync import clear_key_sync
    # key-two gets its own salt + record (isolation check).
    client.put("/v1/web/sync/salt", json={"salt": base64.b64encode(os.urandom(16)).decode()}, headers=H2)
    client.put(f"/v1/web/sync/rec/{'e' * 32}", content=b"key2data", headers=H2)
    # Clear key-one DATA (keep salt/passphrase + keyring).
    rem = clear_key_sync("key-one", False)
    ok(rem["records"] >= 1 and rem["manifest"] and not rem["salt"] and not rem["keyring"], "clear: removes records+manifest, keeps salt+keyring")
    ok(client.get("/v1/web/sync/manifest", headers=H1).status_code == 404, "clear: manifest gone")
    ok(client.get(f"/v1/web/sync/rec/{'d' * 32}", headers=H1).status_code == 404, "clear: records gone")
    ok(client.get("/v1/web/sync/salt", headers=H1).json()["salt"] is not None, "clear: salt kept")
    ok(client.get("/v1/web/sync/keyring", headers=H1).json()["keyring"] is not None, "clear: keyring kept (passphrase still works)")
    ok(client.get(f"/v1/web/sync/rec/{'e' * 32}", headers=H2).content == b"key2data", "clear: key-two unaffected")
    # Reset key-one (remove salt + keyring too -> new passphrase next login).
    rem = clear_key_sync("key-one", True)
    ok(rem["salt"] and rem["keyring"], "reset: removes salt + keyring")
    ok(client.get("/v1/web/sync/salt", headers=H1).json()["salt"] is None, "reset: salt gone")
    ok(client.get("/v1/web/sync/keyring", headers=H1).json()["keyring"] is None, "reset: keyring gone")
    # Idempotent on a key with no data.
    rem = clear_key_sync("never-used-key", True)
    ok(rem["records"] == 0 and not rem["manifest"] and not rem["salt"] and not rem["keyring"], "clear: idempotent on empty key")

    # ---- disabled feature -> 404 ----
    config.web.sync_enable = False
    ok(client.get("/v1/web/sync/status", headers=H1).status_code == 404, "disabled: 404")
    config.web.sync_enable = True

    test_ban()

    print(f"\n{_pass} passed, {_fail} failed")
    sys.exit(1 if _fail else 0)


def test_ban():
    """A banned key must be rejected by the sync endpoints (real check_api_key,
    no dependency override) until the ban is lifted — blocks E2EE login."""
    from common.auth import AuthKeys, UserKey

    auth.AUTH_KEYS = AuthKeys(
        api_key="owner", admin_key="admin",
        user_keys=[UserKey(key="good-key", user="good"), UserKey(key="bad-key", user="bad", banned=True)],
    )
    auth.DISABLE_AUTH = False
    app = FastAPI()
    app.include_router(sync_router)  # real check_api_key dependency
    client = TestClient(app)
    bad = {"x-api-key": "bad-key"}
    ok(client.get("/v1/web/sync/status", headers=bad).status_code == 403, "ban: banned key rejected (403) on sync status")
    ok(client.get("/v1/web/sync/salt", headers=bad).status_code == 403, "ban: banned key rejected on salt")
    ok(client.put("/v1/web/sync/salt", json={"salt": base64.b64encode(os.urandom(16)).decode()}, headers=bad).status_code == 403, "ban: banned key cannot write")
    r = client.get("/v1/web/sync/status", headers=bad)
    ok("banned" in r.json()["detail"].lower(), "ban: clear ban message")
    ok(client.get("/v1/web/sync/status", headers={"x-api-key": "good-key"}).status_code == 200, "ban: valid key allowed")
    # Lifting the ban restores access (hot, no restart).
    auth.AUTH_KEYS.user_keys[1].banned = False
    ok(client.get("/v1/web/sync/status", headers=bad).status_code == 200, "ban: lifted ban allows login again")


if __name__ == "__main__":
    main()
