"""Built-in BeaverNet provider agent (https://net.beaverai.org).

Shares this instance on BeaverNet over ONE outgoing WebSocket, so no public
URL, tunnel or open port is needed. Implements the BeaverNet agent protocol
version 1 (subprotocol ``beavernet-agent.1``):

  https://net.beaverai.org/docs/providers/agent-protocol
  https://net.beaverai.org/docs/providers/embedding-the-agent

BeaverNet sends HTTP requests down the socket; each one is routed straight
into this process's own ASGI app (the same handlers uvicorn serves), and the
answer is streamed back as head / binary body frames / end. A ``cancel``
becomes an ASGI ``http.disconnect``, which tabby's existing disconnect
handling turns into a generation abort.

Opt-in via the ``beavernet`` config section (default: disabled). Uses aiohttp
(already a dependency) for both the WebSocket and the provider REST API.
"""

import asyncio
import hashlib
import json
import pathlib
import secrets
from typing import Optional

import aiohttp
from loguru import logger

from common.tabby_config import config

AGENT_NAME = "tabbyAPI-Fork"
AGENT_VERSION = "1.0.0"
SUBPROTOCOL = "beavernet-agent.1"
DEFAULT_URL = "wss://net.beaverai.org/v1/agent"

# Outgoing messages are capped at 128 KB by the protocol (welcome.limits.max_in);
# the reference agent splits bodies at 64 KB and so do we.
OUT_FRAME_SIZE = 64 * 1024
# Incoming request bodies arrive split across frames; consumers may send up to
# 10 MB. Keep a generous ceiling of our own (tabby has no request-size limit).
MAX_REQUEST_BODY = 32 * 1024 * 1024
# BeaverNet sends frames of at most 1 MB; allow some headroom.
MAX_IN_MESSAGE = 2 * 1024 * 1024

STATE_FILE = "beavernet_state.json"

# Every path this agent answers, as "METHOD /path". BeaverNet never sends a
# request outside this list. All of them exist in this fork and are read-only
# or generation routes (no model load/unload, no admin routes).
ALLOWED_PATHS = [
    "POST /v1/chat/completions",
    "POST /v1/completions",
    "GET /v1/models",
    "GET /v1/model",
    "GET /props",
    "POST /v1/token/encode",
]


def allowed_paths() -> list[str]:
    """The advertised path list, honoring server-level route gates."""
    if config.network.disable_text_completion:
        return [p for p in ALLOWED_PATHS if p != "POST /v1/completions"]
    return list(ALLOWED_PATHS)


def _machine_id() -> Optional[str]:
    for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            value = pathlib.Path(path).read_text(encoding="utf8").strip()
            if value:
                return value
        except OSError:
            continue
    return None


class _Request:
    """One in-flight BeaverNet request (state is per request id)."""

    def __init__(self, rid: str, method: str, path: str, headers: dict):
        self.id = rid
        self.method = method
        self.path = path
        self.headers = headers
        self.body = bytearray()
        self.task: Optional[asyncio.Task] = None
        self.disconnect = asyncio.Event()


class BeaverNetAgent:
    """Maintains the outgoing agent connection for the lifetime of the server."""

    def __init__(self, app, host: str, port: int):
        self.app = app
        self.host = host
        self.port = port
        self.url = config.beavernet.url or DEFAULT_URL
        self._session: Optional[aiohttp.ClientSession] = None
        self._ws: Optional[aiohttp.ClientWebSocketResponse] = None
        self._stopped = False
        self._upstream_id: Optional[str] = None
        self._upstream_name: Optional[str] = None
        self._device_random: Optional[str] = None
        self._device: Optional[str] = None
        self._registered_model: Optional[str] = None
        self._frame_size = OUT_FRAME_SIZE
        # Per-connection request state (ids are never reused on a connection)
        self._pending: dict[str, _Request] = {}
        self._running: dict[str, _Request] = {}
        self._done: set[str] = set()

    # -- state file ---------------------------------------------------------

    async def _load_state(self):
        try:
            with open(STATE_FILE, "r", encoding="utf8") as f:
                state = json.load(f)
            self._upstream_id = state.get("upstream_id")
            self._device_random = state.get("device_random")
        except (OSError, ValueError):
            pass

    async def _save_state(self):
        state = {
            "upstream_id": self._upstream_id,
            "device_random": self._device_random,
        }
        try:
            await asyncio.to_thread(
                pathlib.Path(STATE_FILE).write_text,
                json.dumps(state, indent=2),
                encoding="utf8",
            )
        except OSError as e:
            logger.warning(f"BeaverNet: could not save {STATE_FILE}: {e}")

    def _device_id(self) -> str:
        """Stable 64-hex install id: SHA-256 of machine id + local URL.

        Falls back to a random id kept in the state file (containers/Windows).
        No hostname is ever sent.
        """
        if self._device:
            return self._device
        machine = _machine_id()
        if not machine:
            if not self._device_random:
                self._device_random = secrets.token_hex(16)
            machine = self._device_random
        local_url = f"http://{self.host}:{self.port}"
        self._device = hashlib.sha256((machine + local_url).encode("utf8")).hexdigest()
        return self._device

    # -- lifecycle ----------------------------------------------------------

    async def run(self):
        """Reconnect loop: 1 s backoff doubling to 30 s, forever, until stopped."""
        await self._load_state()
        self._device_id()
        await self._save_state()

        timeout = aiohttp.ClientTimeout(total=None, connect=15, sock_connect=15, sock_read=None)
        backoff = 1.0
        null_retries = 0
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                self._session = session
                while not self._stopped:
                    try:
                        action = await self._connect_once()
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:
                        logger.warning(f"BeaverNet: connection error: {e}")
                        action = "backoff"

                    if self._stopped or action == "stop":
                        break
                    if action in ("drain", "immediate"):
                        backoff = 1.0
                        continue
                    if action == "clear_upstream":
                        # 4003: forget the saved id and reattach/create fresh
                        self._upstream_id = None
                        await self._save_state()
                        null_retries += 1
                        if null_retries > 1:
                            logger.error(
                                "BeaverNet: upstream rejected twice; stopping. "
                                "Check the account's upstreams on the dashboard."
                            )
                            break
                        backoff = 1.0
                        continue
                    null_retries = 0
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, 30.0)
        finally:
            self._session = None
            logger.info("BeaverNet: agent stopped")

    async def _connect_once(self) -> str:
        """One connection: handshake, serve until close/drain. Returns an action."""
        self._pending = {}
        self._running = {}
        self._done = set()
        self._frame_size = OUT_FRAME_SIZE

        try:
            ws = await asyncio.wait_for(
                self._session.ws_connect(
                    self.url,
                    protocols=(SUBPROTOCOL,),
                    # permessage-deflate, window bits 15 (aiohttp rejects True/1);
                    # the server forces no context takeover in both directions
                    compress=15,
                    heartbeat=30,  # client ping/pong liveness; server pings every 20 s
                    autoping=True,
                    max_msg_size=MAX_IN_MESSAGE,
                ),
                timeout=30,
            )
        except asyncio.TimeoutError:
            logger.warning("BeaverNet: handshake timed out")
            return "backoff"
        except aiohttp.WSServerHandshakeError as e:
            logger.warning(f"BeaverNet: handshake refused (HTTP {e.status})")
            return "backoff"

        self._ws = ws
        handoff = False  # drain: the old socket stays open for in-flight answers
        try:
            if ws.protocol != SUBPROTOCOL:
                logger.error(
                    "BeaverNet: server did not accept protocol "
                    f"{SUBPROTOCOL}; this integration needs an update"
                )
                await ws.close(code=1000)
                return "stop"

            hello = {
                "t": "hello",
                "key": config.beavernet.api_key,
                "upstream": self._upstream_id,
                "new": bool(config.beavernet.new_upstream),
                "device": self._device_id(),
                "agent": {"name": AGENT_NAME, "version": AGENT_VERSION},
                "paths": allowed_paths(),
                "features": [],
                "max_inflight": int(config.beavernet.max_inflight),
            }
            await ws.send_str(json.dumps(hello))

            # First answer must be welcome (or a close with a reason code)
            msg = await asyncio.wait_for(ws.receive(), timeout=15)
            if msg.type == aiohttp.WSMsgType.TEXT:
                data = json.loads(msg.data)
                if data.get("t") != "welcome":
                    logger.error(f"BeaverNet: expected welcome, got {data.get('t')!r}")
                    await ws.close(code=1000)
                    return "backoff"
                await self._on_welcome(data)
            elif msg.type in (
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSING,
                aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.ERROR,
            ):
                return self._close_action(ws.close_code)
            else:
                return "backoff"

            watch_task = None
            if config.beavernet.auto_register:
                watch_task = asyncio.create_task(self._model_watch())

            draining = False
            try:
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        if self._handle_text(ws, msg.data):
                            draining = True
                            break
                    elif msg.type == aiohttp.WSMsgType.BINARY:
                        self._handle_binary(ws, msg.data)
                    elif msg.type in (
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.CLOSING,
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.ERROR,
                    ):
                        break
            finally:
                if watch_task is not None:
                    watch_task.cancel()

            if draining:
                # Finish in-flight requests on THIS socket, then close it 1001.
                # The manager reconnects at once (2 connections per upstream are
                # allowed from the same device during a deploy drain).
                handoff = True
                tasks = [req.task for req in self._running.values() if req.task]
                asyncio.ensure_future(self._finish_drained(ws, tasks))
                return "drain"

            await self._cancel_all()
            return self._close_action(ws.close_code)
        finally:
            if self._ws is ws:
                self._ws = None
            if not handoff and not ws.closed:
                try:
                    await ws.close(code=1000)
                except Exception:
                    pass

    async def _finish_drained(self, ws, tasks):
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        try:
            await ws.close(code=1001)
        except Exception:
            pass

    async def _cancel_all(self):
        for req in list(self._pending.values()) + list(self._running.values()):
            req.disconnect.set()
        tasks = [req.task for req in self._running.values() if req.task]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._pending = {}
        self._running = {}

    def _close_action(self, code: Optional[int]) -> str:
        """Map a protocol close code to a reconnect action."""
        if code == 4001:
            logger.error(
                "BeaverNet: the API key is invalid or was replaced. "
                "Get a new key at https://net.beaverai.org/account and update "
                "beavernet.api_key. Stopping."
            )
            return "stop"
        if code == 4003:
            logger.warning("BeaverNet: saved upstream is gone; reattaching/creating a new one")
            return "clear_upstream"
        if code == 4004:
            logger.error("BeaverNet: account is at the 20-upstream limit. Stopping.")
            return "stop"
        if code == 4005:
            logger.warning("BeaverNet: too many connections/failed keys; retrying with backoff")
            return "backoff"
        if code == 4006:
            logger.error(
                "BeaverNet: this upstream is connected from another machine. "
                "Stop the other agent, or set beavernet.new_upstream: true to "
                "create a separate upstream. Stopping."
            )
            return "stop"
        if code == 4008:
            logger.error("BeaverNet: protocol error (4008); reconnecting with backoff")
            return "backoff"
        if code == 4009:
            logger.error(
                "BeaverNet: protocol version not supported (4009); "
                "this integration needs an update. Stopping."
            )
            return "stop"
        if code == 1001:
            logger.info("BeaverNet: server going away (deploy); reconnecting at once")
            return "immediate"
        logger.info(f"BeaverNet: connection closed (code {code}); reconnecting with backoff")
        return "backoff"

    async def _on_welcome(self, data: dict):
        upstream = data.get("upstream") or {}
        self._upstream_id = upstream.get("id")
        self._upstream_name = upstream.get("name")
        limits = data.get("limits") or {}
        max_in = int(limits.get("max_in", 131072))
        self._frame_size = min(OUT_FRAME_SIZE, max_in)
        await self._save_state()
        created = " (created)" if data.get("created") else ""
        logger.info(
            f"BeaverNet: connected to upstream {self._upstream_name!r} "
            f"[{self._upstream_id}]{created}"
        )
        if config.beavernet.auto_register:
            asyncio.ensure_future(self._register_models())

    # -- incoming message handling -------------------------------------------

    def _handle_text(self, ws, raw: str) -> bool:
        """Handle one JSON control message. Returns True on drain."""
        try:
            data = json.loads(raw)
        except ValueError:
            logger.warning("BeaverNet: malformed JSON from server; reconnecting")
            asyncio.ensure_future(ws.close(code=4008))
            return False
        if not isinstance(data, dict) or not isinstance(data.get("t"), str):
            logger.warning("BeaverNet: malformed control message; reconnecting")
            asyncio.ensure_future(ws.close(code=4008))
            return False

        kind = data["t"]
        if kind == "request":
            rid = data.get("id")
            if not isinstance(rid, str) or rid in self._done or rid in self._pending:
                return False
            self._pending[rid] = _Request(
                rid, data.get("method", ""), data.get("path", ""), data.get("headers") or {}
            )
        elif kind == "body_end":
            rid = data.get("id")
            req = self._pending.pop(rid, None)
            if req is None:
                return False  # cancelled or unknown id
            self._running[rid] = req
            # Bind the cleanup to THIS connection's state: after a drain the
            # manager resets the dicts and ids restart at r1 on the new socket.
            req.task = asyncio.create_task(
                self._run_request(ws, req, self._running, self._done)
            )
        elif kind == "cancel":
            rid = data.get("id")
            self._done.add(rid)
            self._pending.pop(rid, None)
            req = self._running.get(rid)
            if req is not None:
                # Let the ASGI app see http.disconnect (aborts generation),
                # then stop the proxy task. Nothing more is sent for this id.
                req.disconnect.set()
                if req.task is not None:
                    req.task.cancel()
        elif kind == "drain":
            logger.info("BeaverNet: drain requested (server deploy); opening a new connection")
            return True
        # Unknown kinds (and welcome repeats) are ignored per protocol.
        return False

    def _handle_binary(self, ws, data: bytes):
        if len(data) < 1:
            return
        length = data[0]
        if length == 0 or length > 64 or len(data) < 1 + length:
            logger.warning("BeaverNet: bad binary frame prefix; reconnecting")
            asyncio.ensure_future(ws.close(code=4008))
            return
        rid = data[1 : 1 + length].decode("ascii", errors="replace")
        req = self._pending.get(rid)
        if req is None:
            return  # unknown/finished id
        if len(req.body) + len(data) - 1 - length > MAX_REQUEST_BODY:
            self._pending.pop(rid, None)
            self._done.add(rid)
            asyncio.ensure_future(
                self._send_error(ws, rid, "local", "request body exceeds the agent's size limit")
            )
            return
        req.body.extend(data[1 + length :])

    # -- outgoing frames ------------------------------------------------------

    async def _send_json(self, ws, obj: dict):
        if ws.closed:
            return
        try:
            await ws.send_str(json.dumps(obj))
        except (ConnectionError, RuntimeError):
            pass

    async def _send_body(self, ws, rid: str, payload: bytes):
        if ws.closed or not payload:
            return
        prefix = bytes([len(rid)]) + rid.encode("ascii")
        try:
            for i in range(0, len(payload), self._frame_size):
                await ws.send_bytes(prefix + payload[i : i + self._frame_size])
        except (ConnectionError, RuntimeError):
            pass

    async def _send_head(self, ws, rid: str, status: int, content_type: str):
        await self._send_json(
            ws,
            {"t": "head", "id": rid, "status": status, "headers": {"content-type": content_type}},
        )

    async def _send_end(self, ws, rid: str):
        await self._send_json(ws, {"t": "end", "id": rid})

    async def _send_error(self, ws, rid: str, kind: str, message: str):
        await self._send_json(
            ws, {"t": "error", "id": rid, "kind": kind, "message": str(message)[:300]}
        )

    # -- request serving (in-process ASGI) -------------------------------------

    async def _run_request(self, ws, req: _Request, running: dict, done: set):
        rid = req.id

        async def on_head(status: int, content_type: str):
            await self._send_head(ws, rid, status, content_type)

        async def on_body(chunk: bytes):
            await self._send_body(ws, rid, chunk)

        async def on_end():
            await self._send_end(ws, rid)

        try:
            if f"{req.method} {req.path}" not in allowed_paths():
                await self._send_error(ws, rid, "refused", f"path not served: {req.method} {req.path}")
                return
            await self._call_asgi(
                req.method,
                req.path,
                req.headers,
                bytes(req.body),
                req.disconnect,
                on_head,
                on_body,
                on_end,
            )
        except asyncio.CancelledError:
            # Caller went away (cancel / connection loss): send nothing more.
            pass
        except Exception as e:
            # An error may also come after head (the local stream broke).
            await self._send_error(ws, rid, "local", f"{type(e).__name__}: {e}")
        finally:
            running.pop(rid, None)
            done.add(rid)

    async def _call_asgi(
        self,
        method: str,
        path: str,
        headers: dict,
        body: bytes,
        disconnect: asyncio.Event,
        on_head,
        on_body,
        on_end,
    ):
        """Run one request through this process's own ASGI app.

        The answer is exactly what the HTTP API would have given: same routers,
        auth, validation and streaming. ``disconnect`` turns into an ASGI
        http.disconnect, which tabby's DisconnectHandler polls.
        """
        import common.auth as auth

        req_headers = {str(k).lower(): str(v) for k, v in headers.items()}
        req_headers.setdefault("content-type", "application/json")
        req_headers["host"] = f"{self.host}:{self.port}"
        # Marks the origin for tabby's per-request summary log
        # (common/request_summary.py); never leaves this process.
        req_headers["x-tabby-source"] = "beavernet"
        # Per-remote-tenant cache isolation: the agent authenticates every remote
        # request with the SAME local key, so derive a stable tenant token from the
        # remote credential the relay forwards (its authorization header, or an
        # explicit tenant/user header). effective_cache_salt mixes this into the
        # namespace so remote tenants isolate from each other and from the local
        # key -- and cross-tenant eviction tiers the previous lineage to the cold
        # store instead of discarding it. Hashed here; the raw credential is never
        # persisted. No remote credential -> no token (local-key namespace).
        _remote_cred = (req_headers.get("authorization")
                        or req_headers.get("x-beavernet-user")
                        or req_headers.get("x-forwarded-user") or "")
        _remote_tenant = None
        if _remote_cred:
            import hashlib
            _remote_tenant = hashlib.sha256(_remote_cred.encode("utf8")).hexdigest()[:32]
        # Loop protection: pass the hop header through (protocol requirement).
        # Local credentials stay in this process; use the API (non-admin) key so
        # /v1/models lists only what is loaded, as BeaverNet expects.
        if not auth.DISABLE_AUTH and auth.AUTH_KEYS is not None:
            req_headers["x-api-key"] = auth.AUTH_KEYS.api_key

        request_sent = False

        async def receive():
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            kind = message["type"]
            if kind == "http.response.start":
                raw_headers = message.get("headers") or []
                content_type = "application/json"
                for name, value in raw_headers:
                    if name.decode("latin1").lower() == "content-type":
                        content_type = value.decode("latin1")
                        break
                await on_head(int(message["status"]), content_type)
            elif kind == "http.response.body":
                chunk = message.get("body", b"")
                if chunk:
                    await on_body(chunk)
                if not message.get("more_body", False):
                    await on_end()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("utf8"),
            "query_string": b"",
            "root_path": "",
            "headers": [
                (name.encode("latin1"), value.encode("latin1"))
                for name, value in req_headers.items()
            ],
            "client": ("127.0.0.1", 0),
            "server": (self.host, self.port),
        }
        # Mark the origin so model.py can capture the BeaverNet-specific
        # beavernet.max_reprocess_tokens cap onto the job (the gate
        # itself runs in a worker thread, off this ContextVar).
        _source_token = auth.current_source.set("beavernet")
        _tenant_token = auth.current_remote_tenant.set(_remote_tenant)
        try:
            await self.app(scope, receive, send)
        finally:
            auth.current_remote_tenant.reset(_tenant_token)
            auth.current_source.reset(_source_token)

    async def _local_get(self, path: str) -> tuple[int, bytes]:
        """GET a local route in-process, buffering the (small) answer."""
        status_box = [0]
        chunks = bytearray()
        disconnect = asyncio.Event()

        async def on_head(status, content_type):
            status_box[0] = status

        async def on_body(chunk):
            chunks.extend(chunk)

        async def on_end():
            pass

        await self._call_asgi("GET", path, {}, b"", disconnect, on_head, on_body, on_end)
        return status_box[0], bytes(chunks)

    # -- model registration (provider REST API) --------------------------------

    def _api_base(self) -> str:
        url = self.url
        if url.startswith("wss://"):
            url = "https://" + url[len("wss://") :]
        elif url.startswith("ws://"):
            url = "http://" + url[len("ws://") :]
        return url.rsplit("/agent", 1)[0]

    async def _register_models(self):
        """Select the loaded model on the upstream (unlisted unless configured).

        Never touches an already-selected model, so dashboard choices (listing,
        limits) survive reconnects. Capability checks are NOT run here (they
        use the GPU); start them from the dashboard when wanted.
        """
        if not config.beavernet.auto_register or not self._upstream_id:
            return
        status, body = await self._local_get("/v1/model")
        if status != 200:
            return  # no model loaded
        try:
            model_id = json.loads(body).get("id")
        except ValueError:
            return
        if not model_id or model_id == self._registered_model:
            return

        base = self._api_base()
        headers = {"Authorization": f"Bearer {config.beavernet.api_key}"}
        timeout = aiohttp.ClientTimeout(total=30)
        try:
            async with self._session.get(
                f"{base}/upstreams", headers=headers, timeout=timeout
            ) as resp:
                if resp.status != 200:
                    logger.warning(
                        f"BeaverNet: could not read upstreams (HTTP {resp.status}); "
                        "model registration skipped"
                    )
                    return
                upstreams = (await resp.json()).get("data") or []
            mine = next((u for u in upstreams if u.get("id") == self._upstream_id), None)
            if mine is None:
                return
            selected = {m.get("model") for m in mine.get("models") or []}
            if model_id in selected:
                self._registered_model = model_id
                return
            async with self._session.post(
                f"{base}/upstreams/{self._upstream_id}/models",
                headers=headers,
                timeout=timeout,
                json={"model": model_id, "listed": bool(config.beavernet.listed)},
            ) as resp:
                if resp.status in (200, 201):
                    self._registered_model = model_id
                    listed = "listed" if config.beavernet.listed else "unlisted"
                    logger.info(
                        f"BeaverNet: registered model {model_id!r} on upstream "
                        f"{self._upstream_name!r} ({listed})"
                    )
                elif resp.status == 409:
                    logger.warning(
                        "BeaverNet: upstream is at the 10-model limit; "
                        f"could not register {model_id!r}"
                    )
                else:
                    text = await resp.text()
                    logger.warning(
                        f"BeaverNet: model registration failed (HTTP {resp.status}): {text[:200]}"
                    )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"BeaverNet: model registration error: {e}")

    async def _model_watch(self):
        """Keep the upstream's selection in step when the loaded model changes."""
        while True:
            await asyncio.sleep(60)
            try:
                await self._register_models()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"BeaverNet: model watch error: {e}")


def start_beavernet(app, host: str, port: int) -> Optional[asyncio.Task]:
    """Start the built-in agent if configured. Called from start_api."""
    cfg = config.beavernet
    if not cfg.enable:
        return None
    if not cfg.api_key:
        logger.error(
            "BeaverNet: beavernet.enable is set but beavernet.api_key is missing. "
            "Create a key at https://net.beaverai.org/account. Not connecting."
        )
        return None
    agent = BeaverNetAgent(app, host, port)
    logger.info(f"BeaverNet: sharing enabled; connecting to {agent.url}")
    return asyncio.create_task(agent.run(), name="beavernet-agent")


async def stop_beavernet(task: asyncio.Task):
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
