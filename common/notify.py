"""Opt-in ntfy push notifications (https://ntfy.sh).

Fires a non-blocking POST to an ntfy topic on configured server events (new
API-key registration requests, admin key add/remove/ban). Subscribe to the topic
with the ntfy Android/iOS app for native push. Config: ``notifications`` block
(common/config_models.py NotificationsConfig). Default OFF.

Design:
  - Fire-and-forget: the POST runs on a daemon thread so it never blocks or fails
    the triggering request (registration/key op). Errors are logged only.
  - stdlib urllib (no new dependency, no event-loop coupling).
  - Lazy config import to avoid import cycles with auth/registration.
"""

import base64
import threading
import urllib.request

from common.logger import xlogger


def _cfg():
    from common.tabby_config import config
    return getattr(config, "notifications", None)


def notify(event: str, title: str, message: str, *, tags=None, priority=None, click=None):
    """Send an ntfy notification for ``event`` if notifications are enabled and the
    event is selected. Never raises; never blocks the caller."""
    n = _cfg()
    if n is None or not n.enable:
        return
    if not n.topic or not n.url:
        return
    events = n.events or []
    if events and event not in events:
        return

    url = n.url.rstrip("/") + "/" + n.topic
    prio = int(priority if priority is not None else (n.priority or 3))
    prio = max(1, min(5, prio))
    headers = {
        "Title": title,
        "Priority": str(prio),
        "Content-Type": "text/plain; charset=utf-8",
    }
    # ntfy auth: access token (Bearer tk_...) wins; else username/password (Basic).
    if n.token:
        headers["Authorization"] = "Bearer " + n.token
    elif getattr(n, "username", None):
        cred = base64.b64encode(
            f"{n.username}:{getattr(n, 'password', '') or ''}".encode("utf-8")
        ).decode("ascii")
        headers["Authorization"] = "Basic " + cred
    if tags:
        headers["Tags"] = ",".join(tags)
    click_url = click or n.click_url
    if click_url:
        headers["Click"] = click_url
    body = message.encode("utf-8")

    def _post():
        try:
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=10) as resp:
                resp.read()
        except Exception as e:
            xlogger.warning(f"[notify] ntfy post failed ({type(e).__name__}: {e})")

    threading.Thread(target=_post, name="ntfy-notify", daemon=True).start()
