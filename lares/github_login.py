"""GitHub OAuth for one-process consoles. No provider tokens reach the browser."""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import re
import secrets
import threading
import time
from http.cookies import CookieError, SimpleCookie
from urllib.parse import parse_qs, urlencode, urlsplit

from .auth import sign_session

CALLBACK = "/auth/github/callback"
TTL = 8 * 3600
# Expose only console operations to cookies. In particular no session minting,
# operator APIs, bulk mutation, or arbitrary idempotency cache access.
ROUTES = {
    "GET": r"characters(?:/[^/]+(?:/memories)?)?|conversations(?:/[^/]+(?:/messages)?)?|relationships/[^/]+|turns/[^/]+/trace",
    "POST": r"characters|conversations(?:/[^/]+/(?:messages|regenerate|branch|rollback))?|memories/(?:undo|[^/]+/(?:pin|unpin))|proactive/decide",
    "PATCH": r"characters/lar_[0-9a-f]+|memories/(?!bulk$)[^/]+",
    "DELETE": r"memories/(?!bulk$)[^/]+",
}


def github_json(host, path, *, form=None, token=None):
    headers = {"Accept": "application/json", "User-Agent": "Lares"}
    if token:
        headers["Authorization"] = "Bearer " + token
    if form:
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    connection = http.client.HTTPSConnection(host, timeout=8)
    try:
        connection.request(
            "POST" if form else "GET", path, urlencode(form) if form else None, headers
        )
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError("GitHub unavailable")
        data = json.loads(response.read(65536))
        if not isinstance(data, dict):
            raise ValueError("Invalid GitHub response")
        return data
    finally:
        connection.close()


class Login:
    def __init__(self, config, secret):
        self.client = config.github_client_id
        self.secret = config.github_client_secret
        self.origin = config.github_origin.rstrip("/")
        self.enabled = bool(self.client or self.secret or self.origin)
        self.signing = secret
        self.lock = threading.Lock()
        self.flows = {}
        self.sessions = {}
        if not self.enabled:
            return
        url = urlsplit(self.origin)
        self.secure = url.scheme == "https"
        if not (
            self.client
            and self.secret
            and len(secret or "") >= 32
            and url.hostname
            and not url.username
            and not url.password
            and self.origin == f"{url.scheme}://{url.netloc}"
            and (
                self.secure
                or (url.scheme == "http" and url.hostname in ("127.0.0.1", "localhost", "::1"))
            )
        ):
            raise ValueError(
                "GitHub login requires client ID, secret, HTTPS origin "
                "(HTTP only on loopback) and a 32+ character LARES_AUTH_SECRET"
            )
        # Match the browser serialization used by the Origin header.
        host = f"[{url.hostname}]" if ":" in url.hostname else url.hostname
        default_port = 443 if self.secure else 80
        port = "" if url.port in (None, default_port) else f":{url.port}"
        self.origin = f"{url.scheme}://{host}{port}"
        self.prefix = "__Host-lares_" if self.secure else "lares_"

    def cookie(self, name, value, ttl):
        return f"{self.prefix}{name}={value}; Path=/; HttpOnly; SameSite=Lax; Max-Age={ttl}" + (
            "; Secure" if self.secure else ""
        )

    def lookup(self, handler, name, store, *, consume=False):
        jar = SimpleCookie()
        try:
            jar.load(handler.headers.get("Cookie", ""))
        except CookieError:
            return None
        cookie = jar.get(self.prefix + name)
        if cookie is None:
            return None
        with self.lock:
            entry = store.pop(cookie.value, None) if consume else store.get(cookie.value)
            if entry and entry["expires"] > time.time():
                return entry
        return None

    def save(self, store, entry, ttl):
        key = secrets.token_urlsafe(32)
        with self.lock:
            now = time.time()
            while store and (len(store) >= 10000 or next(iter(store.values()))["expires"] <= now):
                del store[next(iter(store))]
            store[key] = dict(entry, expires=int(now) + ttl)
        return key

    def start(self):
        verifier = secrets.token_urlsafe(48)
        state = secrets.token_urlsafe(32)
        challenge = hashlib.sha256(verifier.encode()).digest()
        flow = self.save(self.flows, dict(state=state, verifier=verifier), 600)
        params = urlencode(
            dict(
                client_id=self.client,
                redirect_uri=self.origin + CALLBACK,
                state=state,
                scope="",
                code_challenge_method="S256",
                code_challenge=base64.urlsafe_b64encode(challenge).decode().rstrip("="),
            )
        )
        return "https://github.com/login/oauth/authorize?" + params, self.cookie("flow", flow, 600)

    def finish(self, handler, query):
        flow = self.lookup(handler, "flow", self.flows, consume=True)
        args = parse_qs(query, max_num_fields=12)
        if not flow or args.get("state") != [flow["state"]] or len(args.get("code", [])) != 1:
            raise ValueError("Invalid login")
        result = github_json(
            "github.com",
            "/login/oauth/access_token",
            form=dict(
                client_id=self.client,
                client_secret=self.secret,
                code=args["code"][0],
                redirect_uri=self.origin + CALLBACK,
                code_verifier=flow["verifier"],
            ),
        )
        token = result.get("access_token")
        if not isinstance(token, str) or not token:
            raise ValueError("Authorization declined")
        user = github_json("api.github.com", "/user", token=token)
        uid = user.get("id")
        if type(uid) is not int or uid <= 0 or not isinstance(user.get("login"), str):
            raise ValueError("Missing GitHub identity")
        self.lookup(handler, "sid", self.sessions, consume=True)
        sid = self.save(
            self.sessions,
            dict(
                subject=f"github_{uid}",
                tenant=f"gh_{uid}",
                login=user["login"],
                csrf=secrets.token_urlsafe(32),
            ),
            TTL,
        )
        return "/", self.cookie("sid", sid, TTL)

    def handle(self, handler, parsed):
        """Return an HTTP status if handled, else continue normal dispatch."""
        path, method = parsed.path, handler.command
        headers = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}

        def reply(status, **data):
            handler._send_json(status, data, extra_headers=headers)
            return status

        if not self.enabled:
            if path == "/auth/me":
                return reply(200, github=False)
            return None
        if method == "GET" and path in ("/auth/github", CALLBACK):
            try:
                target, cookie = (
                    self.start() if path != CALLBACK else self.finish(handler, parsed.query)
                )
            except (ValueError, OSError, http.client.HTTPException):
                target, cookie = "/?login=failed", self.cookie("flow", "", 0)
            headers.update({"Location": target, "Set-Cookie": cookie})
            return reply(303)
        session = self.lookup(handler, "sid", self.sessions)
        if method == "GET" and path == "/auth/me":
            return reply(
                200,
                github=True,
                session=session,
                remaining=max(1, session["expires"] - time.time()) if session else 0,
            )
        logout = path == "/auth/logout" and method == "POST"
        if handler.headers.get("Authorization") and handler.headers.get("X-Lares-Session"):
            return reply(403, error={"code": "ambiguous_credentials"})
        if not logout and (not path.startswith("/v1/") or handler.headers.get("Authorization")):
            return None
        if not logout and not session and not handler.headers.get("X-Lares-Session"):
            return None  # Existing API authentication still applies.
        if not session or handler.headers.get("X-Lares-Session") != session["csrf"]:
            return reply(401, error={"code": "session_changed"})
        if method != "GET" and handler.headers.get("Origin") != self.origin:
            return reply(403, error={"code": "origin"})
        if logout:
            self.lookup(handler, "sid", self.sessions, consume=True)
            headers["Set-Cookie"] = self.cookie("sid", "", 0)
            return reply(200, signed_out=True)
        if not re.fullmatch(ROUTES.get(method, "(?!)"), path[4:]) or handler.headers.get(
            "Idempotency-Key"
        ):
            return reply(403, error={"code": "console_route"})
        signed, _ = sign_session(
            session["subject"], self.signing, ttl=60, tenant_id=session["tenant"]
        )
        del handler.headers["Cookie"]
        del handler.headers["X-Lares-Session"]
        handler.headers["Authorization"] = "Bearer " + signed
        handler._private_response = True
        return None
