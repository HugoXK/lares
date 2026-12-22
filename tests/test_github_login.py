"""Exercise redirects, cookie boundaries and real tenant-scoped HTTP dispatch."""

import json
import threading
import unittest
from http.client import HTTPConnection
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from lares.app import App
from lares.config import Config
from lares.github_login import Login
from lares.server import LaresServer


class GitHubTests(unittest.TestCase):
    def setUp(self):
        self.origin = "https://home.example"
        self.config = Config(
            github_origin="https://HOME.example:443/", github_client_id="client", github_client_secret="server-only"
        )
        self.server = LaresServer(App(auth_secret="s" * 40), port=0, config=self.config)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, path, headers=None, body=None, method=None):
        conn = HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=5)
        try:
            conn.request(
                method or ("GET" if body is None else "POST"),
                path,
                json.dumps(body) if body is not None else None,
                headers or {},
            )
            response = conn.getresponse()
            return response.status, dict(response.getheaders()), json.loads(response.read())
        finally:
            conn.close()

    def login(self, uid):
        status, headers, _ = self.request("/auth/github")
        self.assertEqual(status, 303)
        params = parse_qs(urlsplit(headers["Location"]).query)
        self.assertEqual(params["redirect_uri"], [self.origin + "/auth/github/callback"])
        self.assertEqual(params["code_challenge_method"], ["S256"])
        callback = "/auth/github/callback?code=abc&state=" + params["state"][0]
        flow = {"Cookie": headers["Set-Cookie"].split(";")[0]}
        with patch(
            "lares.github_login.github_json",
            side_effect=[{"access_token": "provider-secret"}, {"id": uid, "login": "same-name"}],
        ) as provider:
            status, result, _ = self.request(callback, flow)
            self.assertEqual(result["Location"], "/")
            self.assertIn("code_verifier", provider.call_args_list[0].kwargs["form"])
            self.assertEqual(self.request(callback, flow)[1]["Location"], "/?login=failed")
            self.assertEqual(provider.call_count, 2)
        cookie = result["Set-Cookie"]
        for attribute in ("HttpOnly", "Secure", "SameSite=Lax", "__Host-"):
            self.assertIn(attribute, cookie)
        auth = {"Cookie": cookie.split(";")[0], "Origin": self.origin}
        status, headers, data = self.request("/auth/me", auth)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertNotIn("provider-secret", str(data))
        self.assertEqual(data["session"]["tenant"], f"gh_{uid}")
        auth["X-Lares-Session"] = data["session"]["csrf"]
        return auth

    def test_private_spaces(self):
        a, b = self.login(10), self.login(20)
        chars = "/v1/characters"
        convs = "/v1/conversations"
        self.assertEqual(self.request(chars)[0], 401)
        status, _, lar = self.request(chars, a, {"name": "Fern", "tenant_id": "gh_20"})
        self.assertEqual(status, 201, lar)
        key = lar["id"]
        changes = {"canon": ["Tea before coffee."], "drift_threshold": 3}
        self.assertEqual(self.request(chars + "/" + key, b, changes, "PATCH")[0], 404)
        status, _, updated = self.request(chars + "/" + key, a, changes, "PATCH")
        self.assertEqual(status, 200, updated)
        self.assertEqual(updated["persona"]["canon"], changes["canon"])
        self.assertEqual(self.request(chars, b)[2]["items"], [])
        self.assertEqual(self.request(chars + "/" + key, b)[0], 404)
        self.assertEqual(self.request(convs, b, {"character_id": key})[0], 404)
        status, _, conv = self.request(convs, a, {"character_id": key})
        self.assertEqual(status, 201, conv)
        messages = convs + "/" + conv["id"] + "/messages"
        self.assertEqual(self.request(messages, b)[0], 404)
        self.assertEqual(self.request(messages, b, {"text": "hello"})[0], 404)
        self.assertEqual(self.request(chars + "/" + key + "/memories", b)[0], 404)
        self.assertEqual(self.request("/v1/auth/session", a, {})[0], 403)
        self.assertEqual(self.request(chars, self.login(10))[2]["items"][0]["id"], key)

    def test_origin_rotation_logout(self):
        auth = self.login(1)
        stale = dict(auth, Cookie=self.login(2)["Cookie"])
        self.assertEqual(self.request("/v1/characters", stale)[0], 401)
        self.assertEqual(
            self.request("/auth/logout", dict(auth, Origin="https://other.example"), {})[0], 403
        )
        self.assertEqual(self.request("/auth/logout", auth, {})[0], 200)
        self.assertEqual(self.request("/v1/characters", auth)[0], 401)
        self.assertIsNone(self.request("/auth/me", auth)[2]["session"])

    def test_config_and_state(self):
        with self.assertRaises(ValueError):
            Login(self.config, None)
        with self.assertRaises(ValueError):
            Login(
                Config(
                    github_origin="http://external.example",
                    github_client_id="id",
                    github_client_secret="secret",
                ),
                "s" * 40,
            )
        flow = self.request("/auth/github")[1]["Set-Cookie"].split(";")[0]
        with patch("lares.github_login.github_json") as provider:
            result = self.request("/auth/github/callback?state=x&code=y", {"Cookie": flow})
            self.assertEqual(result[1]["Location"], "/?login=failed")
            provider.assert_not_called()
