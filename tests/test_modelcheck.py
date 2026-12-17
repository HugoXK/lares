"""``lares model check``: one tiny call, a truthful result, no secret (#681)."""

import contextlib
import io
import json
import os
import unittest
import urllib.error
from unittest.mock import patch

from lares import cli
from lares.config import Config
from lares.modelcheck import check_model


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class ModelCheckTests(unittest.TestCase):
    def _config(self, **overrides):
        values = {
            "model_base_url": "https://provider.test/v1",
            "model_api_key": "secret-key",
            "model_name": "deepseek-chat",
        }
        values.update(overrides)
        return Config(**values)

    def test_an_unconfigured_provider_is_reported_not_called(self):
        result = check_model(Config())
        self.assertFalse(result["ok"])
        self.assertFalse(result["configured"])
        self.assertEqual(result["reason"], "not_configured")

    def test_a_healthy_provider_reports_the_served_model(self):
        payload = {
            "model": "deepseek-chat-2026",
            "choices": [{"message": {"content": "pong"}}],
        }
        with patch(
            "lares.llm.urllib.request.urlopen", return_value=FakeResponse(payload)
        ):
            result = check_model(self._config())
        self.assertTrue(result["ok"])
        self.assertEqual(result["reply"], "pong")
        self.assertEqual(result["served_model"], "deepseek-chat-2026")

    def test_a_rejected_key_names_the_variable_not_the_secret(self):
        error = urllib.error.HTTPError(
            "https://provider.test/v1", 401, "unauthorized", {},
            io.BytesIO(b'{"error":"invalid key"}'),
        )
        with patch("lares.llm.urllib.request.urlopen", side_effect=error):
            result = check_model(self._config())
        self.assertFalse(result["ok"])
        self.assertEqual(result["provider_status"], 401)
        self.assertIn("LARES_MODEL_API_KEY", result["hint"])
        self.assertNotIn("secret-key", json.dumps(result))

    def test_a_body_that_echoes_the_key_reports_no_secret(self):
        # #681 review: the earlier body said "invalid key" and never echoed the
        # key, so ``assertNotIn`` held by construction. A provider that does
        # echo it (plus a key-shaped fragment of another key) is the case that
        # actually pins the property, and it is red on the pre-review code.
        error = urllib.error.HTTPError(
            "https://provider.test/v1", 401, "unauthorized", {},
            io.BytesIO(
                b'{"error":"bad key secret-key","other":"sk-live-OTHERKEY1234"}'
            ),
        )
        with patch("lares.llm.urllib.request.urlopen", side_effect=error):
            result = check_model(self._config())
        dumped = json.dumps(result)
        self.assertNotIn("secret-key", dumped)
        self.assertNotIn("sk-live-OTHERKEY1234", dumped)
        self.assertIn("[redacted:api-key]", result["detail"])
        self.assertIn("LARES_MODEL_API_KEY", result["hint"])

    def test_a_base_url_with_userinfo_reports_no_credential(self):
        # #681 review: ``https://key@host`` is a supported provider config, so
        # the reported URL must carry scheme/host/port/path only.
        payload = {
            "model": "deepseek-chat-2026",
            "choices": [{"message": {"content": "pong"}}],
        }
        config = self._config(
            model_base_url="https://sk-live-URLKEY@127.0.0.1:9/v1"
        )
        with patch(
            "lares.llm.urllib.request.urlopen", return_value=FakeResponse(payload)
        ):
            result = check_model(config)
        self.assertEqual(result["base_url"], "https://127.0.0.1:9/v1")
        self.assertNotIn("sk-live-URLKEY", json.dumps(result))

    def test_an_unknown_model_names_the_model_variable(self):
        error = urllib.error.HTTPError(
            "https://provider.test/v1", 404, "not found", {}, io.BytesIO(b"")
        )
        with patch("lares.llm.urllib.request.urlopen", side_effect=error):
            result = check_model(self._config())
        self.assertIn("LARES_MODEL_NAME", result["hint"])


class ModelCheckCliTests(unittest.TestCase):
    def _run(self, *argv, env=None):
        out = io.StringIO()
        with patch.dict(os.environ, env or {}, clear=False), \
                contextlib.redirect_stdout(out):
            code = cli.main(["model", "check", *argv])
        return code, out.getvalue()

    def test_json_success(self):
        env = {
            "LARES_MODEL_BASE_URL": "https://provider.test/v1",
            "LARES_MODEL_API_KEY": "secret-key",
            "LARES_MODEL_NAME": "deepseek-chat",
        }
        payload = {
            "model": "deepseek-chat",
            "choices": [{"message": {"content": "pong"}}],
        }
        with patch(
            "lares.llm.urllib.request.urlopen", return_value=FakeResponse(payload)
        ):
            code, out = self._run("--json", env=env)
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["ok"])

    def test_not_configured_exits_two(self):
        env = {"LARES_MODEL_BASE_URL": "", "LARES_MODEL_API_KEY": ""}
        code, out = self._run("--json", env=env)
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["reason"], "not_configured")


if __name__ == "__main__":
    unittest.main()
