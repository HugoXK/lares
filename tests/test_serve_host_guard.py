"""Un authenticated binds must stay on loopback; the guard lives in LaresServer."""

import contextlib
import io
import os
import socket
import unittest
from unittest import mock

from lares import cli
from lares import server as server_module
from lares.config import Config
from lares.service import App


def _free_port():
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


def _infos(addresses, port=0):
    def one(address):
        family = socket.AF_INET6 if ":" in address else socket.AF_INET
        sockaddr = (address, port, 0, 0) if ":" in address else (address, port)
        return (family, socket.SOCK_STREAM, 6, "", sockaddr)

    return [one(address) for address in addresses]


def _resolve(*addresses):
    return lambda host, port, *args, **kwargs: _infos(addresses, port or 0)


class _BindSpy:
    """Record socket binds so "no listener" is asserted on the bind itself."""

    def __enter__(self):
        self.addresses = []
        self._real = socket.socket.bind
        # A bound method is not a descriptor, so it must be wrapped: patching
        # with ``self._bind`` itself would be called as ``_bind(address)``.
        self._patch = mock.patch.object(
            socket.socket, "bind", lambda sock, address: self._bind(sock, address)
        )
        self._patch.start()
        return self

    def _bind(self, sock, address):
        self.addresses.append(address)
        return self._real(sock, address)

    def __exit__(self, *exc_info):
        self._patch.stop()
        return False


class ClassificationTests(unittest.TestCase):
    def test_literal_matrix(self):
        for host in ("127.0.0.1", "127.0.0.2", "::1", "::ffff:127.0.0.1"):
            self.assertTrue(server_module.is_loopback_bind_host(host), host)
        for host in ("", None, "0.0.0.0", "::", "10.0.0.5", "2001:db8::1"):
            self.assertFalse(server_module.is_loopback_bind_host(host), repr(host))

    def test_names_and_resolution_failures(self):
        cases = [
            (_resolve("127.0.0.1", "::1"), "localhost", True),
            (_resolve("192.0.2.1"), "public.example", False),
            (_resolve("127.0.0.1", "192.0.2.1"), "mixed.example", False),
            (
                mock.Mock(side_effect=socket.gaierror(socket.EAI_NONAME, "x")),
                "broken.example",
                False,
            ),
            (_resolve(), "empty.example", False),
        ]
        for resolver, host, expected in cases:
            with mock.patch("socket.getaddrinfo", resolver):
                self.assertEqual(
                    server_module.is_loopback_bind_host(host), expected, host
                )


class ServeGuardTests(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(
            os.environ, {"LARES_DATABASE_URL": "memory"}, clear=False
        )
        env.start()
        self.addCleanup(env.stop)
        forever = mock.patch.object(
            server_module.LaresServer, "serve_forever", lambda server: None
        )
        forever.start()
        self.addCleanup(forever.stop)

    def _capture(self, function, *args, **kwargs):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = function(*args, **kwargs)
            except SystemExit as error:
                code = error.code
        return code, out.getvalue(), err.getvalue()


    def _serve(self, **kwargs):
        kwargs.setdefault("config", Config(database_url="memory"))
        return self._capture(server_module.serve, **kwargs)

    def _cli(self, argv, env=None):
        with mock.patch.dict(os.environ, env or {}, clear=False):
            return self._capture(cli.main, argv)

    def assert_refused(self, code, out, err, host):
        self.assertNotEqual(code, 0)
        self.assertNotIn("Lares listening", out)
        self.assertIn("refus", err.lower())
        expected = (
            host,
            "/v1/dsar/{user_id}/export",
            "/v1/dsar/{user_id}/erase",
            "--allow-unauthenticated-public",
        )
        for fragment in expected:
            self.assertIn(fragment, err)

    def _refusal(self, host, resolver=None, cli_argv=None, env=None):
        port = _free_port()
        spy = _BindSpy()
        context = mock.patch("socket.getaddrinfo", resolver) if resolver else contextlib.nullcontext()
        with context, spy:
            if cli_argv is None:
                code, out, err = self._serve(host=host, port=port)
            else:
                code, out, err = self._cli(cli_argv + ["--port", str(port)], env=env)
        self.assert_refused(code, out, err, host)
        self.assertEqual(spy.addresses, [], "a socket bind was attempted")
        with self.assertRaises(ConnectionRefusedError):
            with socket.create_connection(("127.0.0.1", port), timeout=2):
                pass
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))

    def test_public_ipv4_host_refuses(self):
        self._refusal("0.0.0.0")

    def test_ipv6_wildcard_refuses(self):
        self._refusal("::")

    def test_empty_server_host_refuses(self):
        spy = _BindSpy()
        with spy, self.assertRaises(server_module.UnsafeBindError) as raised:
            server_module.LaresServer(App(), host="")
        error = str(raised.exception)
        self.assertIn("--allow-unauthenticated-public", error)
        self.assertEqual(spy.addresses, [])

    def test_empty_lares_host_with_empty_cli_host_refuses(self):
        self._refusal("''", cli_argv=["serve", "--host", ""], env={"LARES_HOST": ""})

    def test_name_resolving_off_box_refuses(self):
        self._refusal("public.example", resolver=_resolve("192.0.2.1"))

    def test_unresolvable_name_refuses(self):
        self._refusal("broken.example", resolver=mock.Mock(
            side_effect=socket.gaierror(socket.EAI_NONAME, "x")
        ))

    def test_refusal_is_resolution_based_not_string_based(self):
        # A loopback literal is refused once resolution says it binds the
        # wildcard: the guard judges addresses, never the spelling.
        self._refusal("127.0.0.1", resolver=_resolve("0.0.0.0"))

    def _start(self, **kwargs):
        code, out, err = self._serve(**kwargs)
        self.assertEqual(code, 0, err)
        self.assertIn("Lares listening", out)
        return out, err

    def test_loopback_starts_silently(self):
        for host in ("127.0.0.1", "localhost"):
            _, err = self._start(host=host, port=0)
            self.assertEqual(err, "", host)
        # `--host ""` alone is not this card's case: `host or config.host`
        # resolves it to the loopback default and nothing is exposed.
        code, out, err = self._cli(["serve", "--host", "", "--port", "0"])
        self.assertEqual((code, err), (0, ""))
        self.assertIn("Lares listening", out)

    def test_public_host_starts_with_token_argument(self):
        out, _ = self._start(host="0.0.0.0", port=0, token="s3cret")
        self.assertIn("Bearer token required.", out)

    def test_public_host_starts_with_lares_token_env(self):
        with mock.patch.dict(os.environ, {"LARES_TOKEN": "s3cret"}, clear=False):
            code, out, err = self._serve(host="0.0.0.0", port=0, config=None)
        self.assertEqual(code, 0, err)
        self.assertIn("Bearer token required.", out)

    def test_public_host_starts_with_auth_secret_env(self):
        with mock.patch.dict(
            os.environ, {"LARES_AUTH_SECRET": "s3cret"}, clear=False
        ):
            code, out, err = self._serve(host="0.0.0.0", port=0, config=None)
        self.assertEqual(code, 0, err)
        self.assertIn("Bearer token required.", out)

    def test_opt_out_starts_with_one_loud_warning_line(self):
        out, err = self._start(
            host="0.0.0.0", port=0, allow_unauthenticated_public=True
        )
        self.assertIn("Lares listening", out)
        self.assertEqual(len(err.strip().splitlines()), 1)
        code, out, err = self._cli(
            ["serve", "--host", "0.0.0.0", "--port", "0",
             "--allow-unauthenticated-public"]
        )
        self.assertEqual(code, 0, err)
        self.assertIn("Lares listening", out)
        self.assertIn("--allow-unauthenticated-public", err)
        for fragment in (
            "--allow-unauthenticated-public",
            "0.0.0.0",
            "/v1/dsar/{user_id}/export",
            "/v1/dsar/{user_id}/erase",
        ):
            self.assertIn(fragment, err)

    def test_help_names_the_flag_and_the_credentials(self):
        _, out, _ = self._cli(["serve", "--help"])
        for fragment in (
            "--allow-unauthenticated-public",
            "LARES_TOKEN",
            "LARES_AUTH_SECRET",
        ):
            self.assertIn(fragment, out)

    def test_loopback_without_token_keeps_the_local_mode_bypass(self):
        # Not weakened: local mode still serves DSAR for the local operator.
        status, _ = App().dispatch("GET", "/v1/dsar/u1/export", {})
        self.assertEqual(status, 200)


class BindAddressPinningTests(unittest.TestCase):
    """The listener must sit on the very address the guard approved."""

    def setUp(self):
        env = mock.patch.dict(
            os.environ, {"LARES_DATABASE_URL": "memory"}, clear=False
        )
        env.start()
        self.addCleanup(env.stop)

    def test_guard_returns_the_sockaddr_it_approved(self):
        with mock.patch("socket.getaddrinfo", _resolve("127.0.0.1", "::1")):
            self.assertEqual(
                server_module.loopback_bind_sockaddr("localhost", 0),
                ("127.0.0.1", 0),
            )
        # IPv6-only loopback still classifies as loopback, it just is not the
        # address the AF_INET server socket can take.
        with mock.patch("socket.getaddrinfo", _resolve("::1")):
            self.assertEqual(
                server_module.loopback_bind_sockaddr("localhost", 0), ("::1", 0)
            )
        for host in ("", None, "0.0.0.0", "::"):
            self.assertIsNone(server_module.loopback_bind_sockaddr(host), repr(host))

    def test_accept_path_binds_the_approved_numeric_address(self):
        spy = _BindSpy()
        with mock.patch("socket.getaddrinfo", _resolve("127.0.0.1")), spy:
            server = server_module.LaresServer(App(), host="localhost", port=0)
        self.addCleanup(server.server_close)
        # A host string is resolved again inside bind(); only a numeric
        # sockaddr guarantees that what was judged is what was bound.
        self.assertEqual(spy.addresses, [("127.0.0.1", 0)])
        bound = server.server_address
        self.assertEqual(bound[0], "127.0.0.1")
        self.assertTrue(server_module._is_loopback_address(str(bound[0])))

    def test_a_listener_that_lands_off_the_approved_address_is_closed(self):
        real_bind = socket.socket.bind

        def bind_elsewhere(sock, address):
            return real_bind(sock, ("0.0.0.0", address[1]))

        with mock.patch.object(socket.socket, "bind", bind_elsewhere):
            with self.assertRaises(server_module.UnsafeBindError) as raised:
                server_module.LaresServer(App(), host="127.0.0.1", port=0)
        self.assertIn("--allow-unauthenticated-public", str(raised.exception))
