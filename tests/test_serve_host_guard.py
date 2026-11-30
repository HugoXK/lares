"""Un authenticated binds must stay on loopback; the guard lives in LaresServer."""

import contextlib
import io
import itertools
import os
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

from lares import cli
from lares import server as server_module
from lares.config import Config
from lares.service import App

# Not one of these is true of an address family this server cannot bind.
FAMILY_REFUSAL_FORBIDDEN = (
    "not loopback",
    "would be reachable",
    "authentication is disabled",
    "--token",
    "--allow-unauthenticated-public",
    "Traceback",
    "gaierror",
)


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
        for host in ("127.0.0.1", "127.0.0.2", "::ffff:127.0.0.1"):
            self.assertTrue(server_module.is_loopback_bind_host(host), host)
        # `::1` and `::` are IPv6: this AF_INET listener cannot bind them, so
        # they are not loopback here even though `::1` is loopback in the stack.
        for host in ("", None, "0.0.0.0", "::", "::1", "10.0.0.5", "2001:db8::1"):
            self.assertFalse(server_module.is_loopback_bind_host(host), repr(host))

    def test_public_ipv6_in_a_mixed_set_rejects_the_whole_set(self):
        # `#196` documents "every address it resolves to must be loopback"; a
        # public IPv6 entry next to a loopback IPv4 one used to be skipped, so
        # the set was accepted and the contract silently narrowed.
        resolver = _resolve("2001:db8::1", "127.0.0.1")
        with mock.patch("socket.getaddrinfo", resolver):
            self.assertFalse(server_module.is_loopback_bind_host("mixed.example"))
            with self.assertRaises(server_module.UnsupportedBindFamily) as raised:
                server_module.loopback_bind_sockaddr("mixed.example", 0)
        message = str(raised.exception)
        self.assertIn("mixed.example", message)
        self.assertNotIn("not loopback", message)
        self.assertNotIn("would be reachable", message)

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


# One representative of every entry type the classifier can see.  The zone-id
# form is non-loopback IPv6; the mapped forms normalise through ``ipv4_mapped``.
ENTRY_TYPES = {
    "v4-loopback": "127.0.0.1",
    "v4-public": "8.8.8.8",
    "v6-loopback": "::1",
    "v6-public": "2001:db8::1",
    "mapped-loopback": "::ffff:127.0.0.1",
    "mapped-public": "::ffff:8.8.8.8",
    "zone-id": "fe80::1%eth0",
}
PUBLIC_V4_TYPES = {"v4-public", "mapped-public"}
NON_LOOPBACK_V6_TYPES = {"v6-public", "zone-id"}
LOOPBACK_TYPES = {"v4-loopback", "v6-loopback", "mapped-loopback"}


def _classify(order):
    """(class, value) for the resolved set in the given order."""

    resolved = [ENTRY_TYPES[name] for name in order]
    with mock.patch("socket.getaddrinfo", _resolve(*resolved)):
        try:
            return "return", server_module.loopback_bind_sockaddr("pair.example", 0)
        except server_module.UnsupportedBindFamily:
            return "raise", None


class ResolvedSetOrderTests(unittest.TestCase):
    """The refusal class is decided over the whole set, not the first entry."""

    def test_every_mixed_pair_agrees_in_both_orders(self):
        for first, second in itertools.permutations(sorted(ENTRY_TYPES), 2):
            names = {first, second}
            forward = _classify((first, second))
            reverse = _classify((second, first))
            expected = "raise" if names & NON_LOOPBACK_V6_TYPES and not names & PUBLIC_V4_TYPES else "return"
            with self.subTest(pair=(first, second)):
                self.assertEqual(forward, reverse)
                self.assertEqual(forward[0], expected)
                candidates = [ENTRY_TYPES[first], ENTRY_TYPES[second]]
                for order in (candidates, list(reversed(candidates))):
                    with mock.patch("socket.getaddrinfo", _resolve(*order)):
                        loop = server_module.is_loopback_bind_host("pair.example")
                    self.assertEqual(loop, names <= LOOPBACK_TYPES)

    def test_public_ipv4_beat_public_ipv6_in_both_orders(self):
        for order in (("v6-public", "v4-public"), ("v4-public", "v6-public")):
            with self.subTest(order=order):
                self.assertEqual(_classify(order), ("return", None))
                with mock.patch("socket.getaddrinfo", _resolve(*[ENTRY_TYPES[n] for n in order])):
                    self.assertFalse(server_module.is_loopback_bind_host("pair.example"))

    def test_mapped_public_forms_still_refuse_as_exposure(self):
        for address in ("::ffff:8.8.8.8", "::ffff:0.0.0.0"):
            with self.subTest(address=address), mock.patch(
                "socket.getaddrinfo", _resolve(address)
            ):
                self.assertIsNone(server_module.loopback_bind_sockaddr("mapped.example", 0))
                self.assertFalse(server_module.is_loopback_bind_host("mapped.example"))

    def test_all_loopback_orders_return_the_ipv4(self):
        for order in (("v6-loopback", "v4-loopback"), ("v4-loopback", "v6-loopback")):
            with self.subTest(order=order):
                self.assertEqual(_classify(order), ("return", ("127.0.0.1", 0)))


class UnsupportedBindFamilyTests(unittest.TestCase):
    """An IPv6-only host is refused as a family problem, not as exposure."""

    def setUp(self):
        env = mock.patch.dict(
            os.environ, {"LARES_DATABASE_URL": "memory"}, clear=False
        )
        env.start()
        self.addCleanup(env.stop)

    def assert_family_message(self, error, host):
        message = str(error)
        self.assertIsInstance(error, server_module.UnsafeBindError)
        self.assertIn(host, message)
        self.assertIn("IPv6", message)
        for word in FAMILY_REFUSAL_FORBIDDEN:
            self.assertNotIn(word, message)

    def test_ipv6_literals_raise_the_family_refusal(self):
        for host in ("::1", "::", "2001:db8::1"):
            with self.assertRaises(server_module.UnsupportedBindFamily) as raised:
                server_module.loopback_bind_sockaddr(host, 0)
            self.assert_family_message(raised.exception, host)

    def test_mapped_literal_normalises_to_ipv4(self):
        self.assertEqual(
            server_module.loopback_bind_sockaddr("::ffff:127.0.0.1", 0),
            ("127.0.0.1", 0),
        )

    def test_library_refuses_ipv6_without_attempting_a_bind(self):
        spy = _BindSpy()
        with spy, self.assertRaises(server_module.UnsafeBindError) as raised:
            server_module.LaresServer(App(), host="::1", port=0)
        self.assert_family_message(raised.exception, "::1")
        self.assertEqual(spy.addresses, [])

    def test_ipv6_only_name_is_resolved_once(self):
        resolver = mock.Mock(side_effect=_resolve("::1"))
        with mock.patch("socket.getaddrinfo", resolver):
            with self.assertRaises(server_module.UnsupportedBindFamily) as raised:
                server_module.LaresServer(App(), host="ip6-localhost", port=0)
        self.assertEqual(resolver.call_count, 1)
        self.assert_family_message(raised.exception, "ip6-localhost")

    def test_mapped_only_name_is_accepted(self):
        spy = _BindSpy()
        with mock.patch("socket.getaddrinfo", _resolve("::ffff:127.0.0.1")), spy:
            server = server_module.LaresServer(App(), host="mapped.example", port=0)
        self.addCleanup(server.server_close)
        self.assertEqual(spy.addresses, [("127.0.0.1", 0)])
        self.assertEqual(server.server_address[0], "127.0.0.1")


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

    def assert_family_refused(self, code, out, err, host):
        self.assertEqual(code, 2)
        self.assertNotIn("Lares listening", out)
        self.assertIn(host, err)
        self.assertIn("IPv6", err)
        for word in FAMILY_REFUSAL_FORBIDDEN:
            self.assertNotIn(word, err)

    def test_cli_ipv6_refusals_name_the_family(self):
        cases = (
            (["serve", "--host", "::1"], "::1"),
            (["serve", "--host", "::1", "--token", "t"], "::1"),
            (["serve", "--host", "::1", "--allow-unauthenticated-public"], "::1"),
        )
        for argv, host in cases:
            port = _free_port()
            spy = _BindSpy()
            with spy:
                code, out, err = self._cli(argv + ["--port", str(port)])
            self.assert_family_refused(code, out, err, host)
            self.assertEqual(spy.addresses, [], argv)
            with self.assertRaises(ConnectionRefusedError):
                with socket.create_connection(("127.0.0.1", port), timeout=2):
                    pass
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", port))

    def test_public_ipv4_host_refuses(self):
        self._refusal("0.0.0.0")

    def test_ipv6_wildcard_refuses(self):
        port = _free_port()
        spy = _BindSpy()
        with spy:
            code, out, err = self._serve(host="::", port=port)
        self.assert_family_refused(code, out, err, "::")
        self.assertEqual(spy.addresses, [])
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))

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


    def test_mixed_public_resolution_refuses_as_exposure_once(self):
        port = _free_port()
        spy = _BindSpy()
        app = App()
        with mock.patch("socket.getaddrinfo", _resolve("2001:db8::1", "8.8.8.8")), spy, \
                mock.patch.object(app, "stop_extraction_worker") as stop, \
                mock.patch.object(app.repo, "close") as close:
            code, out, err = self._capture(
                server_module.serve, app=app, host="mixed.example", port=port,
                config=Config(database_url="memory"),
            )
        self.assertEqual(code, 2)
        self.assertEqual(len(err.strip().splitlines()), 1)
        self.assertIn("mixed.example", err)
        self.assertIn("--allow-unauthenticated-public", err)
        self.assertNotIn("IPv6", err)
        self.assertEqual(spy.addresses, [])
        self.assertEqual(stop.call_count, 1)
        self.assertEqual(close.call_count, 1)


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
        # IPv6-only resolution is now a family refusal, not a sockaddr the
        # AF_INET server socket would later fail to bind.
        with mock.patch("socket.getaddrinfo", _resolve("::1")):
            with self.assertRaises(server_module.UnsupportedBindFamily):
                server_module.loopback_bind_sockaddr("localhost", 0)
        for host in ("", None, "0.0.0.0"):
            self.assertIsNone(server_module.loopback_bind_sockaddr(host), repr(host))
        with self.assertRaises(server_module.UnsupportedBindFamily):
            server_module.loopback_bind_sockaddr("::", 0)

    def test_accept_path_resolves_exactly_once(self):
        resolver = mock.Mock(side_effect=_resolve("127.0.0.1", "::1"))
        with mock.patch("socket.getaddrinfo", resolver):
            server = server_module.LaresServer(App(), host="localhost", port=0)
        self.addCleanup(server.server_close)
        self.assertEqual(resolver.call_count, 1)
        self.assertEqual(server.server_address[0], "127.0.0.1")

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


class MappedBindCliTests(unittest.TestCase):
    """`::ffff:127.0.0.1` is loopback; the listener must come up on IPv4."""

    def setUp(self):
        env = mock.patch.dict(
            os.environ, {"LARES_DATABASE_URL": "memory"}, clear=False
        )
        env.start()
        self.addCleanup(env.stop)

    def _start(self, *args):
        port = _free_port()
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        process = subprocess.Popen(
            [
                sys.executable, "-m", "lares", "serve",
                "--host", "::ffff:127.0.0.1", "--port", str(port), *args,
            ],
            cwd=root,
            env=dict(os.environ, LARES_DATABASE_URL="memory"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.addCleanup(self._stop, process)
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    return port
            except OSError:
                if process.poll() is not None:
                    out, err = process.communicate()
                    self.fail(f"exit {process.returncode}\n{out}\n{err}")
                time.sleep(0.05)
        self.fail("the mapped host never started listening on 127.0.0.1")

    def _stop(self, process):
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                stream.close()

    def _status(self, port, token=None):
        request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/dsar/u1/export")
        if token is not None:
            request.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status
        except urllib.error.HTTPError as error:
            error.close()
            return error.code

    def test_mapped_host_starts_and_serves_without_auth(self):
        port = self._start()
        self.assertEqual(self._status(port), 200)

    def test_mapped_host_with_token_still_enforces_auth(self):
        port = self._start("--token", "t")
        self.assertEqual(self._status(port), 401)
        self.assertEqual(self._status(port, token="t"), 200)
