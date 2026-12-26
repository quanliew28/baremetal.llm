#!/usr/bin/env python3
"""The companion against a fake phone, and the page's functions in node."""

import base64
import contextlib
import hashlib
import http.client
import io
import pathlib
import shutil
import socket
import subprocess
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import companion

CODE = "483920"


class Phone(BaseHTTPRequestHandler):
    """Records what came, and answers as the test set it up."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.take()

    def do_POST(self):
        self.take()

    def take(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        fake = self.server
        fake.seen.append((self.command, self.path, dict(self.headers), body))
        if fake.delay:
            time.sleep(fake.delay)
        status, answer, short, pause = fake.answer
        self.send_response(status)
        if short is not None:
            self.send_header("Content-Length", str(len(answer) + short))
        self.send_header("Set-Cookie", "from=phone")
        self.end_headers()
        if pause:
            self.wfile.write(answer[:100])
            self.wfile.flush()
            pause.wait(5)
            self.wfile.write(answer[100:])
        else:
            self.wfile.write(answer)


def serve(server):
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    return server


class Case(unittest.TestCase):
    def setUp(self):
        self.phone = serve(ThreadingHTTPServer(("127.0.0.1", 0), Phone))
        self.phone.handle_error = lambda *a: None
        self.phone.seen, self.phone.delay = [], 0
        self.reply(200, b"{}")
        self.out = io.StringIO()
        capture = [contextlib.redirect_stdout(self.out), contextlib.redirect_stderr(self.out)]
        for c in capture:
            c.__enter__()
            self.addCleanup(c.__exit__, None, None, None)
        self.server = serve(companion.Companion(0, ("127.0.0.1", self.phone.server_address[1])))
        self.host = self.server.hosts[0]
        self.addCleanup(self.stop, self.phone)
        self.addCleanup(self.stop, self.server)

    def stop(self, server):
        server.shutdown()
        server.server_close()

    def reply(self, status, body, short=0, pause=None):
        self.phone.answer = (status, body, short, pause)

    def ask(self, method, path, body=None, host=None, origin="own", code=CODE, extra=()):
        """A request as the page sends it, unless told otherwise."""
        c = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=10)
        self.addCleanup(c.close)
        c.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        c.putheader("Host", host or self.host)
        if origin == "own":
            origin = "http://" + self.host if method == "POST" else None
        if origin:
            c.putheader("Origin", origin)
        if code is not None:
            c.putheader("X-Code", code)
        if method == "POST" and not any(n == "Content-Length" for n, _ in extra):
            c.putheader("Content-Length", str(len(body or b"")))
        for name, value in extra:
            c.putheader(name, value)
        c.endheaders(body)
        return c.getresponse()

    def status(self, *args, **kw):
        r = self.ask(*args, **kw)
        r.read()
        return r.status


class Routes(Case):
    def test_each_route_is_forwarded(self):
        for method, path, body in (
                ("GET", "/api/chat?v=18446744073709551615&n=3&h=0", None),
                ("GET", "/api/said", None),
                ("POST", "/api/send?with=1", "What is this?".encode()),
                ("POST", "/api/stop", b""),
                ("POST", "/api/new", b""),
                ("POST", "/api/speak", b""),
                ("POST", "/api/picture?w=2&h=1&at=0", bytes(range(6))),
                ("POST", "/api/sound?n=2&at=0", b"\x01\x02\x03\x04")):
            self.phone.seen.clear()
            self.assertEqual(self.status(method, path, body), 200, path)
            got_method, got_path, headers, got_body = self.phone.seen[0]
            self.assertEqual((got_method, got_path, got_body), (method, path, body or b""))
            self.assertEqual(headers["Host"], "127.0.0.1:%d" % self.phone.server_address[1])
            self.assertEqual(headers["X-Code"], CODE)
            want = {"Host", "X-Code", "Connection"} | ({"Content-Length"} if method == "POST" else set())
            self.assertEqual(set(headers), want, "the browser's headers stay here")

    def test_the_answer_is_passed_without_the_phones_headers(self):
        self.reply(200, b'{"v":"1"}')
        r = self.ask("GET", "/api/chat")
        self.assertEqual(r.read(), b'{"v":"1"}')
        self.assertEqual(r.getheader("Content-Type"), companion.JSON)
        self.assertIsNone(r.getheader("Set-Cookie"))
        self.assertIsNone(r.getheader("Access-Control-Allow-Origin"))
        self.reply(200, b"RIFF....")
        self.assertEqual(self.ask("GET", "/api/said").getheader("Content-Type"), "audio/wav")

    def test_refusals_of_the_phone_pass(self):
        for status in (401, 409, 429):
            self.reply(status, b'{"error":"no"}')
            r = self.ask("POST", "/api/send", b"hi")
            self.assertEqual((r.status, r.read()), (status, b'{"error":"no"}'))
        self.reply(302, b"")
        self.assertEqual(self.status("GET", "/api/chat"), 502)

    def test_nothing_else_is_forwarded(self):
        for method, path in (("GET", "/api/files?path="), ("GET", "/api/models"), ("POST", "/api/model"),
                             ("POST", "/api/disk"), ("GET", "/api/send"), ("POST", "/api/chat"),
                             ("GET", "/dav/"), ("GET", "/favicon.ico"), ("GET", "/api/chat/"),
                             ("GET", "/api/%63hat"), ("GET", "http://192.168.77.1/api/chat"),
                             ("GET", "/../companion.py"), ("GET", "/?x=1")):
            self.assertEqual(self.status(method, path, b"" if method == "POST" else None), 404, path)
        for method in ("PUT", "DELETE", "OPTIONS", "HEAD", "PROPFIND"):
            self.assertEqual(self.status(method, "/api/chat"), 501, method)
        for query in ("x=1", "v=a", "v=-1", "v=1&v=2", "v=", "v=1%0d%0a", "v=" + "9" * 21, "v=1&"):
            self.assertIn(self.status("GET", "/api/chat?" + query), (400,), query)
        self.assertEqual(self.phone.seen, [])


class Refused(Case):
    def test_other_names_for_this_server(self):
        port = self.server.server_address[1]
        for host in ("evil.example", "evil.example:%d" % port, "127.0.0.1", "192.168.77.1",
                     "127.0.0.1:%d" % (port + 1), "LOCALHOST:%d" % port):
            self.assertEqual(self.status("GET", "/", host=host), 421, host)
            self.assertEqual(self.status("GET", "/api/chat", host=host), 421, host)
        self.assertEqual(self.status("GET", "/", host="localhost:%d" % port), 200)
        self.assertEqual(self.phone.seen, [])

    def test_other_origins(self):
        port = self.server.server_address[1]
        for origin in ("http://evil.example", "null", "https://127.0.0.1:%d" % port,
                       "http://localhost:%d" % port, "http://127.0.0.1:%d" % (port + 1)):
            self.assertEqual(self.status("POST", "/api/stop", origin=origin), 403, origin)
            self.assertEqual(self.status("GET", "/api/chat", origin=origin), 403, origin)
        self.assertEqual(self.status("POST", "/api/stop", origin=None), 403)
        for site in ("cross-site", "same-site"):
            extra = [("Sec-Fetch-Site", site)]
            self.assertEqual(self.status("GET", "/api/said", extra=extra), 403)
            self.assertEqual(self.status("GET", "/worklet.js", extra=extra), 403)
            self.assertEqual(self.status("GET", "/", extra=extra), 200, "a link may open the page")
        self.assertEqual(self.phone.seen, [])

    def test_two_of_a_header(self):
        for name, value in (("Host", self.host), ("X-Code", CODE), ("Content-Length", "0"),
                            ("Origin", "http://" + self.host)):
            self.assertEqual(self.status("POST", "/api/stop", extra=[("Content-Length", "0"), (name, value)]
                                         if name == "Content-Length" else [(name, value)]), 400, name)
        self.assertEqual(self.phone.seen, [])

    def test_the_code_is_six_digits(self):
        for code in (None, "", "12345", "1234567", "abcdef", "123456, 1"):
            self.assertEqual(self.status("GET", "/api/chat", code=code), 401, code)
        self.assertEqual(self.phone.seen, [])


class Limits(Case):
    def test_bodies(self):
        most = companion.PHONE_BODY
        self.assertEqual(self.status("POST", "/api/sound?n=1&at=0", bytes(most)), 200)
        self.assertEqual(len(self.phone.seen[0][3]), most)
        self.assertEqual(self.status("POST", "/api/sound?n=1&at=0", bytes(most + 1)), 413)
        self.assertEqual(self.status("POST", "/api/stop", b"x"), 413)
        self.assertEqual(self.status("POST", "/api/send", extra=[("Content-Length", "-1")]), 411)
        self.assertEqual(self.status("POST", "/api/send", b"", extra=[("Transfer-Encoding", "chunked")]), 400)
        self.assertEqual(len(self.phone.seen), 1)

    def test_answers(self):
        self.reply(200, bytes(4097))
        self.assertEqual(self.status("POST", "/api/stop"), 502)
        self.reply(200, b"{}", short=None)
        self.assertEqual(self.status("GET", "/api/chat"), 502, "an answer of no stated length")

    def test_requests_at_the_phone(self):
        for _ in range(companion.MAX_UPSTREAM):
            self.server.upstream.acquire()
        self.assertEqual(self.status("GET", "/api/chat"), 503)
        self.assertEqual(self.status("GET", "/"), 200)

    def test_connections_and_the_time_one_may_take(self):
        address = self.server.server_address
        with mock.patch.object(companion, "CLIENT_DEADLINE", 0.6):
            idle = [socket.create_connection(address, timeout=5) for _ in range(companion.MAX_CONNECTIONS)]
            for s in idle:
                self.addCleanup(s.close)
            time.sleep(0.2)
            over = socket.create_connection(address, timeout=5)
            self.addCleanup(over.close)
            self.assertEqual(over.recv(1), b"", "one too many is closed at once")
            for s in idle:
                self.assertEqual(s.recv(1), b"", "a silent one is cut")
        time.sleep(0.2)
        self.assertEqual(self.status("GET", "/"), 200)


class Trouble(Case):
    def test_the_phone_is_gone(self):
        self.phone.shutdown()
        self.phone.server_close()
        for method, path, body in (("GET", "/api/chat", None), ("POST", "/api/sound?n=1&at=0", bytes(60000))):
            r = self.ask(method, path, body)
            self.assertEqual((r.status, r.read()), (502, b'{"error": "The phone cannot be reached."}'))

    def test_a_slow_phone(self):
        self.phone.delay = 0.6
        with mock.patch.object(companion, "PHONE_TIMEOUT", 0.2):
            self.assertEqual(self.status("GET", "/api/chat"), 504)
        with mock.patch.object(companion, "PHONE_TIMEOUT", 2):
            self.assertEqual(self.status("GET", "/api/chat"), 200)

    def test_a_cut_answer_stays_cut(self):
        self.reply(200, b"half", short=4)
        r = self.ask("GET", "/api/said")
        with self.assertRaises(http.client.IncompleteRead):
            r.read()

    def test_an_answer_is_streamed(self):
        rest = threading.Event()
        self.reply(200, bytes(100) + b"end", pause=rest)
        r = self.ask("GET", "/api/said")
        with mock.patch.object(companion, "CHUNK", 100):
            self.assertEqual(r.read(100), bytes(100), "before the phone has sent the rest")
        rest.set()
        self.assertEqual(r.read(), b"end")


class Private(Case):
    def test_nothing_is_logged(self):
        secret = b"a private question"
        self.status("POST", "/api/send", secret)
        self.status("POST", "/api/send", secret, code="111111", origin="http://evil.example")
        self.status("GET", "/api/nothing")
        self.phone.shutdown()
        self.phone.server_close()
        self.status("POST", "/api/send", secret)
        with mock.patch.object(companion.Handler, "forward", side_effect=ValueError(secret.decode())):
            with self.assertRaises((http.client.HTTPException, OSError)):
                self.status("GET", "/api/chat")
        time.sleep(0.2)
        self.assertEqual(self.out.getvalue(), "request failed: ValueError\n")

    def test_no_file_is_written(self):
        folder = pathlib.Path(__file__).parent
        before = sorted(p.name for p in folder.iterdir())
        self.status("POST", "/api/sound?n=2&at=0", b"abcd")
        self.assertEqual(sorted(p.name for p in folder.iterdir()), before)

    def test_only_the_loopback_address(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")


class Page(Case):
    def test_the_policy_allows_what_the_page_has_and_no_more(self):
        r = self.ask("GET", "/", code=None)
        page = r.read().decode()
        policy = dict(p.split(" ", 1) for p in r.getheader("Content-Security-Policy").split("; "))
        self.assertEqual(policy["default-src"], "'none'")
        self.assertEqual(policy["connect-src"], "'self'")
        self.assertEqual(policy["frame-ancestors"], "'none'")
        self.assertNotIn("unsafe", str(policy))
        for name, directive in (("pure", "script-src"), ("app", "script-src"), ("style", "style-src")):
            digest = hashlib.sha256(companion.inline(page, name).encode()).digest()
            self.assertIn("'sha256-%s'" % base64.b64encode(digest).decode(), policy[directive])
        self.assertIn("http://%s/worklet.js" % self.host, policy["script-src"])
        self.assertEqual(r.getheader("X-Frame-Options"), "DENY")
        self.assertEqual(r.getheader("Cache-Control"), "no-store")
        worklet = self.ask("GET", "/worklet.js", code=None)
        self.assertEqual(worklet.getheader("Content-Type"), "text/javascript; charset=utf-8")
        self.assertIn(b"registerProcessor('collect'", worklet.read())

    def test_no_outside_requests_and_no_inline_attributes(self):
        page = companion.PAGE.read_text(encoding="utf-8")
        for bad in (" style=", " onclick=", " onload=", "src=\"http", "href=", "@import", "url(",
                    "localStorage", "sessionStorage", "innerHTML", "console."):
            self.assertNotIn(bad, page)
        # The one address in it is the hint to the person.
        self.assertEqual(page.count("http://"), 1)

    def test_the_phones_address(self):
        self.assertEqual(companion.phone_address("192.168.77.1"), ("192.168.77.1", 80))
        self.assertEqual(companion.phone_address("10.0.0.2:8080"), ("10.0.0.2", 8080))
        for bad in ("phone.local", "1.2.3", "::1", "1.2.3.4:0", "1.2.3.4:70000", "1.2.3.4:x", "1.2.3.4/x"):
            with self.assertRaises(ValueError, msg=bad):
                companion.phone_address(bad)

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_the_pages_functions(self):
        script = pathlib.Path(__file__).with_name("test_page.js")
        done = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
