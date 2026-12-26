#!/usr/bin/env python3
"""A page on this computer for the phone's chat, with its microphone and camera.

Browsers give those only to a secure page. `http://127.0.0.1` counts as one, the
phone's plain http does not. This serves that page and passes a fixed list of
requests on to the phone. It keeps nothing and logs nothing of what passes.
"""

import argparse
import base64
import hashlib
import http.client
import ipaddress
import json
import pathlib
import re
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = pathlib.Path(__file__).with_name("page.html")

# Connections from the browser, and of those the ones at the phone, which has
# ten and needs some for its own page.
MAX_CONNECTIONS = 16
MAX_UPSTREAM = 6
# A single read or write of the browser's socket, and the whole of a request.
CLIENT_TIMEOUT = 15.0
CLIENT_DEADLINE = 90.0
CONNECT_TIMEOUT = 5.0
# Longer than the phone holds a request for news (20 s).
PHONE_TIMEOUT = 30.0
CHUNK = 16 * 1024
# The phone takes at most this in one body.
PHONE_BODY = 64 * 1024

JSON = "application/json; charset=utf-8"

# method, path: (query names, largest body, largest answer, answer's type)
ROUTES = {
    ("GET", "/api/chat"): (("v", "n", "h"), 0, 4 << 20, JSON),
    ("GET", "/api/said"): ((), 0, 8 << 20, "audio/wav"),
    ("POST", "/api/send"): (("with",), PHONE_BODY, 4096, JSON),
    ("POST", "/api/stop"): ((), 0, 4096, JSON),
    ("POST", "/api/new"): ((), 0, 4096, JSON),
    ("POST", "/api/speak"): ((), 0, 4096, JSON),
    ("POST", "/api/picture"): (("w", "h", "at"), PHONE_BODY, 4096, JSON),
    ("POST", "/api/sound"): (("n", "at"), PHONE_BODY, 4096, JSON),
}
# Statuses of the phone that are passed on; any other is a 502.
PASSED = {200, 400, 401, 403, 404, 405, 409, 413, 421, 429, 431, 503}
SINGLE = ("Host", "Origin", "Content-Length", "X-Code", "Sec-Fetch-Site")

# A u64 has at most twenty digits.
NUMBER = re.compile(r"[0-9]{1,20}\Z")
CODE = re.compile(r"[0-9]{6}\Z")


def phone_address(text):
    """An IPv4 address with an optional port. No names: nothing is looked up."""
    host, colon, port = text.partition(":")
    ipaddress.IPv4Address(host)
    number = int(port) if colon else 80
    if not 0 < number < 65536:
        raise ValueError("no such port")
    return host, number


def inline(page, name):
    """What is between `<tag id="name">` and its end."""
    found = re.search(r'<(script|style) id="%s"[^>]*>(.*?)</\1>' % name, page, re.S)
    if not found:
        raise ValueError("the page has no block " + name)
    return found.group(2)


def digest(text):
    return "'sha256-%s'" % base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()


class Companion(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port, phone, page=PAGE):
        text = pathlib.Path(page).read_text(encoding="utf-8")
        self.page = text.encode()
        self.worklet = inline(text, "worklet").encode()
        self.scripts = [digest(inline(text, name)) for name in ("pure", "app")]
        self.style = digest(inline(text, "style"))
        self.phone = phone
        self.slots = threading.BoundedSemaphore(MAX_CONNECTIONS)
        self.upstream = threading.BoundedSemaphore(MAX_UPSTREAM)
        # Only the loopback address: nobody else on a network can reach this.
        super().__init__(("127.0.0.1", port), Handler)
        port = self.server_address[1]
        self.hosts = ("127.0.0.1:%d" % port, "localhost:%d" % port)

    def policy(self, host):
        return "; ".join((
            "default-src 'none'",
            "script-src %s http://%s/worklet.js" % (" ".join(self.scripts), host),
            "style-src " + self.style,
            "connect-src 'self'",
            "media-src blob:",
            "base-uri 'none'",
            "form-action 'none'",
            "frame-ancestors 'none'",
        ))

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        # However slowly the other end goes, it does not hold its place for ever.
        timer = threading.Timer(CLIENT_DEADLINE, cut, (request,))
        timer.daemon = True
        timer.start()
        try:
            super().process_request_thread(request, client_address)
        finally:
            timer.cancel()
            self.slots.release()

    def handle_error(self, request, client_address):
        # A traceback could show what was passing. The kind of error is enough.
        print("request failed:", sys.exc_info()[0].__name__, file=sys.stderr)


def cut(request):
    try:
        request.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


class Handler(BaseHTTPRequestHandler):
    timeout = CLIENT_TIMEOUT
    server_version = "companion"
    sys_version = ""
    # Bytes of the request's body not read yet.
    unread = 0

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.serve()

    def do_POST(self):
        self.serve()

    def serve(self):
        length = self.headers.get("Content-Length", "")
        self.unread = int(length) if NUMBER.match(length) else 0
        if any(len(self.headers.get_all(name, [])) > 1 for name in SINGLE):
            return self.refuse(400)
        host = self.headers.get("Host", "")
        # Another name that was made to point here is refused (DNS rebinding).
        if host not in self.server.hosts:
            return self.refuse(421)
        origin = self.headers.get("Origin")
        if origin is not None and origin != "http://" + host:
            return self.refuse(403)
        if self.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none"):
            # A link from elsewhere may open the page, and nothing more.
            if not (self.command == "GET" and self.path == "/"):
                return self.refuse(403)
        path, _, query = self.path.partition("?")
        if self.command == "GET" and path == "/" and not query:
            return self.give(self.server.page, "text/html; charset=utf-8", host)
        if self.command == "GET" and path == "/worklet.js" and not query:
            return self.give(self.server.worklet, "text/javascript; charset=utf-8", host)
        route = ROUTES.get((self.command, path))
        if route is None:
            return self.refuse(404)
        # A browser says where a change comes from. One that does not is no browser.
        if self.command == "POST" and origin is None:
            return self.refuse(403)
        self.forward(path, query, route)

    def give(self, body, kind, host):
        self.head(200, kind, len(body), self.server.policy(host))
        self.wfile.write(body)

    def head(self, status, kind, length, policy="default-src 'none'"):
        self.send_response(status)
        for name, value in (
            ("Content-Type", kind),
            ("Content-Length", str(length)),
            ("Content-Security-Policy", policy),
            ("Permissions-Policy", "camera=(self), microphone=(self)"),
            ("Cross-Origin-Opener-Policy", "same-origin"),
            ("Cross-Origin-Resource-Policy", "same-origin"),
            ("X-Content-Type-Options", "nosniff"),
            ("X-Frame-Options", "DENY"),
            ("Referrer-Policy", "no-referrer"),
            ("Cache-Control", "no-store"),
            ("Connection", "close"),
        ):
            self.send_header(name, value)
        self.end_headers()

    def refuse(self, status, why=None):
        # Closing on unread bytes can lose the answer, so a small body is read.
        if self.unread <= 2 * PHONE_BODY:
            while self.unread:
                piece = self.rfile.read1(min(self.unread, CHUNK))
                self.unread = self.unread - len(piece) if piece else 0
        body = json.dumps({"error": why} if why else {}).encode()
        self.head(status, JSON, len(body))
        self.wfile.write(body)

    def forward(self, path, query, route):
        names, body_limit, answer_limit, kind = route
        parts = []
        for pair in query.split("&") if query else []:
            name, _, value = pair.partition("=")
            if name not in names or name in dict(parts) or not NUMBER.match(value):
                return self.refuse(400)
            parts.append((name, value))
        code = self.headers.get("X-Code", "")
        if not CODE.match(code):
            return self.refuse(401)
        if self.headers.get("Transfer-Encoding"):
            return self.refuse(400)
        length = self.headers.get("Content-Length", "0" if self.command == "GET" else "")
        if not NUMBER.match(length):
            return self.refuse(411)
        if int(length) > body_limit:
            return self.refuse(413)
        if parts:
            path += "?" + "&".join("%s=%s" % part for part in parts)
        if not self.server.upstream.acquire(blocking=False):
            return self.refuse(503, "Too many requests are at the phone.")
        try:
            self.exchange(path, code, int(length), answer_limit, kind)
        finally:
            self.server.upstream.release()

    def exchange(self, path, code, length, answer_limit, kind):
        host, port = self.server.phone
        phone = http.client.HTTPConnection(host, port, timeout=CONNECT_TIMEOUT)
        answered = False
        try:
            phone.connect()
            phone.sock.settimeout(PHONE_TIMEOUT)
            # Only these headers go on: the browser's own stay here.
            phone.putrequest(self.command, path, skip_host=True, skip_accept_encoding=True)
            phone.putheader("Host", host if port == 80 else "%s:%d" % (host, port))
            phone.putheader("X-Code", code)
            if self.command == "POST":
                phone.putheader("Content-Length", str(length))
            phone.putheader("Connection", "close")
            phone.endheaders()
            left = length
            while left:
                piece = self.rfile.read1(min(left, CHUNK))
                if not piece:
                    return
                left -= len(piece)
                self.unread = left
                phone.send(piece)
            answer = phone.getresponse()
            size = answer.length
            if answer.status not in PASSED or size is None or size > answer_limit:
                return self.refuse(502, "The phone's answer was not understood.")
            answered = True
            self.head(answer.status, kind if answer.status == 200 else JSON, size)
            while size:
                piece = answer.read(min(size, CHUNK))
                if not piece:
                    # Short of the length: the browser sees that it was cut.
                    return
                self.wfile.write(piece)
                size -= len(piece)
        except socket.timeout:
            if not answered:
                self.refuse(504, "The phone did not answer in time.")
        except (OSError, http.client.HTTPException):
            if not answered:
                self.refuse(502, "The phone cannot be reached.")
        finally:
            phone.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("phone", nargs="?", default="192.168.77.1",
                        help="the phone's IPv4 address, with :port if not 80")
    parser.add_argument("--port", type=int, default=8737, help="the port of this page")
    args = parser.parse_args()
    try:
        phone = phone_address(args.phone)
    except ValueError:
        parser.error("the phone's address is an IPv4 address, like 192.168.77.1")
    server = Companion(args.port, phone)
    print("Open http://%s/ in a browser on this computer. Ctrl-C ends." % server.hosts[0], flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
