"""A way to the internet for the phone in a test, without changing this computer's network settings.

Answers the phone's DNS questions for a fixed list of hosts with this computer's own address on the cable, and passes
the bytes of port 443 on to the host that the TLS greeting names. It sees only encrypted bytes; the phone checks the
real certificate. Only the phone's address is served (boot word `bmllm.net_role=helper`). Ends with the script that starts it.
"""
import socket, struct, threading

HOSTS = ("huggingface.co", ".huggingface.co", ".hf.co")
PHONE = "192.168.77.1"


def allowed(name):
    name = name.lower().rstrip(".")
    return any(name == h or (h[0] == "." and name.endswith(h)) for h in HOSTS)


def question(data):
    at, labels = 12, []
    while data[at]:
        labels.append(data[at + 1:at + 1 + data[at]].decode("ascii")); at += 1 + data[at]
    return ".".join(labels), at + 5


def greeting_name(data):
    """The server name in a TLS ClientHello, or None."""
    at = 5 + 4 + 2 + 32
    at += 1 + data[at]
    at += 2 + struct.unpack(">H", data[at:at + 2])[0]
    at += 1 + data[at]
    end = at + 2 + struct.unpack(">H", data[at:at + 2])[0]; at += 2
    while at + 4 <= end:
        kind, size = struct.unpack(">HH", data[at:at + 4]); at += 4
        if kind == 0:
            n = struct.unpack(">H", data[at + 3:at + 5])[0]
            return data[at + 5:at + 5 + n].decode("ascii")
        at += size
    return None


class Relay:
    def __init__(self, own):
        self.own, self.names, self.passed, self.up = own, [], {}, []
        self.dns = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); self.dns.bind(("", 53))
        self.tls = socket.socket(); self.tls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.tls.bind(("", 443)); self.tls.listen(8)
        for run in (self.serve_dns, self.serve_tls):
            threading.Thread(target=run, daemon=True).start()

    def serve_dns(self):
        while True:
            data, who = self.dns.recvfrom(1500)
            if who[0] != PHONE:
                continue
            try:
                name, end = question(data)
            except (IndexError, UnicodeDecodeError):
                continue
            self.names.append(name)
            good = allowed(name)
            head = data[:2] + (b"\x81\x80" if good else b"\x81\x83") + struct.pack(">HHHH", 1, int(good), 0, 0)
            answer = b"\xc0\x0c\x00\x01\x00\x01" + struct.pack(">IH", 30, 4) + socket.inet_aton(self.own) if good else b""
            self.dns.sendto(head + data[12:end] + answer, who)

    def serve_tls(self):
        while True:
            conn, who = self.tls.accept()
            if who[0] != PHONE:
                conn.close(); continue
            threading.Thread(target=self.carry, args=(conn,), daemon=True).start()

    def carry(self, conn):
        try:
            conn.settimeout(15); first = b""
            while len(first) < 5 or len(first) < 5 + struct.unpack(">H", first[3:5])[0]:
                more = conn.recv(4096)
                if not more:
                    return conn.close()
                first += more
            name = greeting_name(first)
            if not name or not allowed(name):
                return conn.close()
            out = socket.create_connection((name, 443), 15); out.sendall(first)
        except (OSError, IndexError, struct.error, UnicodeDecodeError):
            return conn.close()
        for s in (conn, out):
            s.settimeout(60)
        self.up.append((conn, out))
        threading.Thread(target=self.pipe, args=(conn, out, None), daemon=True).start()
        self.pipe(out, conn, name)

    def pipe(self, a, b, name):
        try:
            while data := a.recv(65536):
                b.sendall(data)
                if name:
                    self.passed[name] = self.passed.get(name, 0) + len(data)
        except OSError:
            pass
        try:
            b.shutdown(socket.SHUT_WR)
        except OSError:
            pass

    def cut(self):
        """Break every connection now, as a network does that goes away."""
        for pair in self.up:
            for s in pair:
                try: s.shutdown(socket.SHUT_RDWR)
                except OSError: pass
        self.up.clear()
