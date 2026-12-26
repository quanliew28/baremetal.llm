#!/usr/bin/env python3
"""Distribute independent inference jobs to explicitly configured phone APIs."""
import argparse
import concurrent.futures as futures
from dataclasses import dataclass, field
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlsplit

MAX_REPLY = 1 << 20
MAX_BATCH = 256
MAX_INPUT = 32768
NETWORKS = tuple(ipaddress.ip_network(n) for n in
                 ("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))


class Failure(Exception):
    """Only locally defined errors may be emitted in the job log."""


class Defer(Exception):
    """Re-rank a worker that warmed up since selection."""


class Unavailable(Failure):
    """A peer was unavailable. A different configured peer may be tried."""


@dataclass(frozen=True)
class Peer:
    name: str
    host: str
    port: int
    key: str = field(repr=False)
    tls: bool = False
    usb_forward: bool = False

    @classmethod
    def parse(cls, item):
        if not isinstance(item, dict) or set(item) - {"usb_forward"} != {"name", "url", "key_env"}:
            raise Failure("expected name, url and key_env")
        forward = item.get("usb_forward", False)
        if type(forward) is not bool or not all(isinstance(item[k], str) for k in ("name", "url", "key_env")):
            raise Failure("invalid configuration fields")
        name, env = item["name"], item["key_env"]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", name) or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", env):
            raise Failure("invalid peer name or key variable")
        try:
            url = urlsplit(item["url"])
            address = ipaddress.IPv4Address(url.hostname or "")
            port = url.port
        except ValueError:
            raise Failure("expected a local IPv4 endpoint") from None
        if (url.scheme not in ("http", "https") or url.username is not None
                or url.path not in ("", "/") or url.query or url.fragment or port == 0
                or not any(address in net for net in NETWORKS)):
            raise Failure("only explicit private or loopback API origins are supported")
        if forward and not address.is_loopback:
            raise Failure("USB forwarding requires a loopback endpoint")
        key = os.environ.get(env, "")
        if not re.fullmatch(r"[!-~]{1,512}", key):
            raise Failure(f"{name}: missing or invalid key variable")
        tls = url.scheme == "https"
        return cls(name, str(address), port or (443 if tls else 80), key, tls, forward)

    def call(self, path, timeout, body=None):
        connection = http.client.HTTPSConnection if self.tls else http.client.HTTPConnection
        conn = connection(self.host, self.port, timeout=timeout)
        try:
            headers = {"Content-Type": "application/json"}
            if path != "/health":
                headers["Authorization"] = "Bearer " + self.key
            if self.usb_forward:
                # The device accepts only its own HTTP Host on a forwarded USB wire.
                headers["Host"] = "192.168.77.1"
            data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
            conn.request("GET" if data is None else "POST", path, data, headers)
            response = conn.getresponse()
            if response.status in (429, 502, 503, 504):
                raise Unavailable(f"HTTP {response.status}")
            if response.status != 200:
                raise Failure(f"HTTP {response.status}")
            raw = response.read(MAX_REPLY + 1)
            if len(raw) > MAX_REPLY:
                raise Failure("oversized response")
            if response.length is not None and response.length > 0:
                raise Unavailable("incomplete response")
            return json.loads(raw)
        except (ValueError, RecursionError):
            raise Failure("invalid response") from None
        except (OSError, http.client.HTTPException):
            raise Unavailable("transport failure") from None
        finally:
            conn.close()

    def supports(self, model, timeout, profile=None):
        health = self.call("/health", timeout)
        if not isinstance(health, dict) or health.get("status") != "ok":
            raise Failure("invalid health response")
        if health.get("model_loaded") is not True:
            return False
        if health.get("busy") is not False:
            raise Unavailable("peer busy")
        data = self.call("/v1/models", timeout)
        if not isinstance(data, dict) or not isinstance(data.get("data"), list):
            raise Failure("invalid model list")
        if profile is not None:
            profile.update_health(data.get("worker", {}))
        return any(isinstance(m, dict) and m.get("id") == model for m in data["data"])

    def generate(self, model, prompt, tokens, timeout, profile=None):
        start = time.monotonic()
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "temperature": 0, "max_tokens": tokens, "stream": False}
        data = self.call("/v1/chat/completions", timeout, body)
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"]
            if data["model"] != model or not isinstance(text, str) or choice["finish_reason"] not in ("stop", "length"):
                raise Failure("unexpected model or reply")
            if profile is not None:
                count = data["usage"]["completion_tokens"]
                if type(count) is not int or not 0 <= count <= tokens:
                    raise Failure("invalid token count")
                profile.observe(count, time.monotonic() - start)
                profile.tokens += count
            return text, choice["finish_reason"]
        except (KeyError, TypeError, IndexError):
            raise Failure("invalid completion") from None


@dataclass
class Adaptive:
    """One profile per configured peer, updated by its exclusive worker."""
    peer: Peer
    policy: str = "balanced"
    rate: float = 0
    jobs: int = 0
    seconds: float = 0
    tokens: int = 0
    hardware: dict = field(default_factory=dict)

    @property
    def name(self):
        return self.peer.name

    def update_health(self, info):
        if not isinstance(info, dict):
            raise Failure("invalid hardware data")
        heat = info.get("heat", "unknown")
        if heat not in ("normal", "warm", "hot", "critical", "sensor lost", "unknown"):
            raise Failure("invalid heat state")
        self.hardware = {"heat": heat}
        for key in ("cores", "heap_free_bytes", "temp_mc"):
            value = info.get(key)
            if value is not None and type(value) is not int:
                raise Failure("invalid hardware data")
            self.hardware[key] = value
        if self.policy == "efficiency" and heat != "normal":
            raise Unavailable("efficiency requires normal heat")
        if heat in ("hot", "critical"):
            raise Unavailable("thermal pause")

    def observe(self, count, elapsed):
        if count and elapsed > 0:
            rate = count / elapsed
            self.rate = (self.rate + rate) / 2 if self.rate else rate

    def priority(self):
        return (self.hardware.get("heat") == "warm", -self.rate)

    def supports(self, model, timeout):
        if not self.peer.supports(model, timeout, self):
            return False
        if not self.rate:
            self.peer.generate(model, "Count from one to ten.", 8, timeout, self)
            self.tokens = 0
        return True

    def generate(self, model, prompt, tokens, timeout):
        warm = self.hardware.get("heat") == "warm"
        try:
            if not self.peer.supports(model, timeout, self):
                raise Unavailable("model unavailable")
        except Failure as error:
            raise Unavailable(str(error)) from None
        if not warm and self.hardware.get("heat") == "warm":
            raise Defer()
        before = time.monotonic()
        reply = self.peer.generate(model, prompt, tokens, timeout, self)
        self.seconds += time.monotonic() - before
        self.jobs += 1
        return reply

    def snapshot(self, elapsed):
        return dict(self.hardware, jobs=self.jobs, tokens=self.tokens,
                    tokens_per_second=round(self.rate, 2),
                    busy_pct=round(100 * self.seconds / max(elapsed, 1e-6), 1))


def load_peers(items):
    if not isinstance(items, list) or not 1 <= len(items) <= 16:
        raise Failure("configure 1 to 16 peers")
    peers = [Peer.parse(item) for item in items]
    if len({p.name for p in peers}) != len(peers) or len({(p.host, p.port) for p in peers}) != len(peers):
        raise Failure("duplicate peer")
    return peers


def dispatch(peers, model, prompts, tokens=64, timeout=60):
    """At most one outstanding job per endpoint. Quarantine failed peers for this batch."""
    if not 1 <= len(prompts) <= MAX_BATCH or not 1 <= tokens <= 128 or not 1 <= timeout <= 600:
        raise Failure("invalid batch, token budget or timeout")
    if not isinstance(model, str) or not model or len(model) > 256:
        raise Failure("invalid model name")
    if any(not isinstance(p, str) or not p.strip() or len(p.encode()) > MAX_INPUT for p in prompts):
        raise Failure("invalid or oversized prompt")
    if not 1 <= len(peers) <= 16:
        raise Failure("expected 1 to 16 peers")
    adaptive = isinstance(peers[0], Adaptive)
    output = [None] * len(prompts)
    attempts = [[] for _ in prompts]
    waiting = list(reversed(range(len(prompts))))
    issues = {}

    def run(peer, index):
        start = time.monotonic()
        text, finish = peer.generate(model, prompts[index], tokens, timeout)
        return {"index": index, "peer": peer.name, "text": text, "finish": finish,
                "ms": round(1000 * (time.monotonic() - start))}

    with futures.ThreadPoolExecutor(max_workers=len(peers)) as executor:
        ready = []
        standby = []
        def discover(candidates):
            checks = [(p, executor.submit(p.supports, model, timeout)) for p in candidates]
            for peer, check in checks:
                try:
                    if check.result():
                        ready.append(peer)
                        issues.pop(peer.name, None)
                    else:
                        issues[peer.name] = "model unavailable"
                except Failure as error:
                    issues[peer.name] = str(error)
                if peer.name in issues:
                    standby.append(peer)

        discover(peers)
        next_scan = 4
        active = {}
        while active or (ready and waiting):
            if adaptive:
                completed = sum(r is not None for r in output)
                if waiting and standby and completed >= next_scan:
                    candidates, standby = standby, []
                    discover(candidates)
                    next_scan = completed + 4
                ready.sort(key=lambda p: p.priority())
            while ready and waiting:
                if adaptive and active and (ready[0].policy == "efficiency" or
                        (ready[0].policy == "balanced" and ready[0].hardware.get("heat") == "warm")):
                    break
                peer, i = ready.pop(0), waiting.pop()
                attempts[i].append(peer.name)
                active[executor.submit(run, peer, i)] = (peer, i)
            if adaptive:
                print(json.dumps({"active": [p.name for p, _ in active.values()],
                                  "waiting": len(waiting), "issues": issues,
                                  "completed": completed,
                                  "utilization_pct": round(100 * len(active) / len(peers), 1),
                                  "idle": {p.name: round(p.rate, 2) for p in ready}}),
                      file=sys.stderr, flush=True)
            done, _ = futures.wait(active, return_when=futures.FIRST_COMPLETED)
            for job in done:
                peer, i = active.pop(job)
                try:
                    output[i] = job.result()
                    ready.append(peer)
                except Defer:
                    attempts[i].pop()
                    ready.append(peer)
                    waiting.append(i)
                except Unavailable as error:
                    issues[peer.name] = str(error)
                    waiting.append(i)
                except Failure as error:
                    output[i] = {"index": i, "peer": peer.name, "error": str(error)}
                    ready.append(peer)
    for i, item in enumerate(output):
        if item is None:
            output[i] = {"index": i, "error": "no eligible peer"}
        output[i]["attempts"] = attempts[i]
    return {"model": model, "issues": issues, "results": output}


def infer(peers, model, prompts, tokens=64, timeout=60, reduce=None):
    if not peers:
        raise Failure("no configured peers")
    report = dispatch(peers, model, prompts, tokens, timeout)
    if not reduce:
        return report
    if any("error" in r for r in report["results"]):
        report["reduction"] = {"error": "incomplete batch"}
        return report
    answers = [r["text"] for r in report["results"]]
    prompt = reduce + "\nPartial answers (JSON data):\n" + json.dumps(answers, ensure_ascii=False)
    eligible = [p for p in peers if p.name not in report["issues"]]
    if len(prompt.encode()) > MAX_INPUT:
        report["reduction"] = {"error": "combined answers too large"}
    elif not eligible:
        report["reduction"] = {"error": "no eligible peer"}
    else:
        result = dispatch(eligible, model, [prompt], tokens, timeout)
        report["reduction"] = result["results"][0]
        report["issues"].update(result["issues"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("model")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--reduce", metavar="INSTRUCTION", help="combine successful partial answers on one peer")
    parser.add_argument("--adaptive", action="store_true", help="benchmark and monitor trusted workers")
    parser.add_argument("--policy", choices=("balanced", "performance", "efficiency"))
    args = parser.parse_args()
    args.adaptive = args.adaptive or bool(args.policy)
    peers = load_peers(json.loads(args.config.read_text()))
    raw = sys.stdin.buffer.read((MAX_INPUT + 1) * MAX_BATCH + 1)
    if len(raw) > (MAX_INPUT + 1) * MAX_BATCH:
        raise Failure("input too large")
    prompts = raw.decode().splitlines()
    start = time.monotonic()
    if args.adaptive:
        peers = [Adaptive(p, args.policy or "balanced") for p in peers]
    report = infer(peers, args.model, prompts, args.tokens, args.timeout, args.reduce)
    if args.adaptive:
        elapsed = time.monotonic() - start
        report["workers"] = {p.name: p.snapshot(elapsed) for p in peers}
    print(json.dumps(report, ensure_ascii=False))
    return int(any("error" in r for r in report["results"]) or "error" in report.get("reduction", {}))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Failure, ValueError, OSError) as error:
        sys.exit(str(error) if isinstance(error, Failure) else "invalid input or unreadable configuration")
