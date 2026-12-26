"""Exercise two independent loopback copies of the repository's phone API."""
import contextlib
import http.client
import json
import os
import sys
import tempfile
from pathlib import Path
import socket
import subprocess
import select

from pool import Peer, dispatch, infer


@contextlib.contextmanager
def worker(name, model):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen(["target/release/examples/api_server", model, str(port)],
                            stdout=subprocess.PIPE, text=True)
    try:
        # Never rotate keys on an existing listener. Only provision the process we started.
        if not select.select([proc.stdout], [], [], 30)[0] or f"127.0.0.1:{port} " not in proc.stdout.readline():
            raise RuntimeError("local API failed to start")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request("POST", "/api/key", "new", {"X-Code": "314159"})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"local test key creation failed: {response.status}")
            key = json.loads(response.read())["key"]
        finally:
            conn.close()
        yield Peer(name, "127.0.0.1", port, key)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main():
    model = Path("models/smollm2-135m-instruct-q4_0.gguf")
    with worker("one", model) as a, worker("two", model) as b:
        name = a.call("/v1/models", 10)["data"][0]["id"]
        prompts = ["What is two plus two?", "Write one word for the sky.", "Name a fruit."]
        batch = infer([a, b], name, prompts, 12, reduce="Summarize the answers briefly.")
        print(json.dumps(batch), flush=True)
        assert [r["index"] for r in batch["results"]] == [0, 1, 2]
        assert {r["peer"] for r in batch["results"]} == {"one", "two"}
        assert all(r["text"] for r in batch["results"])
        assert batch["reduction"]["text"]
        assert dispatch([a], name, prompts[:1], 12)["results"][0]["text"] == batch["results"][0]["text"]
        # Exercise real CLI configuration, the USB forwarding Host header and
        # failover when a configured test worker refuses authentication.
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "peers.json"
            config.write_text(json.dumps([
                {"name": p.name, "url": f"http://127.0.0.1:{p.port}",
                 "key_env": "KEY_" + p.name.upper(), "usb_forward": True}
                for p in (a, b)
            ]))
            env = dict(os.environ, KEY_ONE=a.key, KEY_TWO=b.key)
            command = [sys.executable, "-B", "tools/phase41/pool.py", str(config), name, "--tokens", "12"]
            def submit():
                run = subprocess.run(command, input="\n".join(prompts), capture_output=True,
                                     text=True, timeout=30, env=env, check=True)
                assert all(p.key not in run.stdout + run.stderr for p in (a, b))
                return json.loads(run.stdout)
            both = submit()
            assert {r["peer"] for r in both["results"]} == {"one", "two"}
            command.append("--adaptive")
            measured = submit()
            for profile in measured["workers"].values():
                assert profile["jobs"] and profile["tokens_per_second"] > 0
                assert "cores" in profile
            bad = json.loads(config.read_text())
            bad[1]["key_env"] = "KEY_WRONG"
            env["KEY_WRONG"] = "test-invalid"
            config.write_text(json.dumps(bad))
            remaining = submit()
            assert remaining["issues"]["two"] == "HTTP 401"
            assert all(r["peer"] == "one" for r in remaining["results"])
    print("two workers, reduction and greedy parity: PASS")


if __name__ == "__main__":
    main()
