#!/usr/bin/env bash
# A model writes while a large file goes both ways over WebDAV (Phase 29.7,
# Section 4 scenario E). For a phone that already runs with bmllm.files=on.
#
#   BMLLM_CODE=<access code> tools/phase29/combined.sh [MiB]   (default 1024)
#
# Prints the writing speed alone and beside the transfer, the longest turn of
# the main loop, the hottest reading, and whether the file came back the same.
# Fails when the model did not write for at least half of each part. Starts new
# chats: use it on a phone whose open chat may be left.
# Stops the transfer at 65 C or when the page no longer answers. About two
# minutes for 1024 MiB. Leaves no file on the phone or here.
# Exit status: 0 good, 1 a check failed, 2 usage.
set -uo pipefail
[ -n "${BMLLM_CODE:-}" ] || { sed -n '2,14p' "$0" | cut -c3-; exit 2; }
exec python3 -I - "${1:-1024}" "${BMLLM_URL:-http://192.168.77.1}" <<'P'
import base64, hashlib, http.client, json, os, random, sys, threading, time
from urllib.parse import urlsplit

mib, host = int(sys.argv[1]), urlsplit(sys.argv[2]).netloc
code = os.environ['BMLLM_CODE']
basic = {'Authorization': 'Basic ' + base64.b64encode(f'x:{code}'.encode()).decode()}
NAME = '/dav/combined-load.bin'
STOP_MC = 65_000
block = random.Random(29).randbytes(1 << 20)
stop = threading.Event()
health, failures = [], []

def ask(method, path, body=None, headers=None, timeout=10):
    c = http.client.HTTPConnection(host, timeout=timeout)
    try:
        c.request(method, path, body, headers or {'X-Code': code})
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()

def watch():
    """Health twice a second, oftener while idle; a new question whenever the model is idle."""
    silent = 0
    while not done.is_set():
        try:
            status, body = ask('GET', '/api/health', timeout=5)
            h = json.loads(body) if status == 200 else None
        except (OSError, ValueError, http.client.HTTPException):
            h = None
        if h is None:
            silent += 1
            if silent == 6:
                failures.append('the page stopped answering')
                stop.set()
        else:
            silent = 0
            health.append((time.monotonic(), h))
            if (h['temp_mc'] or 0) >= STOP_MC:
                failures.append(f"stopped at {h['temp_mc']} mC")
                stop.set()
            if not h['generating']:
                try:
                    ask('POST', '/api/new', '', timeout=5)  # or the context fills up
                    ask('POST', '/api/send', 'Tell me a long story about the sea.', timeout=5)
                except (OSError, http.client.HTTPException):
                    pass
        time.sleep(0.5 if h is None or h['generating'] else 0.1)

def blocks(digest):
    for i in range(mib):
        if stop.is_set():
            raise OSError('stopped')
        b = i.to_bytes(8, 'little') + block[8:]
        digest.update(b)
        yield b

def span(begin, end):
    seen = [(t, h) for t, h in health if begin <= t <= end]
    part = [h for _, h in seen]
    writing = [h for h in part if h['generating']]
    rates = sorted(h['decode_tok_s'] for h in writing if h['decode_tok_s'])
    # Of the time, not of the readings: an idle phone is read oftener.
    steps = [(b[0] - a[0], a[1]['generating']) for a, b in zip(seen, seen[1:])]
    share = int(100 * sum(t for t, on in steps if on) / max(sum(t for t, _ in steps), 0.001))
    if share < 50:
        failures.append(f'the model wrote in only {share} % of one part')
    temps = [h['temp_mc'] for h in part if h['temp_mc'] is not None]
    return (f"tok_s={rates[len(rates) // 2] if rates else None} readings={len(part)} writing={share}% "
            f"turn_max_ms={max((h['turn_max_ms'] for h in part), default=None)} "
            f"temp_max_mc={max(temps, default=None)}")

status, _ = ask('GET', '/api/health')
if status != 200:
    sys.exit(f'/api/health answers {status}: wrong code, or an older image')
done = threading.Event()
watcher = threading.Thread(target=watch)
watcher.start()
try:
    t0 = time.monotonic()
    stop.wait(20)
    t1 = time.monotonic()
    print('writing alone:   ', span(t0 + 3, t1), flush=True)
    sent, back = hashlib.sha256(), hashlib.sha256()
    c = http.client.HTTPConnection(host, timeout=60)
    c.request('PUT', NAME, blocks(sent), {**basic, 'Content-Length': str(mib << 20)})
    r = c.getresponse(); r.read()
    t2 = time.monotonic()
    print(f'with an upload:   {span(t1, t2)} status={r.status} mib_s={mib / (t2 - t1):.1f}', flush=True)
    if r.status not in (200, 201, 204):
        failures.append(f'upload answered {r.status}')
    c.request('GET', NAME, headers=basic)
    r = c.getresponse()
    got = 0
    while (b := r.read(1 << 20)) and not stop.is_set():
        back.update(b); got += len(b)
    t3 = time.monotonic()
    print(f'with a download:  {span(t2, t3)} status={r.status} mib_s={(got >> 20) / (t3 - t2):.1f}', flush=True)
    same = got == mib << 20 and sent.digest() == back.digest()
    print('SHA-256', 'equal' if same else 'DIFFERS')
    if not same:
        failures.append('the file came back different')
except (OSError, http.client.HTTPException) as e:
    failures.append(f'transfer: {e}')
finally:
    done.set(); watcher.join()
    for call in (('DELETE', NAME, None, basic), ('POST', '/api/stop', '')):
        try:
            ask(*call)
        except (OSError, http.client.HTTPException):
            pass
for f in failures:
    print('FAIL', f)
print('combined:', 'FAIL' if failures else 'PASS')
sys.exit(bool(failures))
P
