#!/usr/bin/env bash
# Counts how often a phone comes back that leaves USB by itself (Phase 29).
# For a phone started with bmllm.files=on bmllm.net=usb bmllm.usbtest=replug:N.
#
#   BMLLM_CODE=<access code> tools/phase29/replug.sh [N]   (default 100)
#
# Each time: the page goes away, answers again, still knows the access code,
# and a 1 MiB file goes there and back with the same SHA-256. About 8 seconds
# each. The cable stays in: this is not a test of a pulled cable.
# Exit status: 0 all came back, 1 one did not, 2 usage.
set -uo pipefail
[ -n "${BMLLM_CODE:-}" ] || { sed -n '2,12p' "$0" | cut -c3-; exit 2; }
exec python3 -I - "${1:-100}" "${BMLLM_URL:-http://192.168.77.1}" <<'P'
import base64, hashlib, http.client, json, os, sys, time
from urllib.parse import urlsplit

want, host = int(sys.argv[1]), urlsplit(sys.argv[2]).netloc
code = os.environ['BMLLM_CODE']
basic = {'Authorization': 'Basic ' + base64.b64encode(f'x:{code}'.encode()).decode()}

def ask(method, path, body=None, headers=None, timeout=2):
    c = http.client.HTTPConnection(host, timeout=timeout)
    try:
        c.request(method, path, body, headers or {'X-Code': code})
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()

def health(timeout=0.5):
    try:
        status, body = ask('GET', '/api/health', timeout=timeout)
        return json.loads(body) if status == 200 else None
    except (OSError, ValueError, http.client.HTTPException):
        return None

def wait(there, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if (health() is not None) == there:
            return True
        time.sleep(0.05)
    return False

if not wait(True, 30):
    sys.exit('no page with this code')
away, same, hottest = [], 0, 0
for i in range(want):
    if not wait(False, 45):
        print(f'{i + 1}: the page never went away'); break
    t = time.monotonic()
    if not wait(True, 30):
        print(f'{i + 1}: the page did not come back in 30 s'); break
    away.append(time.monotonic() - t)
    data = os.urandom(1 << 20)
    try:
        put, _ = ask('PUT', '/dav/replug.bin', data, basic)
        got, back = ask('GET', '/dav/replug.bin', None, basic)
        same += put in (200, 201, 204) and hashlib.sha256(back).digest() == hashlib.sha256(data).digest()
    except (OSError, http.client.HTTPException) as e:
        print(f'{i + 1}: file: {e}', flush=True)
    hottest = max(hottest, (health() or {}).get('temp_mc') or 0)
    if (i + 1) % 10 == 0:
        print(f'{i + 1} back, files equal {same}, away {min(away):.1f} to {max(away):.1f} s, {hottest} mC', flush=True)
try:
    ask('DELETE', '/dav/replug.bin', None, basic)
except (OSError, http.client.HTTPException):
    pass
good = len(away) == want and same == want
print('replug:', 'PASS' if good else 'FAIL', f'{len(away)} of {want} back, {same} files equal')
sys.exit(not good)
P
