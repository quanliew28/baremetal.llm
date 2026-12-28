#!/usr/bin/env bash
# Verify a staged release directory produced by tools/release/stage.sh.
#
# Usage: tools/release/verify-stage.sh <dir>
#
# Checks: SHA256SUMS coverage and digests, archive extraction, LICENSE and
# notices in every archive, host binary `--version`, QEMU image manifest,
# provenance JSON (shape, artifact hashes/sizes, no private paths), and file
# naming patterns. Prints PASS/FAIL per check; exits 1 on any failure.
set -uo pipefail

if [ "$#" -ne 1 ]; then
    echo "usage: $0 <dir>" >&2
    exit 2
fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STAGE="$1"
if [ ! -d "$STAGE" ]; then
    echo "verify-stage.sh: not a directory: $STAGE" >&2
    exit 2
fi
STAGE="$(cd "$STAGE" && pwd)"
VERSION="$(tr -d '[:space:]' < "$REPO/VERSION")"
export STAGE VERSION

passes=0
failures=0
pass() { echo "PASS  $1${2:+ ($2)}"; passes=$((passes + 1)); }
fail() { echo "FAIL  $1${2:+ ($2)}"; failures=$((failures + 1)); }
report_tsv() { # stdin: status<TAB>name<TAB>reason
    local status name reason
    while IFS=$'\t' read -r status name reason; do
        [ -n "$status" ] || continue
        if [ "$status" = "PASS" ]; then pass "$name" "$reason"; else fail "$name" "$reason"; fi
    done
}

WORK="$(mktemp -d "${TMPDIR:-/tmp}/bmllm-verify-stage.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

# ---------------------------------------------------------------------------
# File names and required top-level layout.
# ---------------------------------------------------------------------------
run_name_checks() {
    python3 - <<'PY'
import fnmatch
import os

stage = os.environ["STAGE"]
v = os.environ["VERSION"]


def emit(status, name, reason=""):
    print(f"{status}\t{name}\t{reason}")


entries = sorted(os.listdir(stage))
required = [
    f"baremetal.llm-{v}-source.tar.gz",
    f"baremetal.llm-{v}-qemu-aarch64.tar.gz",
    "THIRD-PARTY-NOTICES.txt",
    "BUILD-PROVENANCE.json",
    "RELEASE-NOTES.md",
    "SHA256SUMS",
    "sbom",
]
missing = [e for e in required if e not in entries]
hosts = [e for e in entries if fnmatch.fnmatch(e, f"baremetal.llm-{v}-host-*.tar.gz")]
host_pattern = (
    len(hosts) == 1
    and len(hosts[0]) > len(f"baremetal.llm-{v}-host-.tar.gz")
    and " " not in hosts[0]
)
if missing:
    emit("FAIL", "required staged files", f"missing {missing[0]}")
else:
    emit("PASS", "required staged files", f"version {v}")
if not host_pattern:
    emit("FAIL", "host tarball name", f"expected exactly one baremetal.llm-{v}-host-<triple>.tar.gz, got {hosts}")
else:
    emit("PASS", "host tarball name", hosts[0])

apk_name = f"baremetal.llm-{v}-android-arm64-dev-signed.apk"
allowed_exact = set(required)
if hosts:
    allowed_exact.add(hosts[0])
if apk_name in entries:
    allowed_exact.add(apk_name)
unexpected = [e for e in entries if e not in allowed_exact]
if unexpected:
    emit("FAIL", "staged file naming pattern", f"unexpected entry {unexpected[0]!r}")
else:
    emit("PASS", "staged file naming pattern", f"{len(entries)} entries")

if os.path.isdir(os.path.join(stage, "sbom")):
    files = []
    for dp, dn, fn in os.walk(os.path.join(stage, "sbom")):
        dn.sort()
        for f in sorted(fn):
            files.append(os.path.relpath(os.path.join(dp, f), stage))
    if files:
        emit("PASS", "SBOM directory", f"{len(files)} files")
    else:
        emit("FAIL", "SBOM directory", "sbom/ is empty")
else:
    emit("FAIL", "SBOM directory", "sbom/ is missing")
PY
}

# ---------------------------------------------------------------------------
# SHA256SUMS: format, coverage, digests.
# ---------------------------------------------------------------------------
run_sums_checks() {
    python3 - <<'PY'
import hashlib
import os
import re

stage = os.environ["STAGE"]


def emit(status, name, reason=""):
    print(f"{status}\t{name}\t{reason}")


sums_path = os.path.join(stage, "SHA256SUMS")
if not os.path.isfile(sums_path):
    emit("FAIL", "SHA256SUMS", "missing")
    raise SystemExit(0)

entries = []
bad = []
line_re = re.compile(r"^([0-9a-f]{64})  (.+)$")
for i, line in enumerate(open(sums_path, encoding="utf-8").read().splitlines(), 1):
    m = line_re.match(line)
    if not m:
        bad.append(f"line {i}")
        continue
    digest, rel = m.group(1), m.group(2)
    if rel.startswith("/") or ".." in rel.split("/") or "\\" in rel:
        bad.append(f"unsafe path {rel!r}")
        continue
    full = os.path.join(stage, rel)
    if not os.path.isfile(full):
        bad.append(f"missing {rel}")
        continue
    actual = hashlib.sha256(open(full, "rb").read()).hexdigest()
    if actual != digest:
        bad.append(f"mismatch {rel}")
    entries.append(rel)

if bad:
    emit("FAIL", "SHA256SUMS format and digests", bad[0])
else:
    emit("PASS", "SHA256SUMS format and digests", f"{len(entries)} files")

on_disk = set()
for dirpath, dirnames, filenames in os.walk(stage):
    dirnames.sort()
    for name in sorted(filenames):
        rel = os.path.relpath(os.path.join(dirpath, name), stage).replace(os.sep, "/")
        if rel != "SHA256SUMS":
            on_disk.add(rel)
uncovered = sorted(on_disk - set(entries))
listed_missing = sorted(set(entries) - on_disk)
if uncovered or listed_missing:
    reason = f"uncovered {uncovered[0]}" if uncovered else f"listed missing file {listed_missing[0]}"
    emit("FAIL", "SHA256SUMS coverage", reason)
else:
    emit("PASS", "SHA256SUMS coverage", f"all {len(on_disk)} files covered")
PY
}

# ---------------------------------------------------------------------------
# Archive checks: safe extraction into temp dirs, contents, host binary,
# QEMU manifest.
# ---------------------------------------------------------------------------
check_tar_safety() { # tarball label
    local tb="$1" label="$2"
    local listing="$WORK/${label}.list"
    if ! tar -tzf "$tb" > "$listing" 2>"$WORK/${label}.err"; then
        fail "extract $label" "tar listing failed"
        return 1
    fi
    if grep -qE '^/|(^|/)\.\.(/|$)' "$listing"; then
        fail "extract $label" "unsafe archive path"
        return 1
    fi
    return 0
}

HOST_TAR=$(find "$STAGE" -maxdepth 1 -name "baremetal.llm-${VERSION}-host-*.tar.gz" | head -n 1)
SOURCE_TAR="$STAGE/baremetal.llm-${VERSION}-source.tar.gz"
QEMU_TAR="$STAGE/baremetal.llm-${VERSION}-qemu-aarch64.tar.gz"

# Source archive
if [ -f "$SOURCE_TAR" ] && check_tar_safety "$SOURCE_TAR" source; then
    mkdir -p "$WORK/source"
    if tar -xzf "$SOURCE_TAR" -C "$WORK/source" 2>"$WORK/source.extract.err"; then
        prefix="baremetal.llm-${VERSION}"
        if [ -d "$WORK/source/$prefix" ] \
            && [ -s "$WORK/source/$prefix/LICENSE" ] \
            && [ -s "$WORK/source/$prefix/NOTICE" ] \
            && compgen -G "$WORK/source/$prefix/docs/licenses/*" >/dev/null; then
            pass "extract source tarball" "prefix $prefix/"
            pass "notices + LICENSE in source tarball" "LICENSE, NOTICE, docs/licenses/"
        else
            fail "extract source tarball" "missing prefix directory or required files"
            fail "notices + LICENSE in source tarball" "incomplete"
        fi
    else
        fail "extract source tarball" "tar extraction failed"
        fail "notices + LICENSE in source tarball" "not extracted"
    fi
else
    fail "extract source tarball" "missing or unsafe"
    fail "notices + LICENSE in source tarball" "not extracted"
fi

# The source archive must omit every path excluded by public-manifest.toml
# (for example crates/qcom-ipc/** while F23-LIC-1 is open).
if [ -f "$SOURCE_TAR" ]; then
    if python3 "$REPO/tools/release/check-source-tarball.py" "$SOURCE_TAR" \
            --manifest "$REPO/tools/release/public-manifest.toml" \
            --prefix "baremetal.llm-${VERSION}" \
            > "$WORK/source-exclude.log" 2>&1; then
        pass "source tarball manifest exclusions" "no excluded paths"
    else
        fail "source tarball manifest exclusions" \
            "$(head -n 1 "$WORK/source-exclude.log" | sed 's/^check-source-tarball.py: //')"
    fi
else
    fail "source tarball manifest exclusions" "source tarball missing"
fi

# Host archive
if [ -n "$HOST_TAR" ] && [ -f "$HOST_TAR" ] && check_tar_safety "$HOST_TAR" host; then
    mkdir -p "$WORK/host"
    if tar -xzf "$HOST_TAR" -C "$WORK/host" 2>"$WORK/host.extract.err"; then
        bin="$(find "$WORK/host" -maxdepth 2 -type f -name bmllm | head -n 1)"
        root="$(find "$WORK/host" -maxdepth 1 -mindepth 1 -type d | head -n 1)"
        req_ok=1
        if [ -z "$root" ]; then req_ok=0; fi
        for f in LICENSE NOTICE THIRD-PARTY-NOTICES.txt README.md VERSION bmllm; do
            if [ -z "$root" ] || [ ! -s "$root/$f" ]; then req_ok=0; fi
        done
        if [ -n "$bin" ] && [ "$req_ok" -eq 1 ]; then
            pass "extract host tarball" "$(basename "$root")/"
            pass "notices + LICENSE in host tarball" "LICENSE, NOTICE, THIRD-PARTY-NOTICES.txt"
            if [ -x "$bin" ]; then
                if "$bin" info > "$WORK/host-info" && grep -q '^cpu_count: ' "$WORK/host-info"; then
                    pass "host binary info" "reported CPU count"
                else
                    fail "host binary info" "missing platform information"
                fi
                out="$("$bin" --version 2>&1)"
                rc=$?
                if [ "$rc" -eq 0 ] && printf '%s\n' "$out" | grep -Eq "^bmllm ${VERSION} \(([0-9a-f]{7,}|unknown)\)$"; then
                    pass "host binary --version" "$out"
                else
                    fail "host binary --version" "unexpected output (exit $rc): $out"
                fi
            else
                fail "host binary --version" "bmllm is not executable"
            fi
        else
            fail "extract host tarball" "missing expected files"
            fail "notices + LICENSE in host tarball" "missing required files"
            fail "host binary --version" "binary missing"
        fi
    else
        fail "extract host tarball" "tar extraction failed"
        fail "notices + LICENSE in host tarball" "not extracted"
        fail "host binary --version" "not extracted"
    fi
else
    fail "extract host tarball" "missing or unsafe"
    fail "notices + LICENSE in host tarball" "not extracted"
    fail "host binary --version" "not extracted"
fi

# QEMU archive
if [ -f "$QEMU_TAR" ] && check_tar_safety "$QEMU_TAR" qemu; then
    mkdir -p "$WORK/qemu"
    if tar -xzf "$QEMU_TAR" -C "$WORK/qemu" 2>"$WORK/qemu.extract.err"; then
        root="$(find "$WORK/qemu" -maxdepth 1 -mindepth 1 -type d | head -n 1)"
        img="$(find "$WORK/qemu" -maxdepth 2 -type f -name '*.img' | head -n 1)"
        manifest="${img}.manifest.json"
        req_ok=1
        if [ -z "$root" ] || [ -z "$img" ]; then req_ok=0; fi
        for f in LICENSE NOTICE THIRD-PARTY-NOTICES.txt RUN-INSTRUCTIONS.md; do
            if [ -z "$root" ] || [ ! -s "$root/$f" ]; then req_ok=0; fi
        done
        if [ "$req_ok" -eq 1 ] && [ -s "$manifest" ]; then
            pass "extract qemu tarball" "$(basename "$root")/"
            pass "notices + LICENSE in qemu tarball" "LICENSE, NOTICE, THIRD-PARTY-NOTICES.txt"
            if python3 - "$img" "$manifest" <<'PY'
import hashlib
import json
import sys

img, manifest_path = sys.argv[1], sys.argv[2]
m = json.load(open(manifest_path, encoding="utf-8"))
data = open(img, "rb").read()
ok = (
    m.get("schema") == "bmllm-kernel-image-manifest-v1"
    and m.get("platform") == "qemu-virt"
    and m.get("image_sha256") == hashlib.sha256(data).hexdigest()
    and m.get("image_size_bytes") == len(data)
)
sys.exit(0 if ok else 1)
PY
            then
                pass "qemu kernel image manifest" "platform=qemu-virt, sha256 matches"
            else
                fail "qemu kernel image manifest" "manifest platform/sha mismatch"
            fi
        else
            fail "extract qemu tarball" "missing expected files"
            fail "notices + LICENSE in qemu tarball" "missing required files"
            fail "qemu kernel image manifest" "not extracted"
        fi
    else
        fail "extract qemu tarball" "tar extraction failed"
        fail "notices + LICENSE in qemu tarball" "not extracted"
        fail "qemu kernel image manifest" "not extracted"
    fi
else
    fail "extract qemu tarball" "missing or unsafe"
    fail "notices + LICENSE in qemu tarball" "not extracted"
    fail "qemu kernel image manifest" "not extracted"
fi

# ---------------------------------------------------------------------------
# Top-level notices and release notes.
# ---------------------------------------------------------------------------
if [ -s "$STAGE/THIRD-PARTY-NOTICES.txt" ] && grep -q "Third-Party Notices" "$STAGE/THIRD-PARTY-NOTICES.txt"; then
    pass "top-level THIRD-PARTY-NOTICES.txt" "present"
else
    fail "top-level THIRD-PARTY-NOTICES.txt" "missing or empty"
fi
if [ -s "$STAGE/RELEASE-NOTES.md" ] && grep -q "DRAFT" "$STAGE/RELEASE-NOTES.md"; then
    pass "RELEASE-NOTES.md" "present (DRAFT)"
elif [ -s "$STAGE/RELEASE-NOTES.md" ]; then
    pass "RELEASE-NOTES.md" "present"
else
    fail "RELEASE-NOTES.md" "missing or empty"
fi

# ---------------------------------------------------------------------------
# Provenance JSON: parses, required fields, artifact hashes/sizes, no private
# paths or identifiers.
# ---------------------------------------------------------------------------
run_provenance_checks() {
    PYTHONPATH="$REPO/tools/release" python3 -B - <<'PY'
from sbom_privacy import contains_identifier
import hashlib
import json
import os
import socket
import sys

stage = os.environ["STAGE"]
v = os.environ["VERSION"]


def emit(status, name, reason=""):
    print(f"{status}\t{name}\t{reason}")


path = os.path.join(stage, "BUILD-PROVENANCE.json")
try:
    text = open(path, encoding="utf-8").read()
    prov = json.loads(text)
except Exception as exc:
    emit("FAIL", "provenance JSON parses", str(exc))
    raise SystemExit(0)
emit("PASS", "provenance JSON parses", "valid JSON")

required = ["version", "commit", "rustc", "cargo", "host_triple", "build_flags", "artifacts"]
missing = [k for k in required if k not in prov]
if missing:
    emit("FAIL", "provenance required fields", f"missing {missing[0]}")
elif prov.get("version") != v:
    emit("FAIL", "provenance required fields", f"version {prov.get('version')!r} != {v!r}")
elif not isinstance(prov.get("build_flags"), list) or not prov.get("build_flags"):
    emit("FAIL", "provenance required fields", "build_flags empty")
elif not str(prov.get("commit", "")).strip():
    emit("FAIL", "provenance required fields", "commit empty")
else:
    emit("PASS", "provenance required fields", f"version={v} host={prov.get('host_triple')}")

# Artifacts list must cover every file except SHA256SUMS and itself, with
# matching sha256 and size.
listed = {}
bad = []
for entry in prov.get("artifacts", []):
    if not isinstance(entry, dict) or not {"path", "sha256", "size"} <= set(entry):
        bad.append("malformed artifact entry")
        continue
    rel = entry["path"]
    if rel in listed:
        bad.append(f"duplicate {rel}")
    listed[rel] = (entry["sha256"], entry["size"])
on_disk = set()
for dirpath, dirnames, filenames in os.walk(stage):
    dirnames.sort()
    for name in sorted(filenames):
        rel = os.path.relpath(os.path.join(dirpath, name), stage).replace(os.sep, "/")
        if rel in ("SHA256SUMS", "BUILD-PROVENANCE.json"):
            continue
        on_disk.add(rel)
        full = os.path.join(stage, rel)
        data = open(full, "rb").read()
        digest = hashlib.sha256(data).hexdigest()
        if rel not in listed:
            bad.append(f"unlisted {rel}")
        elif listed[rel] != (digest, len(data)):
            bad.append(f"mismatch {rel}")
missing_art = sorted(set(listed) - on_disk)
if bad:
    emit("FAIL", "provenance artifacts", bad[0])
elif missing_art:
    emit("FAIL", "provenance artifacts", f"missing file {missing_art[0]}")
else:
    emit("PASS", "provenance artifacts", f"{len(listed)} files with sha256 and size")

# Private identifiers/paths must not appear.
needles = ["/Users/", "/home/"]
home = os.path.expanduser("~")
if home and home.startswith("/"):
    needles.append(home.rstrip("/") + "/")
for var in ("USER", "LOGNAME"):
    val = os.environ.get(var)
    if val and len(val) >= 3:
        needles.append(val)
host = socket.gethostname()
if host and len(host) >= 3:
    needles.append(host)
found = [n for n in needles if contains_identifier(text, n)]
if found:
    emit("FAIL", "provenance private paths", "contains private path/username/hostname")
else:
    emit("PASS", "provenance private paths", "none found")

# SBOM files must not carry local checkout/home paths either.
sbom_found = False
sbom_dir = os.path.join(stage, "sbom")
if os.path.isdir(sbom_dir):
    for dirpath, dirnames, filenames in os.walk(sbom_dir):
        dirnames.sort()
        for name in sorted(filenames):
            p = os.path.join(dirpath, name)
            try:
                body = open(p, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            if any(contains_identifier(body, n) for n in needles):
                sbom_found = True
                break
        if sbom_found:
            break
if sbom_found:
    emit("FAIL", "SBOM private paths", "contains private path/username/hostname")
else:
    emit("PASS", "SBOM private paths", "none found")
PY
}

report_tsv < <(run_name_checks)
report_tsv < <(run_sums_checks)
report_tsv < <(run_provenance_checks)

echo
if [ "$failures" -eq 0 ]; then
    echo "verify-stage: PASS ($passes checks)"
    exit 0
fi
echo "verify-stage: FAIL ($failures failed, $passes passed)"
exit 1
