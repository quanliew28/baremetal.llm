#!/usr/bin/env python3
"""Project privacy rules used by tools/security/scan-repo.sh.

The rules always run, whether or not gitleaks/trufflehog are installed.
Findings are emitted as:

    category<TAB>file<TAB>line<TAB>short-hash

Only a short SHA-256 prefix of the matched value is printed; the value itself
is never written to stdout, stderr, a report file or a commit.
"""

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys


def short_hash(value):
    return hashlib.sha256(value.encode("utf-8", "surrogateescape")).hexdigest()[:8]


def finding(category, path, line, value):
    return (category, path.replace(os.sep, "/"), int(max(1, line)), short_hash(value))


# ---------------------------------------------------------------------------
# Value validation / placeholder filtering


_SERIAL_VALUE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{3,}$")
_ALIAS_RE = re.compile(r"^device-[A-Z]+$")
_WIRELESS_FULL_RE = re.compile(
    r"^adb-([A-Za-z0-9]+)-([A-Za-z0-9]+)\._adb-tls-connect\._tcp$"
)
_PLACEHOLDER_WORDS = {
    "null",
    "none",
    "true",
    "false",
    "redacted",
    "serial",
    "adb_serial",
    "android_serial",
    "device",
    "unknown",
}


def valid_serial(value):
    v = value.strip()
    if "._adb-tls-connect._tcp" in v:
        m = _WIRELESS_FULL_RE.match(v)
        if not m:
            return None
        v = m.group(1)
    if len(v) < 4 or v.lower() in _PLACEHOLDER_WORDS:
        return None
    if _ALIAS_RE.match(v):
        return None
    if v[0] in "$<%{([-*":
        return None
    if "..." in v:
        return None
    if not _SERIAL_VALUE_RE.match(v):
        return None
    # Real ADB serials contain digits; words such as "needs" in usage
    # messages do not. Test fixtures use the FAKE prefix by convention.
    if not any(ch.isdigit() for ch in v) or v.upper().startswith("FAKE"):
        return None
    return v


# ---------------------------------------------------------------------------
# Project rule patterns


_ADB_S_RE = re.compile(
    r"(?:adb|fastboot)\s+-s\s+(?:\"([^\"\n]+)\"|'([^'\n]+)'|([^\s;&|\"']+))"
)
_ANDROID_SERIAL_RE = re.compile(
    r"ANDROID_SERIAL(?::[-=]|[-=])\s*(?:\"([^\"\n]*)\"|'([^'\n]*)'|([^\s};\"'|&]+))"
)
_SERIAL_ARG_RE = re.compile(
    r"(?:^|\s)--serial(?:=|\s+)(?:\"([^\"\n]+)\"|'([^'\n]+)'|([^\s;&|\"']+))"
)
_JSON_SERIAL_RE = re.compile(
    r"[\"'](?:adb_)?serial(?:_?no)?[\"']\s*:\s*[\"']([^\"'\n]*)[\"']"
)
_RO_SERIAL_RE = re.compile(
    r"\b(?:ro\.serialno|androidboot\.serialno)\s*[=:]\s*"
    r"(?:\"([^\"\n]+)\"|'([^'\n]+)'|([A-Za-z0-9._-]+))"
)
_DEVICE_ERROR_RE = re.compile(
    r"adb: device\s+['\"`]?([^\s'\"`]+)['\"`]?\s+not found\b"
)
_WIRELESS_ADB_RE = re.compile(
    r"\badb-([A-Za-z0-9]+)-([A-Za-z0-9]+)\._adb-tls-connect\._tcp\b"
)
_PY_SERIAL_ASSIGN_RE = re.compile(
    r"^\s*serial\s*=\s*[\"']([^\"'\n]+)[\"']"
)

_UNIX_PERSONAL_PATH_RE = re.compile(
    r"(?<![\w-])(?:(?:\.\./)+|/)(?:Users|home)/[A-Za-z0-9._-]+"
    r"(?:/[A-Za-z0-9._@+~%-]*)*"
)
_TMP_PERSONAL_PATH_RE = re.compile(
    r"(?<![\w-])(?:(?:\.\./)+|/)private/tmp/claude-[A-Za-z0-9._-]+"
    r"(?:/[A-Za-z0-9._@+~%-]*)*"
)
# Phase 23.1: orchestration-tool and AI-agent scratch layout, also after
# $HOME/$TMP substitution (it still names the local user id and tooling).
_AGENT_LAYOUT_RE = re.compile(
    r"(?:\$TMP/|/)claude-[0-9]+/|(?:\$HOME|~|/Users/[^/\s]+|/home/[^/\s]+)/orca/(?:projects|workspaces)/"
)
# Phase 23.1: per-unit hardware identifiers from an Android kernel command
# line or device properties (SoC cpuid, OLED panel id, board serial). The
# device model and SoC stay; these values identify one physical phone.
_HW_UNIT_ID_RE = re.compile(
    r"(?:androidboot\.cpuid|oled_wp|androidboot\.serialno|ro\.boot\.cpuid|ro\.serialno)"
    r"=\s*(?!<redacted>|device-[A-Z]\b)(0x[0-9A-Fa-f]{6,}|[0-9A-Fa-f]{8,}|[A-Za-z0-9]{8,})"
)
_WIN_PERSONAL_PATH_RE = re.compile(
    r"(?i)\bC:(?:\\\\|\\|/)Users(?:\\\\|\\|/)[A-Za-z0-9._-]+"
    r"(?:[\\/][A-Za-z0-9._@+~%-]+)*"
)

_IMEI_RE = re.compile(
    r"(?i)(?:\bimei\b[^0-9\n]{0,40}(?<!\d)(\d{15})(?!\d)"
    r"|(?<!\d)(\d{15})(?!\d)[^\n]{0,40}\bimei\b)"
)
_MAC_RE = re.compile(
    r"(?<![0-9A-Fa-f:-])"
    r"(?:(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}|(?:[0-9A-Fa-f]{2}-){5}[0-9A-Fa-f]{2})"
    r"(?![0-9A-Fa-f:-])"
)
_IPV4_RE = re.compile(
    r"(?<![\d.])(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r")(?![\d.])"
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"(?![A-Za-z0-9.-])"
)
_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY(?: BLOCK)?-----"
)
_STORE_PASSWORD_RE = re.compile(
    r"(?i)\b(?:store|key)Password\b(?:\s*[=:]\s*|\s+)[\"']([^\"'\n]+)[\"']"
)


def _groups(match):
    return [g for g in match.groups() if g is not None]


def _valid_ipv4(ip):
    try:
        parts = [int(p) for p in ip.split(".")]
    except ValueError:
        return False
    return len(parts) == 4 and all(0 <= p <= 255 for p in parts)


def scan_line(path, lineno, line, found):
    """Apply every project rule to one line of text."""
    for m in _ADB_S_RE.finditer(line):
        for g in _groups(m):
            v = valid_serial(g)
            if v:
                found.add(finding("adb-serial", path, lineno, v))

    for m in _ANDROID_SERIAL_RE.finditer(line):
        for g in _groups(m):
            v = valid_serial(g)
            if v:
                found.add(finding("adb-serial", path, lineno, v))

    for m in _SERIAL_ARG_RE.finditer(line):
        for g in _groups(m):
            v = valid_serial(g)
            if v:
                found.add(finding("adb-serial", path, lineno, v))

    for m in _JSON_SERIAL_RE.finditer(line):
        v = valid_serial(m.group(1))
        if v:
            found.add(finding("adb-serial", path, lineno, v))

    for m in _RO_SERIAL_RE.finditer(line):
        for g in _groups(m):
            v = valid_serial(g)
            if v:
                found.add(finding("adb-serial", path, lineno, v))

    for m in _DEVICE_ERROR_RE.finditer(line):
        v = valid_serial(m.group(1))
        if v:
            found.add(finding("adb-serial", path, lineno, v))

    for m in _WIRELESS_ADB_RE.finditer(line):
        v = valid_serial(m.group(1))
        if v:
            found.add(finding("adb-serial", path, lineno, v))

    for m in _PY_SERIAL_ASSIGN_RE.finditer(line):
        v = valid_serial(m.group(1))
        if v:
            found.add(finding("adb-serial", path, lineno, v))

    for m in _UNIX_PERSONAL_PATH_RE.finditer(line):
        found.add(finding("personal-path", path, lineno, m.group(0)))
    for m in _TMP_PERSONAL_PATH_RE.finditer(line):
        found.add(finding("personal-path", path, lineno, m.group(0)))
    for m in _HW_UNIT_ID_RE.finditer(line):
        found.add(finding("hardware-unit-id", path, lineno, m.group(0)))
    for m in _AGENT_LAYOUT_RE.finditer(line):
        found.add(finding("agent-layout-path", path, lineno, m.group(0)))
    for m in _WIN_PERSONAL_PATH_RE.finditer(line):
        found.add(finding("personal-path", path, lineno, m.group(0).replace("\\", "/")))

    for m in _IMEI_RE.finditer(line):
        for g in _groups(m):
            found.add(finding("imei", path, lineno, g))

    for m in _MAC_RE.finditer(line):
        found.add(finding("mac-address", path, lineno, m.group(0).lower()))

    for m in _IPV4_RE.finditer(line):
        if _valid_ipv4(m.group(0)):
            found.add(finding("private-ipv4", path, lineno, m.group(0)))

    for m in _EMAIL_RE.finditer(line):
        found.add(finding("email", path, lineno, m.group(0)))

    for m in _PRIVATE_KEY_RE.finditer(line):
        found.add(finding("private-key", path, lineno, m.group(0)))

    for m in _STORE_PASSWORD_RE.finditer(line):
        v = m.group(1)
        if v and not v.startswith(("$", "<", "{")) and "..." not in v:
            found.add(finding("store-password", path, lineno, v))


def is_keystore(path):
    low = path.lower()
    return low.endswith((".jks", ".keystore", ".p12"))


# ---------------------------------------------------------------------------
# Repository walking


def git_tracked_files(root):
    out = subprocess.check_output(["git", "-C", root, "ls-files", "-z"])
    return [p.decode("utf-8", "surrogateescape") for p in out.split(b"\0") if p]


def scan_tree(root):
    found = set()
    for rel in git_tracked_files(root):
        if is_keystore(rel):
            found.add(finding("keystore-file", rel, 1, rel))
        full = os.path.join(root, rel)
        if not os.path.isfile(full):
            continue
        try:
            with open(full, "rb") as fh:
                data = fh.read()
        except OSError:
            continue
        if b"\0" in data[:8192]:
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            scan_line(rel, lineno, line, found)
    return found


_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_DIFF_GIT_RE = re.compile(r"^diff --git a/(.*) b/(.*)$")


def scan_history(root):
    found = set()
    proc = subprocess.Popen(
        [
            "git",
            "-C",
            root,
            "log",
            "--all",
            "-p",
            "--no-color",
            "--no-ext-diff",
            "--no-renames",
            "-U0",
        ],
        stdout=subprocess.PIPE,
        bufsize=-1,
    )
    current_path = ""
    old_line = new_line = 0
    in_hunk = False
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.decode("utf-8", "replace")
        if line.endswith("\n"):
            line = line[:-1]
        if line.startswith("diff --git "):
            in_hunk = False
            current_path = ""
            m = _DIFF_GIT_RE.match(line)
            if m:
                old_path, new_path = m.group(1), m.group(2)
                current_path = new_path
                if is_keystore(new_path):
                    found.add(finding("keystore-file", new_path, 1, new_path))
                elif is_keystore(old_path):
                    found.add(finding("keystore-file", old_path, 1, old_path))
            continue
        if line.startswith("--- "):
            in_hunk = False
            p = line[4:].strip()
            if p == "/dev/null":
                pass
            elif p.startswith("a/"):
                if not current_path:
                    current_path = p[2:]
            continue
        if line.startswith("+++ "):
            in_hunk = False
            p = line[4:].strip()
            if p != "/dev/null":
                if p.startswith("b/"):
                    current_path = p[2:]
                else:
                    current_path = p
            continue
        if line.startswith("@@ "):
            m = _HUNK_RE.match(line)
            if m:
                old_line = int(m.group(1))
                new_line = int(m.group(2))
                in_hunk = True
            else:
                in_hunk = False
            continue
        if not in_hunk or line.startswith("\\ No newline"):
            continue
        if line.startswith("+"):
            scan_line(current_path, new_line, line[1:], found)
            new_line += 1
        elif line.startswith("-"):
            scan_line(current_path, old_line, line[1:], found)
            old_line += 1
        elif line.startswith(" "):
            scan_line(current_path, new_line, line[1:], found)
            old_line += 1
            new_line += 1
        else:
            in_hunk = False
    proc.stdout.close()
    rc = proc.wait()
    if rc != 0:
        raise SystemExit("scan_rules: git log failed with exit code %d" % rc)
    return found


# ---------------------------------------------------------------------------
# External tool normalisation


def _clean_path(path, strip_prefix):
    path = path.replace("\\", "/")
    if strip_prefix:
        base = strip_prefix.replace("\\", "/").rstrip("/")
        prefixes = []
        for candidate in (base, os.path.abspath(base), os.path.realpath(base)):
            candidate = candidate.rstrip("/")
            if candidate and candidate not in prefixes:
                prefixes.append(candidate)
        for candidate in prefixes:
            if path == candidate:
                path = ""
                break
            if path.startswith(candidate + "/"):
                path = path[len(candidate) + 1:]
                break
    # Collapse accidental duplicate separators from temp dir construction.
    path = re.sub(r"/{2,}", "/", path)
    while path.startswith("./"):
        path = path[2:]
    return path


def normalize_gitleaks(report_path, strip_prefix):
    found = set()
    with open(report_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("expected findings list")
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("expected finding")
        rule = str(item.get("RuleID") or item.get("RuleId") or "unknown")
        path = _clean_path(str(item.get("File") or ""), strip_prefix)
        if not path:
            raise ValueError("missing finding path")
        line = item.get("StartLine") or item.get("Line") or 1
        try:
            line = int(line)
        except (TypeError, ValueError):
            line = 1
        # Gitleaks is run with --redact, so Secret/Match are already redacted.
        secret = str(item.get("Secret") or item.get("Match") or "REDACTED")
        found.add(finding("gitleaks:%s" % rule, path, line, secret))
    return found


def normalize_trufflehog_stream(stream, strip_prefix):
    found = set()
    for raw in stream:
        if not raw.strip():
            continue
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError("expected finding")
        detector = str(
            obj.get("DetectorName") or obj.get("DetectorType") or "unknown"
        )
        meta = obj.get("SourceMetadata") or {}
        data = meta.get("Data") if isinstance(meta, dict) else {}
        if not isinstance(data, dict):
            data = {}
        location = data.get("Filesystem") or data.get("Git") or {}
        if not isinstance(location, dict):
            location = {}
        path = _clean_path(str(location.get("file") or ""), strip_prefix)
        if not path:
            raise ValueError("missing finding path")
        try:
            line = int(location.get("line") or 1)
        except (TypeError, ValueError):
            line = 1
        value = str(obj.get("Raw") or obj.get("Redacted") or detector)
        found.add(finding("trufflehog:%s" % detector, path, line, value))
    return found


# ---------------------------------------------------------------------------
# Allowlist


def load_allowlist(path):
    entries = []
    if not path or not os.path.exists(path):
        return entries
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 3 or not parts[0] or not parts[1] or not parts[2].strip():
                raise SystemExit(
                    "scan_rules: malformed allowlist entry at %s:%d "
                    "(expected category<TAB>path-glob<TAB>reason)" % (path, lineno)
                )
            entries.append((parts[0], parts[1], "\t".join(parts[2:])))
    return entries


def is_allowlisted(category, path, entries):
    for cat, glob, _reason in entries:
        if cat == category and fnmatch.fnmatchcase(path, glob):
            return True
    return False


def format_findings(findings):
    for cat, path, line, digest in sorted(findings):
        yield "%s\t%s\t%d\t%s" % (cat, path, line, digest)


def emit(found):
    out = sys.stdout
    for line in format_findings(found):
        out.write(line + "\n")


def export_tree(root, dest):
    dest = os.path.abspath(dest)
    os.makedirs(dest, exist_ok=True)
    for rel in git_tracked_files(root):
        src = os.path.join(root, rel)
        if not os.path.isfile(src):
            continue
        dst = os.path.join(dest, rel)
        parent = os.path.dirname(dst)
        if parent:
            os.makedirs(parent, exist_ok=True)
        shutil.copyfile(src, dst)


# ---------------------------------------------------------------------------
# CLI


def main(argv=None):
    parser = argparse.ArgumentParser(prog="scan_rules.py")
    sub = parser.add_subparsers(dest="cmd")

    p_tree = sub.add_parser("tree")
    p_tree.add_argument("--root", default=".")

    p_hist = sub.add_parser("history")
    p_hist.add_argument("--root", default=".")

    p_exp = sub.add_parser("export-tree")
    p_exp.add_argument("--root", default=".")
    p_exp.add_argument("dest")

    p_gl = sub.add_parser("normalize-gitleaks")
    p_gl.add_argument("--report", required=True)
    p_gl.add_argument("--strip-prefix", default="")

    p_th = sub.add_parser("normalize-trufflehog")
    p_th.add_argument("--stdin", action="store_true")
    p_th.add_argument("--strip-prefix", default="")

    p_allow = sub.add_parser("check-allowlist")
    p_allow.add_argument("--allowlist", default="")

    args = parser.parse_args(argv)
    if args.cmd == "tree":
        emit(scan_tree(args.root))
        return 0
    if args.cmd == "history":
        emit(scan_history(args.root))
        return 0
    if args.cmd == "export-tree":
        export_tree(args.root, args.dest)
        return 0
    if args.cmd == "normalize-gitleaks":
        emit(normalize_gitleaks(args.report, args.strip_prefix))
        return 0
    if args.cmd == "normalize-trufflehog":
        if not args.stdin:
            parser.error("normalize-trufflehog requires --stdin")
        emit(normalize_trufflehog_stream(sys.stdin, args.strip_prefix))
        return 0
    if args.cmd == "check-allowlist":
        entries = load_allowlist(args.allowlist)
        bad = 0
        for raw in sys.stdin:
            line = raw.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                bad += 1
                continue
            cat, path = parts[0], parts[1]
            if not is_allowlisted(cat, path, entries):
                bad += 1
        if bad:
            sys.stderr.write(
                "scan-repo: %d finding(s) not covered by allowlist\n" % bad
            )
            return 1
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError):
        # Avoid including report data or host paths in public CI logs.
        sys.exit(2)
