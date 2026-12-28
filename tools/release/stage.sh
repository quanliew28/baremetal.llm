#!/usr/bin/env bash
# Stage release artifacts for baremetal.llm into an output directory.
#
# Usage: tools/release/stage.sh --out <dir> [--commit <sha>] [--apk <path>]
#
# Refuses a dirty work tree. Writes:
#   baremetal.llm-<V>-source.tar.gz
#   baremetal.llm-<V>-host-<rust-host-triple>.tar.gz
#   baremetal.llm-<V>-qemu-aarch64.tar.gz
#   baremetal.llm-<V>-android-arm64-dev-signed.apk   (only with --apk)
#   THIRD-PARTY-NOTICES.txt, sbom/, RELEASE-NOTES.md
#   BUILD-PROVENANCE.json
#   SHA256SUMS (written last, covering every other file)
#
# Nothing is published, tagged or uploaded. No phone boot images are produced.
set -euo pipefail

usage() {
    echo "usage: $0 --out <dir> [--commit <sha>] [--apk <path>]" >&2
}

OUT=""
COMMIT_ARG=""
APK=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --out)
            [ "$#" -ge 2 ] || { usage; exit 2; }
            OUT="$2"; shift 2 ;;
        --out=*) OUT="${1#*=}"; shift ;;
        --commit)
            [ "$#" -ge 2 ] || { usage; exit 2; }
            COMMIT_ARG="$2"; shift 2 ;;
        --commit=*) COMMIT_ARG="${1#*=}"; shift ;;
        --apk)
            [ "$#" -ge 2 ] || { usage; exit 2; }
            APK="$2"; shift 2 ;;
        --apk=*) APK="${1#*=}"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "stage.sh: unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

if [ -z "$OUT" ]; then
    usage
    exit 2
fi

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$SCRIPT_ROOT"

# Refuse a dirty work tree (tracked modifications or untracked files).
if [ -n "$(git status --porcelain)" ]; then
    echo "stage.sh: refusing to stage from a dirty work tree" >&2
    git status --short >&2
    exit 1
fi

HEAD_COMMIT="$(git rev-parse HEAD)"
if [ -n "$COMMIT_ARG" ]; then
    COMMIT="$(git rev-parse --verify "${COMMIT_ARG}^{commit}")"
else
    COMMIT="$HEAD_COMMIT"
fi

CLEANUP_DIRS=""
WORKTREE_DIR=""
add_cleanup() {
    CLEANUP_DIRS="${CLEANUP_DIRS}${CLEANUP_DIRS:+
}$1"
}
cleanup() {
    if [ -n "$WORKTREE_DIR" ]; then
        git -C "$SCRIPT_ROOT" worktree remove --force "$WORKTREE_DIR" >/dev/null 2>&1 || true
    fi
    if [ -n "$CLEANUP_DIRS" ]; then
        local p
        while IFS= read -r p; do
            [ -n "$p" ] && rm -rf "$p" 2>/dev/null || true
        done <<EOF
$CLEANUP_DIRS
EOF
    fi
}
trap cleanup EXIT

WORK_ROOT="$SCRIPT_ROOT"
if [ "$COMMIT" != "$HEAD_COMMIT" ]; then
    WORKTREE_BASE="$(mktemp -d "${TMPDIR:-/tmp}/bmllm-stage-wt.XXXXXX")"
    add_cleanup "$WORKTREE_BASE"
    WORKTREE_DIR="$WORKTREE_BASE/tree"
    git worktree add --detach "$WORKTREE_DIR" "$COMMIT" >/dev/null
    WORK_ROOT="$WORKTREE_DIR"
fi

case "$OUT" in
    /*) ;;
    *) OUT="$PWD/$OUT" ;;
esac
case "$OUT" in
    "$WORK_ROOT"|"$WORK_ROOT"/*)
        echo "stage.sh: --out must be outside the repository/work tree" >&2
        exit 2 ;;
esac
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
    echo "stage.sh: output directory $OUT is not empty" >&2
    exit 1
fi
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

if [ -n "$APK" ]; then
    if [ ! -f "$APK" ]; then
        echo "stage.sh: --apk file not found: $APK" >&2
        exit 1
    fi
fi

VERSION="$(tr -d '[:space:]' < "$WORK_ROOT/VERSION")"
if [ -z "$VERSION" ]; then
    echo "stage.sh: VERSION is empty" >&2
    exit 1
fi
case "$VERSION" in
    *[!A-Za-z0-9._-]*)
        echo "stage.sh: VERSION contains unsupported characters: $VERSION" >&2
        exit 1 ;;
esac
SOURCE_DATE_EPOCH="$(git -C "$WORK_ROOT" show -s --format=%ct "$COMMIT")"
export SOURCE_DATE_EPOCH
export LC_ALL=C

TMP_STAGE="$(mktemp -d "${TMPDIR:-/tmp}/bmllm-stage.XXXXXX")"
add_cleanup "$TMP_STAGE"

say() { echo "==> $*"; }

# ---------------------------------------------------------------------------
# Source tarball from git archive with deterministic prefix. Paths matching
# public-manifest.toml [[exclude]] entries are omitted.
# ---------------------------------------------------------------------------
say "source tarball ($COMMIT)"
SOURCE_NAME="baremetal.llm-${VERSION}-source.tar.gz"
"$WORK_ROOT/tools/release/source-archive.sh" \
    --root "$WORK_ROOT" --commit "$COMMIT" --version "$VERSION" \
    --manifest "$WORK_ROOT/tools/release/public-manifest.toml" \
    --out "$OUT/$SOURCE_NAME"

# ---------------------------------------------------------------------------
# Build the hosted CLI release binary.
# ---------------------------------------------------------------------------
say "build hosted CLI"
(cd "$WORK_ROOT" && cargo build --release -p platform-hosted)
HOST_TRIPLE="$(rustc -vV | awk '/^host:/{print $2}')"
TARGET_DIR="$(cd "$WORK_ROOT" && cargo metadata --format-version 1 --no-deps --quiet \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"
HOST_BIN="$TARGET_DIR/release/bmllm"
if [ ! -x "$HOST_BIN" ]; then
    echo "stage.sh: release binary not found at $HOST_BIN" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# Notices (shared by archives and top-level output).
# ---------------------------------------------------------------------------
say "generate THIRD-PARTY-NOTICES.txt"
"$WORK_ROOT/tools/release/notices.sh" "$OUT/THIRD-PARTY-NOTICES.txt"
chmod 0644 "$OUT/THIRD-PARTY-NOTICES.txt"

# ---------------------------------------------------------------------------
# Deterministic tar helper. GNU tar uses --sort/--owner/--group/--mtime.
# macOS bsdtar lacks --sort and --mtime: we pass a sorted file list with
# --uid/--gid/--uname/--gname and set all mtimes to SOURCE_DATE_EPOCH.
# gzip -n strips gzip timestamp/name in both cases.
# ---------------------------------------------------------------------------
TAR_FLAVOR="gnu"
if ! tar --version 2>&1 | grep -qi 'GNU tar'; then
    TAR_FLAVOR="bsdtar-limited"
fi

set_mtimes() { # parent name epoch
    python3 - "$1" "$2" "$3" <<'PY'
import os
import stat
import sys

parent, name, epoch = sys.argv[1], sys.argv[2], int(sys.argv[3])
root = os.path.join(parent, name)
entries = []
for dirpath, dirnames, filenames in os.walk(root):
    dirnames.sort()
    for f in sorted(filenames):
        entries.append(os.path.join(dirpath, f))
    entries.append(dirpath)
for path in entries:
    os.utime(path, (epoch, epoch))
    mode = 0o755 if os.path.isdir(path) else 0o644
    if os.path.basename(path) == "bmllm":
        mode = 0o755
    os.chmod(path, mode)
PY
}

make_tar() { # outfile parent name
    local outfile="$1" parent="$2" name="$3"
    set_mtimes "$parent" "$name" "$SOURCE_DATE_EPOCH"
    if [ "$TAR_FLAVOR" = "gnu" ]; then
        tar --sort=name --owner=0 --group=0 --numeric-owner \
            --mtime="@$SOURCE_DATE_EPOCH" -cf - -C "$parent" "$name" \
            | gzip -n > "$outfile"
    else
        local list="$TMP_STAGE/$(basename "$outfile").list"
        python3 - "$parent" "$name" > "$list" <<'PY'
import os
import sys

parent, name = sys.argv[1], sys.argv[2]
root = os.path.join(parent, name)
out = [name]
for dirpath, dirnames, filenames in os.walk(root):
    dirnames.sort()
    rel_dir = os.path.relpath(dirpath, parent).replace(os.sep, "/")
    for d in sorted(dirnames):
        out.append(f"{rel_dir}/{d}")
    for f in sorted(filenames):
        out.append(f"{rel_dir}/{f}")
print("\n".join(sorted(set(out))))
PY
        tar --uid 0 --gid 0 --uname "" --gname "" --numeric-owner \
            -cf - -C "$parent" -T "$list" \
            | gzip -n > "$outfile"
    fi
}

# ---------------------------------------------------------------------------
# Host tarball: binary + licence/notices + README + VERSION.
# ---------------------------------------------------------------------------
say "package host tarball"
HOST_NAME="baremetal.llm-${VERSION}-host-${HOST_TRIPLE}"
HOST_DIR="$TMP_STAGE/$HOST_NAME"
mkdir -p "$HOST_DIR"
cp "$HOST_BIN" "$HOST_DIR/bmllm"
cp "$WORK_ROOT/LICENSE" "$HOST_DIR/LICENSE"
cp "$WORK_ROOT/NOTICE" "$HOST_DIR/NOTICE"
cp "$OUT/THIRD-PARTY-NOTICES.txt" "$HOST_DIR/THIRD-PARTY-NOTICES.txt"
cp "$WORK_ROOT/README.md" "$HOST_DIR/README.md"
cp "$WORK_ROOT/VERSION" "$HOST_DIR/VERSION"
make_tar "$OUT/${HOST_NAME}.tar.gz" "$TMP_STAGE" "$HOST_NAME"

# ---------------------------------------------------------------------------
# QEMU kernel image tarball (built by kernel/mkimage.sh, not a phone image).
# ---------------------------------------------------------------------------
say "build QEMU kernel image"
KERNEL_IMG="$("$WORK_ROOT/kernel/mkimage.sh" | tail -n 1)"
KERNEL_MANIFEST="${KERNEL_IMG}.manifest.json"
if [ ! -s "$KERNEL_IMG" ] || [ ! -s "$KERNEL_MANIFEST" ]; then
    echo "stage.sh: kernel image or manifest missing: $KERNEL_IMG" >&2
    exit 1
fi
QEMU_NAME="baremetal.llm-${VERSION}-qemu-aarch64"
QEMU_DIR="$TMP_STAGE/$QEMU_NAME"
mkdir -p "$QEMU_DIR"
cp "$KERNEL_IMG" "$QEMU_DIR/$(basename "$KERNEL_IMG")"
cp "$KERNEL_MANIFEST" "$QEMU_DIR/$(basename "$KERNEL_MANIFEST")"
cp "$WORK_ROOT/LICENSE" "$QEMU_DIR/LICENSE"
cp "$WORK_ROOT/NOTICE" "$QEMU_DIR/NOTICE"
cp "$OUT/THIRD-PARTY-NOTICES.txt" "$QEMU_DIR/THIRD-PARTY-NOTICES.txt"
cp "$WORK_ROOT/VERSION" "$QEMU_DIR/VERSION"
cat > "$QEMU_DIR/RUN-INSTRUCTIONS.md" <<EOF
# QEMU aarch64 kernel image (baremetal.llm ${VERSION})

This archive contains the bare-metal kernel image built by \`kernel/mkimage.sh\`
for the QEMU \`virt\` machine (\`$(basename "$KERNEL_IMG")\`) and its build
manifest (\`$(basename "$KERNEL_MANIFEST")\`). It is not a phone boot image and no
model weights are included.

## Run

Requires \`qemu-system-aarch64\`:

\`\`\`sh
qemu-system-aarch64 -M virt,gic-version=3 -cpu cortex-a76 -smp 4 -m 2G \\
  -nographic -kernel $(basename "$KERNEL_IMG")
\`\`\`

The default boot self-test prints \`BMLLM: SELFTEST PASS\`. Other modes
(\`bmllm.mode=infer\`, \`bmllm.mode=chat\`, \`bmllm.mode=tui\`, \`bmllm.mode=bench\`)
need a model supplied the way the repository's \`tools/qemu-*.sh\` scripts do.
EOF
make_tar "$OUT/${QEMU_NAME}.tar.gz" "$TMP_STAGE" "$QEMU_NAME"

# ---------------------------------------------------------------------------
# Optional dev-signed APK copy.
# ---------------------------------------------------------------------------
if [ -n "$APK" ]; then
    say "copy APK"
    cp "$APK" "$OUT/baremetal.llm-${VERSION}-android-arm64-dev-signed.apk"
fi

# ---------------------------------------------------------------------------
# SBOM via tools/release/sbom.sh.
# ---------------------------------------------------------------------------
say "generate SBOM"
"$WORK_ROOT/tools/release/sbom.sh" "$OUT/sbom"
# cargo-cyclonedx records local `path+file://` URLs; replace the checkout path
# with a neutral /repo placeholder so staged SBOMs carry no home directory.
python3 - "$OUT/sbom" "$WORK_ROOT" "$(cd "$WORK_ROOT" && pwd -P)" <<'PY'
import os
import sys

sbom_dir, root, real_root = sys.argv[1], sys.argv[2].rstrip("/"), sys.argv[3].rstrip("/")
replacements = sorted({root, real_root}, key=len, reverse=True)
for dirpath, dirnames, filenames in os.walk(sbom_dir):
    dirnames.sort()
    for name in sorted(filenames):
        path = os.path.join(dirpath, name)
        try:
            text = open(path, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError):
            continue
        updated = text
        for prefix in replacements:
            if prefix:
                updated = updated.replace(prefix, "/repo")
        if updated != text:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(updated)
PY
PYTHONPATH="$SCRIPT_ROOT/tools/release" python3 -B - "$OUT/sbom" <<'PY'
from sbom_privacy import contains_identifier
import os
import socket
import sys

needles = ["/Users/", "/home/"]
home = os.path.expanduser("~").rstrip("/")
if home.startswith("/"):
    needles.append(home + "/")
for var in ("USER", "LOGNAME"):
    value = os.environ.get(var)
    if value and len(value) >= 3:
        needles.append(value)
host = socket.gethostname()
if host and len(host) >= 3:
    needles.append(host)
for dirpath, dirnames, filenames in os.walk(sys.argv[1]):
    dirnames.sort()
    for name in sorted(filenames):
        path = os.path.join(dirpath, name)
        try:
            text = open(path, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError):
            continue
        for needle in needles:
            if contains_identifier(text, needle):
                sys.exit("stage.sh: SBOM contains a private path, username or hostname")
PY

# ---------------------------------------------------------------------------
# Release notes.
# ---------------------------------------------------------------------------
say "release notes"
DRAFT="$WORK_ROOT/docs/release-notes-draft.md"
if [ -f "$DRAFT" ]; then
    cp "$DRAFT" "$OUT/RELEASE-NOTES.md"
else
    cat > "$OUT/RELEASE-NOTES.md" <<EOF
# baremetal.llm ${VERSION} release notes (DRAFT)

> DRAFT: the release-notes draft was not present when this staging directory
> was produced. Nothing in this directory is published; creating a release or
> distributing artifacts requires the owner's explicit approval.
EOF
fi

# ---------------------------------------------------------------------------
# BUILD-PROVENANCE.json (no usernames, home paths or hostnames).
# ---------------------------------------------------------------------------
say "BUILD-PROVENANCE.json"
RUSTC_VERSION="$(rustc -V)"
CARGO_VERSION="$(cargo -V)"
BUILD_FLAGS='["cargo build --release -p platform-hosted", "kernel/mkimage.sh", "tools/release/notices.sh", "tools/release/sbom.sh", "tools/release/source-archive.sh (git archive excluding public-manifest.toml [[exclude]] paths)", "gzip -n"]'
export STAGE_OUT="$OUT" STAGE_VERSION="$VERSION" STAGE_COMMIT="$COMMIT" \
    STAGE_EPOCH="$SOURCE_DATE_EPOCH" STAGE_RUSTC="$RUSTC_VERSION" \
    STAGE_CARGO="$CARGO_VERSION" STAGE_HOST_TRIPLE="$HOST_TRIPLE" \
    STAGE_TAR_FLAVOR="$TAR_FLAVOR" STAGE_BUILD_FLAGS="$BUILD_FLAGS" \
    STAGE_HAS_APK="${APK:+1}"
python3 - <<'PY'
import hashlib
import json
import os

out = os.environ["STAGE_OUT"]
artifacts = []
for dirpath, dirnames, filenames in os.walk(out):
    dirnames.sort()
    for name in sorted(filenames):
        full = os.path.join(dirpath, name)
        rel = os.path.relpath(full, out).replace(os.sep, "/")
        if rel in ("SHA256SUMS", "BUILD-PROVENANCE.json"):
            continue
        data = open(full, "rb").read()
        artifacts.append({
            "path": rel,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
        })
artifacts.sort(key=lambda a: a["path"])

provenance = {
    "schema": "bmllm-build-provenance-v1",
    "version": os.environ["STAGE_VERSION"],
    "commit": os.environ["STAGE_COMMIT"],
    "source_date_epoch": int(os.environ["STAGE_EPOCH"]),
    "rustc": os.environ["STAGE_RUSTC"],
    "cargo": os.environ["STAGE_CARGO"],
    "host_triple": os.environ["STAGE_HOST_TRIPLE"],
    "build_flags": json.loads(os.environ["STAGE_BUILD_FLAGS"]),
    "tar": {
        "flavor": os.environ["STAGE_TAR_FLAVOR"],
        "gzip": "gzip -n",
        "note": (
            "GNU tar --sort=name --owner=0 --group=0 --numeric-owner --mtime=@SOURCE_DATE_EPOCH"
            if os.environ["STAGE_TAR_FLAVOR"] == "gnu"
            else "macOS bsdtar lacks --sort/--mtime; sorted -T list, --uid 0 --gid 0 --uname '' --gname '', mtimes pinned to SOURCE_DATE_EPOCH"
        ),
    },
    "apk_included": bool(os.environ.get("STAGE_HAS_APK")),
    "artifacts": artifacts,
}
path = os.path.join(out, "BUILD-PROVENANCE.json")
with open(path, "w", encoding="utf-8") as fh:
    json.dump(provenance, fh, indent=2, sort_keys=True)
    fh.write("\n")
PY

# Refuse to leave private identifiers in the provenance file.
PYTHONPATH="$SCRIPT_ROOT/tools/release" python3 -B - "$OUT/BUILD-PROVENANCE.json" <<'PY'
from sbom_privacy import contains_identifier
import os
import socket
import sys

text = open(sys.argv[1], encoding="utf-8").read()
needles = ["/Users/", "/home/"]
home = os.path.expanduser("~")
if home and home.startswith("/"):
    needles.append(home.rstrip("/") + "/")
for var in ("USER", "LOGNAME"):
    value = os.environ.get(var)
    if value and len(value) >= 3:
        needles.append(value)
host = socket.gethostname()
if host and len(host) >= 3:
    needles.append(host)
for needle in needles:
    if contains_identifier(text, needle):
        sys.exit("BUILD-PROVENANCE.json contains a private identifier")
PY

# ---------------------------------------------------------------------------
# SHA256SUMS last, covering every file in the staging directory.
# ---------------------------------------------------------------------------
say "SHA256SUMS"
python3 - "$OUT" <<'PY'
import hashlib
import os
import sys

out = sys.argv[1]
entries = []
for dirpath, dirnames, filenames in os.walk(out):
    dirnames.sort()
    for name in sorted(filenames):
        full = os.path.join(dirpath, name)
        rel = os.path.relpath(full, out).replace(os.sep, "/")
        if rel == "SHA256SUMS":
            continue
        entries.append(rel)
entries.sort()
lines = []
for rel in entries:
    digest = hashlib.sha256(open(os.path.join(out, rel), "rb").read()).hexdigest()
    lines.append(f"{digest}  {rel}")
with open(os.path.join(out, "SHA256SUMS"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
PY

echo "staged baremetal.llm ${VERSION} in ${OUT}"
ls -l "$OUT"
