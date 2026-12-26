#!/usr/bin/env bash
# Checks the exFAT writer against macOS's own exFAT: macOS formats and fills an
# image FILE, ExFatRw changes it, then fsck_exfat checks it and macOS mounts it
# and reads everything back. Only images under target/exfat are attached, and a
# device node is used only after hdiutil says it belongs to that image.
# usage: tools/exfat-macos-check.sh [--big]   (--big adds a file over 4 GiB)
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
[ "$(uname)" = Darwin ] || { echo "SKIP: needs macOS"; exit 0; }

work="$root/target/exfat"
mnt="$work/mnt"
image="$work/check.raw"
mirror="$work/mirror"
dev=""

owns() { # does $dev still belong to $image?
    hdiutil info | awk -v img="$image" -v dev="$dev" '
        /^image-path/ { sub(/^image-path *: */, ""); mine = ($0 == img) }
        mine && $1 == dev { found = 1 }
        END { exit !found }'
}
detach() {
    if [ -n "$dev" ]; then
        owns || { echo "refusing to touch $dev: not this image" >&2; exit 1; }
        hdiutil detach "$dev" >/dev/null
        dev=""
    fi
}
trap detach EXIT
attach() { # attach [mount]
    local how=(-nomount)
    [ "${1:-}" = mount ] && how=(-mountpoint "$mnt" -nobrowse)
    dev=$(hdiutil attach "${how[@]}" -imagekey diskimage-class=CRawDiskImage "$image" |
        awk 'NR==1 {print $1}')
    owns || { echo "attached node is not this image" >&2; dev=""; exit 1; }
}
fsck() {
    attach
    owns
    fsck_exfat -n "$dev" >"$work/fsck.log" 2>&1 || { cat "$work/fsck.log"; exit 1; }
    grep -q "appears to be OK" "$work/fsck.log" || { cat "$work/fsck.log"; exit 1; }
    detach
}

# The same tree? macOS lists exFAT names decomposed, so names are compared in
# one normal form; its own "._" and dot files are not part of the tree.
same() {
    python3 -I - "$1" "$2" <<'PY'
import hashlib, os, sys, unicodedata
def tree(top):
    out = {}
    for base, dirs, files in os.walk(top):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for n in dirs + [f for f in files if not f.startswith(".")]:
            p = os.path.join(base, n)
            key = unicodedata.normalize("NFC", os.path.relpath(p, top))
            assert key not in out, f"two entries named {key!r}"
            out[key] = None if os.path.isdir(p) else hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out
a, b = tree(sys.argv[1]), tree(sys.argv[2])
bad = sorted(k for k in a.keys() | b.keys() if a.get(k, 0) != b.get(k, 0))
if bad:
    sys.exit(f"differs: {bad[:10]}")
print(f"same tree: {len(a)} entries")
PY
}

cargo build --quiet -j2 --release -p fs-exfat --example exfatctl
ctl() { "$root/target/release/examples/exfatctl" "$image" "$@"; }

run() { # run <size> <cluster-bytes>
    rm -rf "$work"
    mkdir -p "$mnt" "$mirror"
    mkfile -n "$1" "$image"
    attach
    owns
    newfs_exfat -b "$2" -v BMTEST "${dev/disk/rdisk}" >/dev/null
    detach

    # macOS writes first: sets across sectors, many scripts, a fragmented file.
    head -c 3000 /dev/urandom >"$work/a"
    head -c 700000 /dev/urandom >"$work/b"
    head -c 90000 /dev/urandom >"$work/c"
    local long="a long name of the kind that needs several directory entries to hold it"
    local names=("plain.bin" "with space.txt" "中文文件.txt" "Laporan Akhir.txt"
        "日本語のファイル.txt" "देवनागरी.txt" "ｆｕｌｌｗｉｄｔｈ.txt" "Ünïcode Ärger.txt")
    attach mount
    mkdir -p "$mnt/macdir/deeper" "$mirror/macdir/deeper"
    for i in $(seq 1 40); do
        for d in "$mnt" "$mirror"; do cp "$work/a" "$d/macdir/$i $long.bin"; done
    done
    for n in "${names[@]}"; do
        for d in "$mnt" "$mirror"; do cp "$work/a" "$d/$n"; cp "$work/c" "$d/macdir/deeper/$n"; done
    done
    detach

    ctl check
    ctl put "$work/b" models.bin
    ctl put "$work/c" plain.bin
    ctl put "$work/a" "Ünïcode Ärger.txt"
    ctl put "$work/b" "macdir/deeper/中文文件.txt"
    cp "$work/b" "$mirror/models.bin"
    cp "$work/c" "$mirror/plain.bin"
    cp "$work/a" "$mirror/Ünïcode Ärger.txt"
    cp "$work/b" "$mirror/macdir/deeper/中文文件.txt"
    ctl write-at "with space.txt" 2000 "$work/c"
    dd if="$work/c" of="$mirror/with space.txt" bs=1 seek=2000 conv=notrunc 2>/dev/null
    ctl truncate models.bin 1234
    truncate -s 1234 "$mirror/models.bin"
    ctl truncate "plain.bin" 200000
    truncate -s 200000 "$mirror/plain.bin"
    for i in $(seq 1 15); do
        ctl rm "macdir/$i $long.bin"
        rm "$mirror/macdir/$i $long.bin"
    done
    for i in $(seq 16 25); do
        ctl mv "macdir/$i $long.bin" "macdir/deeper/moved $i.bin"
        mv "$mirror/macdir/$i $long.bin" "$mirror/macdir/deeper/moved $i.bin"
    done
    ctl mkdir ours
    mkdir "$mirror/ours"
    for i in $(seq 1 60); do
        ctl put "$work/a" "ours/file number $i.bin"
        cp "$work/a" "$mirror/ours/file number $i.bin"
    done
    ctl mv ours "macdir/ours renamed"
    mv "$mirror/ours" "$mirror/macdir/ours renamed"
    ctl mkdir empty
    ctl rmdir empty
    ctl mv "देवनागरी.txt" "देवनागरी २.txt"
    mv "$mirror/देवनागरी.txt" "$mirror/देवनागरी २.txt"
    ctl check
    ctl ls >/dev/null
    fsck

    attach mount
    same "$mirror" "$mnt"
    # macOS takes over again, and this program reads what it left.
    cp "$work/b" "$mnt/after-mac.bin"
    detach
    ctl check
    fsck
    echo "exfat-macos-check: PASS size=$1 cluster=$2"
}

run 64m 512
run 64m 4096
run 256m 32768

if [ "${1:-}" = --big ]; then
    rm -rf "$work"
    mkdir -p "$mnt"
    mkfile -n 6g "$image"
    attach
    owns
    newfs_exfat -b 32768 -v BMTEST "${dev/disk/rdisk}" >/dev/null
    detach
    len=$(((1 << 32) + 5000000))
    time ctl big big.bin "$len"
    ctl check
    fsck
    attach mount
    [ "$(stat -f %z "$mnt/big.bin")" = "$len" ]
    for at in 0 $((1 << 32)) $((len - 8)); do
        got=$(dd if="$mnt/big.bin" bs=1 skip="$at" count=8 2>/dev/null)
        [ "$got" = ABCDEFGH ] || { echo "bad mark at $at: $got" >&2; exit 1; }
    done
    detach
    du -h "$image"
    echo "exfat-macos-check: PASS file over 4 GiB ($len bytes)"
fi
rm -rf "$work"
