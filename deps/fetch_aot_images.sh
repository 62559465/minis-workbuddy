#!/bin/bash
# ============================================================================
# [T-ios-aojit] Download + verify + unpack pre-recorded AOT images at build time.
# Called by codemagic.yaml before "Build native dependencies".
# Images are abi=bd14aa62, recorded against Alpine 3.21 snapshots matching
# the current rootfs, from https://github.com/doimty/minis-ish.
# 65 images, ~2.46GB uncompressed assembly; too large to commit to git.
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AOT_DIR="$SCRIPT_DIR/aot"
BASE="https://github.com/doimty/minis-ish/releases/download/aojit-bd14aa62"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

command -v zstd >/dev/null 2>&1 || { echo "[aojit] zstd missing, installing"; brew install zstd; }
mkdir -p "$AOT_DIR"

echo "== [aojit] downloading SHA256SUMS =="
curl -fsSL --retry 5 --retry-delay 2 -o "$TMP/SHA256SUMS" "$BASE/SHA256SUMS"

for b in core tools big; do
    f="aojit-bd14aa62-$b-S.tar.zst"
    echo "== [aojit] downloading $f =="
    curl -fsSL --retry 5 --retry-delay 2 -o "$TMP/$f" "$BASE/$f"
    echo "== [aojit] verifying $f =="
    (cd "$TMP" && grep " $f\$" SHA256SUMS | sha256sum -c -)
    echo "== [aojit] unpacking $f -> deps/aot/ =="
    zstd -dc "$TMP/$f" | tar -xf - -C "$AOT_DIR"
done

COUNT=$(find "$AOT_DIR" -maxdepth 1 -name 'aot_*.S' | wc -l | tr -d ' ')
echo "== [aojit] done: $COUNT AOT images in $AOT_DIR =="
if [ "$COUNT" -lt 60 ]; then
    echo "ERROR: expected >=60 AOT images, got $COUNT" >&2
    exit 1
fi
