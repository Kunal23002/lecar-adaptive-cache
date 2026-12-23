#!/bin/sh
# Download the CloudPhysics block-storage trace that libCacheSim ships as sample
# data (1 MB, one block id per line). It isn't redistributed in this repo.
set -eu

commit="${TRACE_COMMIT:-7f5efb5930ddb339cb72cc51ec31687b5ad172b2}"
sha256="1b48334535801ae862d53e9d7623467186eeb93054462b38021fef273cab0439"
dest="$(dirname "$0")/../data/cloudphysics.txt"

mkdir -p "$(dirname "$dest")"
curl -fsSL -o "$dest" \
  "https://raw.githubusercontent.com/1a1a11a/libCacheSim/$commit/data/cloudPhysicsIO.txt"

if command -v sha256sum >/dev/null; then
  actual=$(sha256sum "$dest" | cut -d' ' -f1)
else
  actual=$(shasum -a 256 "$dest" | cut -d' ' -f1)
fi
if [ "$actual" != "$sha256" ]; then
  echo "checksum mismatch: expected $sha256, got $actual" >&2
  rm -f "$dest"
  exit 1
fi
echo "saved $dest"
