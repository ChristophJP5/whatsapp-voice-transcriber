#!/bin/bash
# Installs the DeepFilterNet3 CLI that removes background noise before
# transcription. The release binary embeds the model, so the daemon stays
# offline after this one download.

set -euo pipefail

VERSION="0.5.6"
REPO="https://github.com/Rikorose/DeepFilterNet/releases/download"
DEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/bin"
DEST="${DEST_DIR}/deep-filter"

case "$(uname -s):$(uname -m)" in
  Darwin:arm64)  ASSET="deep-filter-${VERSION}-aarch64-apple-darwin" ;;
  Darwin:x86_64) ASSET="deep-filter-${VERSION}-x86_64-apple-darwin" ;;
  Linux:aarch64) ASSET="deep-filter-${VERSION}-aarch64-unknown-linux-gnu" ;;
  Linux:armv7l)  ASSET="deep-filter-${VERSION}-armv7-unknown-linux-gnueabihf" ;;
  Linux:x86_64)  ASSET="deep-filter-${VERSION}-x86_64-unknown-linux-musl" ;;
  *)
    echo "No DeepFilterNet build for $(uname -s) $(uname -m)" >&2
    exit 1
    ;;
esac

mkdir -p "${DEST_DIR}"
echo "Downloading ${ASSET}..."
curl -fL -o "${DEST}" "${REPO}/v${VERSION}/${ASSET}"
chmod +x "${DEST}"

"${DEST}" --version
echo "Installed ${DEST}"
