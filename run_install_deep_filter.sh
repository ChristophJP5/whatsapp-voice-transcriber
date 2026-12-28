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
  Darwin:arm64)
    ASSET="deep-filter-${VERSION}-aarch64-apple-darwin"
    SHA256="4601e7f4e4c03e59a4c5b5000216ef3add3e808799cfccd95e14e83ea4611081"
    ;;
  Darwin:x86_64)
    ASSET="deep-filter-${VERSION}-x86_64-apple-darwin"
    SHA256="d3be84003acb7c23e738ad7f70a158ec779a8d233a82e7fa3e717d112eb5b50f"
    ;;
  Linux:aarch64)
    ASSET="deep-filter-${VERSION}-aarch64-unknown-linux-gnu"
    SHA256="14e02a1c0028f3ca0bdf83b62b3336e56ba0556894ef295a95e8573f06557166"
    ;;
  Linux:armv7l)
    ASSET="deep-filter-${VERSION}-armv7-unknown-linux-gnueabihf"
    SHA256="29feffdfacbaa30ff7811bd275f252d405d43ad6e5523ffcedeaf3ff5bb8335b"
    ;;
  Linux:x86_64)
    ASSET="deep-filter-${VERSION}-x86_64-unknown-linux-musl"
    SHA256="70775e251eee44c0f2451a1e833326cf8bcbbe304d3e7cd12851e6fce72ef7da"
    ;;
  *)
    echo "No DeepFilterNet build for $(uname -s) $(uname -m)" >&2
    exit 1
    ;;
esac

mkdir -p "${DEST_DIR}"
DOWNLOAD="${DEST_DIR}/.deep-filter-download.$$"
trap 'rm -f "${DOWNLOAD}"' EXIT

echo "Downloading ${ASSET}..."
curl -fL -o "${DOWNLOAD}" "${REPO}/v${VERSION}/${ASSET}"

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_SHA256="$(sha256sum "${DOWNLOAD}" | awk '{print $1}')"
else
  ACTUAL_SHA256="$(shasum -a 256 "${DOWNLOAD}" | awk '{print $1}')"
fi

if [ "${ACTUAL_SHA256}" != "${SHA256}" ]; then
  echo "Checksum mismatch for ${ASSET}" >&2
  echo "expected: ${SHA256}" >&2
  echo "actual:   ${ACTUAL_SHA256}" >&2
  exit 1
fi

mv "${DOWNLOAD}" "${DEST}"
chmod +x "${DEST}"
trap - EXIT

"${DEST}" --version
echo "Installed ${DEST}"
