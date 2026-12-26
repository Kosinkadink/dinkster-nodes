#!/usr/bin/env bash
# Copies the staged engine bundle into the WSL lane, checks its hashes and unpacks it.
set -euo pipefail
L="$HOME/lanes/minimax-reference-pruning-2374"
W=/mnt/c/Users/kosin/comfy-vibe-station/lanes/minimax-reference-pruning-2374
mkdir -p "$L"
cd "$L"
cp "$W/ordinary-install/x570-bundle/admission-83a0c69a.tar.gz" .
sha256sum admission-83a0c69a.tar.gz
rm -rf bundle
mkdir bundle
tar -xzf admission-83a0c69a.tar.gz -C bundle
cd bundle
find . -maxdepth 3 | sort | head -80
sums=$(find . -maxdepth 3 -name SHA256SUMS | head -1)
echo "sums: $sums"
(cd "$(dirname "$sums")" && sha256sum -c --quiet SHA256SUMS && echo SUMS_OK && wc -l SHA256SUMS)
