#!/usr/bin/env bash
# Install NVIDIA Nsight Systems (the `nsys` command) on an Ubuntu 24.04 x86_64 GPU machine,
# for step 6. ./run.sh install-nsys runs this; ./run.sh tier1 runs it first.
#
# Google's Deep Learning VM image (common-cu129-ubuntu-2404-nvidia-580) had no nsys 2026.5.2
# and no NVIDIA CUDA apt repository on the H100 run of 31 December 2026, so this script added
# the repository's keyring and installed the package. (Whether the image has an older nsys
# somewhere was not checked.) This script uses an nsys of the pinned version if one is
# already there, and otherwise installs it from NVIDIA's CUDA apt repository
# (https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/). The package
# puts nsys in /opt/nvidia/nsight-systems/<version>/target-linux-x64/ and links
# /usr/local/bin/nsys to it.
#
# The version is pinned: 2026.5.2, the newest in the repository on 31 December 2026. torch
# 2.16.0 uses CUDA 13.2, and an older nsys may not trace a newer CUDA runtime.
set -euo pipefail

VERSION=2026.5.2
PACKAGE="nsight-systems-$VERSION"
REPO=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64

for nsys in "$(command -v nsys || true)" /opt/nvidia/nsight-systems/"$VERSION"/target-linux-x64/nsys; do
    if [ -n "$nsys" ] && [ -x "$nsys" ] && grep -q "$VERSION" <<< "$("$nsys" --version)"; then
        echo "nsys $VERSION is installed: $nsys"
        exit 0
    fi
done

if [ "$(uname -s)" != Linux ] || [ "$(uname -m)" != x86_64 ]; then
    echo "This script installs nsys on Ubuntu 24.04 x86_64 only." >&2
    exit 2
fi

has_candidate() {
    grep -q "Candidate: [0-9]" <<< "$(apt-cache policy "$PACKAGE" 2>/dev/null)"
}
sudo apt-get -o DPkg::Lock::Timeout=300 update -qq
# Add the repository only if apt can't find the package yet: the image may already list
# NVIDIA's repository under another keyring, and adding it twice makes apt refuse to run.
if ! has_candidate; then
    echo "Adding NVIDIA's CUDA apt repository"
    tmp=$(mktemp -d)
    curl -fsSL -o "$tmp/cuda-keyring.deb" "$REPO/cuda-keyring_1.1-1_all.deb"
    sudo dpkg -i "$tmp/cuda-keyring.deb"
    rm -rf "$tmp"
    sudo apt-get -o DPkg::Lock::Timeout=300 update -qq
fi
sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 install -y -qq "$PACKAGE"
for nsys in /opt/nvidia/nsight-systems/"$VERSION"*/target-linux-x64/nsys "$(command -v nsys || true)"; do
    if [ -n "$nsys" ] && [ -x "$nsys" ]; then
        "$nsys" --version
        exit 0
    fi
done
echo "installed $PACKAGE but found no nsys binary; set FLAB_NSYS to its path" >&2
exit 1
