#!/usr/bin/env bash
# One-time setup of the GPU machine for lab 10's Tier 1. Run it as `./run.sh setup`.
#
# 1. Docker, which Harbor needs for the task containers of step 6 and step 7 needs for the agent's
#    sandbox. If `docker` or `docker compose` is missing, it installs Ubuntu's packages. Adding
#    this user to the docker group takes effect at the next login, so the first run stops there:
#    run it again in a new ssh session (`gpu/gcp.sh run` opens a new one each time).
# 2. The vLLM environment (tier1/) and the lab's main environment.
# 3. The model weights (31 GB), into the Hugging Face cache, at the revision serve.py pins.
set -euo pipefail
cd "$(dirname "$0")/.."
apt_install() {
    sudo apt-get -o DPkg::Lock::Timeout=300 update -qq
    sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 install -y -qq "$@" \
        > /dev/null
}
if ! command -v docker > /dev/null; then
    echo "installing Docker (Ubuntu's docker.io and docker-compose-v2)"
    apt_install docker.io docker-compose-v2
elif ! docker compose version > /dev/null 2>&1; then
    echo "installing the docker compose plugin"
    apt_install docker-compose-plugin || apt_install docker-compose-v2
fi
if ! docker info > /dev/null 2>&1; then
    if ! id -nG | grep -qw docker; then
        sudo usermod -aG docker "$USER"
        echo "added $USER to the docker group: run ./run.sh setup again in a new ssh session"
        exit 0
    fi
    sudo systemctl start docker
    docker info > /dev/null
fi
docker --version
docker compose version
uv sync --project tier1
uv sync
read -r model revision < <(uv run python -c \
    "from solution.serve import MODEL, REVISION; print(MODEL, REVISION)")
tier1/.venv/bin/hf download "$model" --revision "$revision" > /dev/null
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "setup done: Docker works, both environments are synced and $model is downloaded"
