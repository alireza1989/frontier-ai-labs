#!/usr/bin/env bash
# Run lab steps on a rented Google Cloud GPU machine, copy the results back, delete the machine.
#
#   gpu/gcp.sh create NAME MACHINE [ZONE]   make a spot VM, for example
#                                           gpu/gcp.sh create lab02 a3-highgpu-1g us-central1-a
#   gpu/gcp.sh setup  NAME                  copy this repo's committed code there and install uv
#   gpu/gcp.sh hf-token NAME                copy $HF_TOKEN to the VM's Hugging Face token file
#                                           (for gated models such as Gemma)
#   gpu/gcp.sh run    NAME LAB STEP [ARGS]  start ./run.sh STEP in labs/LAB in the background
#   gpu/gcp.sh log    NAME LAB              the last lines of that run's log
#   gpu/gcp.sh fetch  NAME LAB              copy labs/LAB/results/ back into this checkout
#   gpu/gcp.sh delete NAME                  delete the VM (and its disk)
#   gpu/gcp.sh list                         the VMs this project has running
#
# The project is the one `gcloud config get-value project` names; set CLOUDSDK_CORE_PROJECT to
# use another. Every VM is spot, deletes itself if Google takes it back, and deletes itself after
# MAX_RUN (default 12h) whatever happens, so a forgotten machine cannot keep charging for days
# (https://cloud.google.com/compute/docs/instances/limit-vm-runtime).
# Spot machines can be stopped at any time: steps that run for hours save checkpoints.
set -euo pipefail

ZONE_DEFAULT=us-central1-a
IMAGE_FAMILY=common-cu129-ubuntu-2404-nvidia-580 # NVIDIA driver 580, CUDA 12.9
IMAGE_PROJECT=deeplearning-platform-release
DISK_GB=${DISK_GB:-200}
MAX_RUN=${MAX_RUN:-12h}
REMOTE=frontier-ai-labs

zone_of() {
    gcloud compute instances list --filter="name=$1" --format="value(zone.basename())" | head -1
}

ssh_to() {
    local name=$1
    shift
    gcloud compute ssh "$name" --zone "$(zone_of "$name")" --command "$*"
}

case "${1:-}" in
    create)
        name=${2:?name}
        machine=${3:?machine type, such as a3-highgpu-1g}
        zone=${4:-$ZONE_DEFAULT}
        gcloud compute instances create "$name" \
            --zone "$zone" \
            --machine-type "$machine" \
            --provisioning-model SPOT \
            --instance-termination-action DELETE \
            --max-run-duration "$MAX_RUN" \
            --maintenance-policy TERMINATE \
            --image-family "$IMAGE_FAMILY" \
            --image-project "$IMAGE_PROJECT" \
            --boot-disk-size "${DISK_GB}GB" \
            --metadata install-nvidia-driver=True
        ;;
    setup)
        name=${2:?name}
        tmp=$(mktemp -d)
        # Only committed files go up: no outputs/, data, keys or local notes.
        # Python's headers and g++ are installed too: Triton and vLLM compile C and C++ at run time.
        # A COMMIT file records which commit this is, since the copy has no .git (flab reads it).
        sha=$(git -C "$(dirname "$0")/.." rev-parse HEAD)
        git -C "$(dirname "$0")/.." archive --format=tar.gz -o "$tmp/repo.tar.gz" \
            --add-virtual-file="COMMIT:$sha" HEAD
        gcloud compute scp --zone "$(zone_of "$name")" "$tmp/repo.tar.gz" "$name:repo.tar.gz"
        rm -rf "$tmp"
        # Ubuntu's unattended upgrades can replace the NVIDIA driver's libraries in the background,
        # which breaks CUDA ("Driver/library version mismatch") until a reboot; turn them off.
        ssh_to "$name" "sudo systemctl disable --now unattended-upgrades apt-daily.timer \
            apt-daily-upgrade.timer >/dev/null 2>&1; nvidia-smi >/dev/null 2>&1 \
            || { echo 'the NVIDIA driver needs a reboot: rebooting'; sudo reboot; }" || true
        ssh_to "$name" "rm -rf $REMOTE && mkdir $REMOTE && tar -xzf repo.tar.gz -C $REMOTE \
            && (command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh) >/dev/null \
            && { [ -f /usr/include/python3.12/Python.h ] && command -v g++ >/dev/null \
                || { sudo apt-get -o DPkg::Lock::Timeout=300 update -qq \
                && sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 install -y -qq \
                python3.12-dev g++; } \
                >/dev/null; } \
            && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
        ;;
    hf-token)
        name=${2:?name}
        : "${HF_TOKEN:?set HF_TOKEN to a Hugging Face token first}"
        # The token goes over ssh's standard input into the file huggingface_hub reads
        # (~/.cache/huggingface/token), so it never appears on a command line or in a log.
        # It is deleted with the VM.
        printf '%s' "$HF_TOKEN" | gcloud compute ssh "$name" --zone "$(zone_of "$name")" \
            --command "umask 077 && mkdir -p ~/.cache/huggingface && cat > ~/.cache/huggingface/token \
            && chmod 600 ~/.cache/huggingface/token"
        ;;
    run)
        name=${2:?name}
        lab=${3:?lab folder, such as 02-attention}
        step=${4:?step}
        shift 4
        # nohup, so the run goes on if the ssh connection drops; `log` shows how it is doing.
        ssh_to "$name" "cd $REMOTE/labs/$lab && export PATH=\$HOME/.local/bin:\$PATH \
            && nohup ./run.sh $step $* > run-$step.log 2>&1 < /dev/null & echo started $lab $step"
        ;;
    log)
        name=${2:?name}
        lab=${3:?lab}
        ssh_to "$name" "tail -n 30 $REMOTE/labs/$lab/run-*.log"
        ;;
    fetch)
        name=${2:?name}
        lab=${3:?lab}
        gcloud compute scp --zone "$(zone_of "$name")" --recurse \
            "$name:$REMOTE/labs/$lab/results/*" "$(dirname "$0")/../labs/$lab/results/"
        ;;
    delete)
        name=${2:?name}
        gcloud compute instances delete "$name" --zone "$(zone_of "$name")" --quiet
        ;;
    list)
        gcloud compute instances list --format="table(name,zone.basename(),machineType.basename(),status,creationTimestamp)"
        ;;
    *)
        sed -n '2,18p' "$0"
        exit 2
        ;;
esac
