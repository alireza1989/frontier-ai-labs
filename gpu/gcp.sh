#!/usr/bin/env bash
# Run lab steps on a rented Google Cloud GPU machine, copy the results back, delete the machine.
#
#   gpu/gcp.sh create NAME MACHINE [ZONE]   make a spot VM, for example
#                                           gpu/gcp.sh create lab02 a3-highgpu-1g us-central1-a
#   gpu/gcp.sh setup  NAME                  copy this repo's committed code there (over any earlier
#                                           copy, keeping outputs/) and install uv
#   gpu/gcp.sh env    NAME VAR [VAR...]     copy these variables from this shell to the VM, for
#                                           steps that call an API (keys, model ids, HF_TOKEN)
#   gpu/gcp.sh hf-token NAME                copy $HF_TOKEN to the VM's Hugging Face token file
#                                           (for gated models such as Gemma)
#   gpu/gcp.sh docker NAME                  install Docker if missing (for steps that run Harbor)
#   gpu/gcp.sh run    NAME LAB STEP [ARGS]  start ./run.sh STEP in labs/LAB in the background
#                                           (LAB "capstone" means the capstone/ folder)
#   gpu/gcp.sh log    NAME LAB              the last lines of that run's log
#   gpu/gcp.sh fetch  NAME LAB              copy labs/LAB/results/ back into this checkout
#   gpu/gcp.sh start  NAME                  start a VM that was stopped (TERMINATION_ACTION=STOP)
#   gpu/gcp.sh delete NAME                  delete the VM (and its disk)
#   gpu/gcp.sh list                         the VMs this project has running
#
# The project is the one `gcloud config get-value project` names; set CLOUDSDK_CORE_PROJECT to
# use another. Every VM is spot (PROVISIONING=STANDARD makes an on-demand one), deletes itself if
# Google takes it back, and deletes itself after MAX_RUN (default 12h) whatever happens, so a
# forgotten machine cannot keep charging for days
# (https://cloud.google.com/compute/docs/instances/limit-vm-runtime). With TERMINATION_ACTION=STOP
# both of those stop the VM instead of deleting it.
# Spot machines can be stopped at any time: steps that run for hours save checkpoints. Those are
# on the VM's disk, which DELETE removes with it; for a long run, create the VM with
# TERMINATION_ACTION=STOP so a preempted VM stops instead, keeps its disk (still billed for the
# disk), and `start` brings it back for a rerun that resumes. Delete it yourself when done.
set -euo pipefail

ZONE_DEFAULT=us-central1-a
IMAGE_FAMILY=common-cu129-ubuntu-2404-nvidia-580 # NVIDIA driver 580, CUDA 12.9
IMAGE_PROJECT=deeplearning-platform-release
DISK_GB=${DISK_GB:-200}
MAX_RUN=${MAX_RUN:-12h}
TERMINATION_ACTION=${TERMINATION_ACTION:-DELETE}
PROVISIONING=${PROVISIONING:-SPOT} # STANDARD for an on-demand VM that Google won't take back
REMOTE=frontier-ai-labs

zone_of() {
    gcloud compute instances list --filter="name=$1" --format="value(zone.basename())" | head -1
}

# labs/LAB, or capstone/ for "capstone"
folder_of() {
    if [ "$1" = capstone ]; then echo capstone; else echo "labs/$1"; fi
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
        extra=()
        # H100 machines (a3-*) come with local SSDs. With STOP and a maximum run time gcloud requires
        # this flag, and it allows it only then
        # (https://docs.cloud.google.com/sdk/gcloud/reference/compute/instances/create).
        case "$machine:$TERMINATION_ACTION" in
            a3-*:STOP) extra=(--discard-local-ssds-at-termination-timestamp=true) ;;
        esac
        # NESTED=1: nested virtualization (KVM inside the VM), for steps that run VMs in Docker
        # (lab 14's OSWorld desktops); Google allows it on Intel machine types such as A2.
        if [ "${NESTED:-0}" = 1 ]; then extra+=(--enable-nested-virtualization); fi
        gcloud compute instances create "$name" ${extra[@]+"${extra[@]}"} \
            --zone "$zone" \
            --machine-type "$machine" \
            --provisioning-model "$PROVISIONING" \
            --instance-termination-action "$TERMINATION_ACTION" \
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
        # Only committed files go up: no outputs/, data, keys or local notes. They are unpacked over
        # any earlier copy, so a rerun of setup ships a code fix without deleting outputs/ or
        # checkpoints (files deleted from the repo stay on the VM).
        # Python's headers, g++ and make are installed too: Triton and vLLM compile C and C++ at run
        # time, and lab 03 builds llama.cpp with CMake.
        # A COMMIT file records which commit this is, since the copy has no .git (flab reads it).
        sha=$(git -C "$(dirname "$0")/.." rev-parse HEAD)
        git -C "$(dirname "$0")/.." archive --format=tar.gz -o "$tmp/repo.tar.gz" \
            --add-virtual-file="COMMIT:$sha" HEAD
        gcloud compute scp --zone "$(zone_of "$name")" "$tmp/repo.tar.gz" "$name:repo.tar.gz"
        rm -rf "$tmp"
        # Ubuntu's unattended upgrades can replace the NVIDIA driver's libraries in the background,
        # which breaks CUDA ("Driver/library version mismatch") until a reboot; turn them off.
        if ! ssh_to "$name" "sudo systemctl disable --now unattended-upgrades apt-daily.timer \
            apt-daily-upgrade.timer >/dev/null 2>&1; sudo systemctl stop apt-daily.service \
            apt-daily-upgrade.service >/dev/null 2>&1; nvidia-smi >/dev/null 2>&1"; then
            echo "the NVIDIA driver on $name needs a reboot (or ssh failed): rebooting;" \
                "run setup again in a minute" >&2
            ssh_to "$name" "sudo reboot" || true
            exit 75
        fi
        # results/ files already on the VM (a lab's or the capstone's) are kept, not replaced by the
        # committed copies, so a rerun of setup cannot overwrite results that were not fetched yet.
        ssh_to "$name" "mkdir -p $REMOTE && tar -xzf repo.tar.gz -C $REMOTE --wildcards \
            --exclude='labs/*/results/*' --exclude='capstone/results/*' && { tar -xzf repo.tar.gz \
            -C $REMOTE --wildcards --skip-old-files 'labs/*/results/*' 'capstone/results/*' \
            2>/dev/null || true; } \
            && (command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh) >/dev/null \
            && { [ -f /usr/include/python3.12/Python.h ] && command -v g++ >/dev/null && command -v make >/dev/null \
                || { sudo apt-get -o DPkg::Lock::Timeout=300 update -qq \
                && sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 install -y -qq \
                python3.12-dev g++ make; } \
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
    docker)
        name=${2:?name}
        # Harbor runs each task in a container. The user joins the docker group, which takes
        # effect in the next ssh session (every gcp.sh command opens a new one).
        ssh_to "$name" "command -v docker >/dev/null || { sudo apt-get -o DPkg::Lock::Timeout=300 \
            update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 \
            install -y -qq docker.io docker-compose-v2; } >/dev/null && sudo usermod -aG docker \$USER \
            && sudo docker run --rm hello-world >/dev/null && echo docker ok"
        ;;
    env)
        name=${2:?name}
        shift 2
        [ $# -gt 0 ] || { echo "name at least one variable" >&2; exit 2; }
        # The values go through ssh's standard input into ~/.flab_env (readable by the VM's user
        # only), never onto a command line, and `run` loads that file. They are gone with the VM.
        for var in "$@"; do
            [ -n "${!var:-}" ] || { echo "$var is not set in this shell" >&2; exit 2; }
        done
        for var in "$@"; do
            printf 'export %s=%q\n' "$var" "${!var}"
        done | ssh_to "$name" "umask 077 && cat > ~/.flab_env && echo wrote ~/.flab_env: $*"
        ;;
    run)
        name=${2:?name}
        lab=${3:?lab folder, such as 02-attention}
        step=${4:?step}
        shift 4
        # nohup, so the run goes on if the ssh connection drops; `log` shows how it is doing.
        # ~/.flab_env holds the variables `env` copied, if any.
        ssh_to "$name" "cd $REMOTE/$(folder_of "$lab") && export PATH=\$HOME/.local/bin:\$PATH \
            && { [ ! -f ~/.flab_env ] || . ~/.flab_env; } \
            && nohup ./run.sh $step $* > run-$step.log 2>&1 < /dev/null & echo started $lab $step"
        ;;
    log)
        name=${2:?name}
        lab=${3:?lab}
        ssh_to "$name" "tail -n 30 $REMOTE/$(folder_of "$lab")/run-*.log"
        ;;
    fetch)
        name=${2:?name}
        lab=${3:?lab}
        gcloud compute scp --zone "$(zone_of "$name")" --recurse \
            "$name:$REMOTE/$(folder_of "$lab")/results/*" "$(dirname "$0")/../$(folder_of "$lab")/results/"
        ;;
    start)
        name=${2:?name}
        gcloud compute instances start "$name" --zone "$(zone_of "$name")"
        ;;
    delete)
        name=${2:?name}
        gcloud compute instances delete "$name" --zone "$(zone_of "$name")" --quiet
        ;;
    list)
        gcloud compute instances list --format="table(name,zone.basename(),machineType.basename(),status,creationTimestamp)"
        ;;
    *)
        sed -n '2,30p' "$0"
        exit 2
        ;;
esac
