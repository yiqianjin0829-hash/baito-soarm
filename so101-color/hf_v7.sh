#!/bin/bash
set -e
cd "$(dirname "$0")"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate lerobot
export HF_HUB_DISABLE_UPDATE_CHECK=1
unset HF_HUB_OFFLINE
case "${1:-plan}" in
  login) hf auth login --format human && hf auth whoami --format human ;;
  whoami) hf auth whoami --format human ;;
  prices) hf jobs hardware --format human ;;
  *) exec python cloud/jobs_v7.py "$@" ;;
esac
