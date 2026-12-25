#!/bin/bash
set -e
cd "$(dirname "$0")"
exec bash rollout_v7_20k.sh --pairing-test --output results_rollout/v7_020000_pairs "$@"
