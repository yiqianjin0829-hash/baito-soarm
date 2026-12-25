#!/bin/bash
# Keep the V8 hyperparameters; use a separate trainer, checkpoints and logs.
set -e
cd "$(dirname "$0")"
exec bash train_v8.sh --v9 "$@"
