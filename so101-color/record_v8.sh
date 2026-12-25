#!/bin/bash
set -e
cd "$(dirname "$0")"
exec bash record_v5.sh --num 24 "$@" --stage v8
