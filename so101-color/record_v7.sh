#!/bin/bash
# Resume the 48 wide-area demonstrations, always showing placement before capture.
set -e
cd "$(dirname "$0")"
exec bash record_v5.sh --num 48 "$@" --stage v7
