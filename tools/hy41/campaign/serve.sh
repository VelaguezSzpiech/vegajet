#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# HY41 certification server for card.sh live. All inputs are in the sealed build.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
sha256sum --quiet -c live.sha256 || exit 3
exec python3 -IB server.py "$@"
