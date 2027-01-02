#!/bin/bash
# mega14-p1200, then the exactness run at 16
cd "$(dirname "$0")"
VJ_DESC="Single-token decode with the reworked expert output step for three weight formats and one merged dense launch, against the present best selection" ./mega14.sh mega14-p1200 1200; echo "rc1200=$?"
VJ_DESC="Exactness of the reworked single-token expert output step and the merged dense launch at a short prompt, before it is merged" ./mega14.sh mega14-e16 16; echo "rc16=$?"
