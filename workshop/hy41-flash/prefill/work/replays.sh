#!/bin/bash
cd "$(dirname "$0")"; ./build_engine8.sh engine dry && REPLAYS="$1" ./build_engine8.sh replay
