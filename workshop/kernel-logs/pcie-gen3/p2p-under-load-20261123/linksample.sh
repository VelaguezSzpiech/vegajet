#!/bin/bash
# read-only: negotiated speed/width of both physical links (root port and card upstream port), 5 Hz
while :; do printf "%s" "$(date +%T.%N | cut -c1-12)"; for d in <pci-40> <pci-43> <pci-40> <pci-46>; do printf " | %s %s x%s" $d "$(cut -d' ' -f1 /sys/bus/pci/devices/$d/current_link_speed)" "$(cat /sys/bus/pci/devices/$d/current_link_width)"; done; echo; sleep 0.2; done
