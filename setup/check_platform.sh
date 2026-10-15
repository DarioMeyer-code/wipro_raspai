#!/usr/bin/env bash
# Read-only overview of the platform state (no changes to the system).
# Usage: ./setup/check_platform.sh
# Compare the output with the "Tested versions" table in the root README.

section() { printf '\n=== %s ===\n' "$1"; }

section "System"
hostname
uname -r
grep PRETTY_NAME /etc/os-release

section "Hailo accelerator"
lspci | grep -i hailo || echo "Hailo device not found on PCIe"
dkms status 2>/dev/null | grep -i hailo || echo "No Hailo DKMS module"
lsmod | grep -i hailo || echo "Hailo kernel module not loaded"
ls -l /dev/hailo* 2>/dev/null || echo "/dev/hailo* missing"
(cd "$HOME" && hailortcli fw-control identify)

section "Packages"
dpkg -l | grep -Ei "hailo|rpicam-apps|picamera2" | awk '{print $1, $2, $3}'

section "Camera"
rpicam-hello --list-cameras 2>&1 | head -n 10

section "Audio capture devices"
arecord -l 2>/dev/null || echo "arecord not available"

section "Temperature / throttling / disk"
vcgencmd measure_temp
vcgencmd get_throttled
df -h /
