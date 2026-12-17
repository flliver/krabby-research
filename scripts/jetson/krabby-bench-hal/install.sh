#!/bin/bash
# Install krabby-bench-hal's root-owned files on the bench Orin. Robot-affecting: you run it,
# with sudo, as the runbook's deploy step says, after the HAL is stopped by the stop rule.
#
#   sudo bash scripts/jetson/krabby-bench-hal/install.sh
#
# Installs from this folder (the HAL checkout at the deployed commit):
#   krabby-bench-hal.service -> /etc/systemd/system/krabby-bench-hal.service   (root 0644)
#   krabby-bench-portal.service -> /etc/systemd/system/krabby-bench-portal.service (root 0644)
#   bench-orin.env           -> /etc/krabby/krabby-bench-hal.env               (root 0644)
#   krabby-bench-can-up      -> /usr/local/sbin/krabby-bench-can-up            (root 0755)
#   krabby-bench-hal-check   -> /usr/local/sbin/krabby-bench-hal-check         (root 0755)
# then daemon-reload and enable both units (so they start at boot). It does NOT start either unit:
# that is the runbook's next step, on your yes. It never installs a local env file
# (/etc/krabby/krabby-bench-hal.local.env is yours to write, from krabby-bench-hal.local.env.example).
# It prints each installed file's sha256 beside the repo copy's.
set -eu
[ "$(id -u)" = 0 ] || { echo "install.sh: run with sudo"; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd -P)

install -D -m 644 -o root -g root "$HERE/krabby-bench-hal.service" /etc/systemd/system/krabby-bench-hal.service
install -D -m 644 -o root -g root "$HERE/krabby-bench-portal.service" /etc/systemd/system/krabby-bench-portal.service
install -D -m 644 -o root -g root "$HERE/bench-orin.env" /etc/krabby/krabby-bench-hal.env
install -D -m 755 -o root -g root "$HERE/krabby-bench-can-up" /usr/local/sbin/krabby-bench-can-up
install -D -m 755 -o root -g root "$HERE/krabby-bench-hal-check" /usr/local/sbin/krabby-bench-hal-check
systemctl daemon-reload
systemctl enable krabby-bench-hal.service krabby-bench-portal.service

echo "--- installed vs repo (sha256):"
for pair in \
    "krabby-bench-hal.service:/etc/systemd/system/krabby-bench-hal.service" \
    "krabby-bench-portal.service:/etc/systemd/system/krabby-bench-portal.service" \
    "bench-orin.env:/etc/krabby/krabby-bench-hal.env" \
    "krabby-bench-can-up:/usr/local/sbin/krabby-bench-can-up" \
    "krabby-bench-hal-check:/usr/local/sbin/krabby-bench-hal-check"; do
    src=${pair%%:*}; dst=${pair#*:}
    a=$(sha256sum "$HERE/$src" | cut -c1-64); b=$(sha256sum "$dst" | cut -c1-64)
    [ "$a" = "$b" ] && m=same || m=DIFFERENT
    echo "$b  $dst  ($m as repo $src)"
done
for unit in krabby-bench-hal krabby-bench-portal; do
    echo "--- $unit: $(systemctl is-active $unit || true), enabled: $(systemctl is-enabled $unit || true)"
done
echo "Neither unit is started. To start, on your yes (you at the robot for the HAL):"
echo "  sudo systemctl start krabby-bench-portal   # the local page, 127.0.0.1:9100 (starts nothing that drives)"
echo "  sudo systemctl start krabby-bench-hal      # the HAL: robot-affecting"
