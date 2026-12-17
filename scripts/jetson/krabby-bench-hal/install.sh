#!/bin/bash
# Install krabby-bench-hal's root-owned files on an Orin. Robot-affecting: you run it, with sudo,
# as the runbook's deploy step says, after the HAL is stopped by the stop rule.
#
#   sudo bash scripts/jetson/krabby-bench-hal/install.sh                # the bench Orin (the default)
#   sudo bash scripts/jetson/krabby-bench-hal/install.sh bench-orin     # the same
#   sudo bash scripts/jetson/krabby-bench-hal/install.sh robot-orin     # the robot's Orin (krabigail)
#
# Installs from this folder (the HAL checkout at the deployed commit):
#   krabby-bench-hal.service    -> /etc/systemd/system/krabby-bench-hal.service    (root 0644)
#   krabby-bench-portal.service -> /etc/systemd/system/krabby-bench-portal.service (root 0644)
#   <orin>.env                  -> /etc/krabby/krabby-bench-hal.env                (root 0644)
#   krabby-bench-can-up         -> /usr/local/sbin/krabby-bench-can-up             (root 0755)
#   krabby-bench-hal-check      -> /usr/local/sbin/krabby-bench-hal-check          (root 0755)
# then daemon-reload and enable both units (so they start at boot). It does NOT start either unit:
# that is the runbook's next step, on your yes. It never installs a local env file
# (/etc/krabby/krabby-bench-hal.local.env is yours to write, from krabby-bench-hal.local.env.example).
#
# bench-orin installs the two unit files byte-identical to the repo. robot-orin installs them
# rendered for the robot's Orin: the line `User=nicks-bench-orin` becomes `User=krabigail` and every
# `/home/nicks-bench-orin/` becomes `/home/krabigail/`; nothing else changes
# (tests/unit/scripts/test_install_orins.py checks that). Each Orin gets its own committed env file.
# It prints each installed file's sha256 beside the copy it installed from.
set -eu
[ "$(id -u)" = 0 ] || { echo "install.sh: run with sudo"; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd -P)

ORIN=${1:-bench-orin}
case $ORIN in
    bench-orin) HAL_USER=nicks-bench-orin ;;
    robot-orin) HAL_USER=krabigail ;;
    *) echo "install.sh: unknown Orin '$ORIN' (bench-orin or robot-orin)"; exit 1 ;;
esac
[ $# -le 1 ] || { echo "install.sh: one argument at most, the Orin's name"; exit 1; }
[ -r "$HERE/$ORIN.env" ] || { echo "install.sh: no $HERE/$ORIN.env"; exit 1; }
id "$HAL_USER" >/dev/null 2>&1 || { echo "install.sh: user $HAL_USER doesn't exist here: wrong Orin for '$ORIN'?"; exit 1; }

# The rendered unit files go in a temp folder, so the checkout stays clean (the commit check
# refuses a dirty tree).
SRC=$(mktemp -d)
trap 'rm -rf "$SRC"' EXIT
for unit in krabby-bench-hal.service krabby-bench-portal.service; do
    sed -e "s#^User=nicks-bench-orin\$#User=$HAL_USER#" \
        -e "s#/home/nicks-bench-orin/#/home/$HAL_USER/#g" \
        "$HERE/$unit" > "$SRC/$unit"
    if [ "$HAL_USER" != nicks-bench-orin ] && grep -qE '^User=nicks-bench-orin$|/home/nicks-bench-orin/' "$SRC/$unit"; then
        echo "install.sh: $unit still names the bench user after rendering"; exit 1
    fi
done
cp "$HERE/$ORIN.env" "$HERE/krabby-bench-can-up" "$HERE/krabby-bench-hal-check" "$SRC/"

install -D -m 644 -o root -g root "$SRC/krabby-bench-hal.service" /etc/systemd/system/krabby-bench-hal.service
install -D -m 644 -o root -g root "$SRC/krabby-bench-portal.service" /etc/systemd/system/krabby-bench-portal.service
install -D -m 644 -o root -g root "$SRC/$ORIN.env" /etc/krabby/krabby-bench-hal.env
install -D -m 755 -o root -g root "$SRC/krabby-bench-can-up" /usr/local/sbin/krabby-bench-can-up
install -D -m 755 -o root -g root "$SRC/krabby-bench-hal-check" /usr/local/sbin/krabby-bench-hal-check
systemctl daemon-reload
systemctl enable krabby-bench-hal.service krabby-bench-portal.service

[ "$HAL_USER" = nicks-bench-orin ] && note="" || note="; the unit files rendered for $HAL_USER"
echo "--- $ORIN: installed vs source (sha256$note):"
for pair in \
    "krabby-bench-hal.service:/etc/systemd/system/krabby-bench-hal.service" \
    "krabby-bench-portal.service:/etc/systemd/system/krabby-bench-portal.service" \
    "$ORIN.env:/etc/krabby/krabby-bench-hal.env" \
    "krabby-bench-can-up:/usr/local/sbin/krabby-bench-can-up" \
    "krabby-bench-hal-check:/usr/local/sbin/krabby-bench-hal-check"; do
    src=${pair%%:*}; dst=${pair#*:}
    a=$(sha256sum "$SRC/$src" | cut -c1-64); b=$(sha256sum "$dst" | cut -c1-64); r=$(sha256sum "$HERE/$src" | cut -c1-64)
    [ "$a" = "$b" ] && m=same || m=DIFFERENT
    [ "$a" = "$r" ] && how="repo $src" || how="repo $src rendered for $HAL_USER; the repo copy is $r"
    echo "$b  $dst  ($m as $how)"
done
for unit in krabby-bench-hal krabby-bench-portal; do
    echo "--- $unit: $(systemctl is-active $unit || true), enabled: $(systemctl is-enabled $unit || true)"
done
echo "Neither unit is started. To start, on your yes (you at the robot for the HAL):"
echo "  sudo systemctl start krabby-bench-portal   # the local page, 127.0.0.1:9100 (starts nothing that drives)"
echo "  sudo systemctl start krabby-bench-hal      # the HAL: robot-affecting"
