# Deploy runbook: a pushed commit onto the bench Orin (and the robot's, section 7)

How `krabby-bench-hal` gets a new commit. Commands run from the desktop's `krabby-research`
checkout unless they say `ssh bench-orin`. `SHA` is the full commit hash and `S` its first 12
characters:

```bash
SHA=<full commit hash>; S=${SHA:0:12}
```

| Step | Robot-affecting? | Who |
|---|---|---|
| 1. Preflight | no (read-only) | Claude or you |
| 2. Stage | no: nothing touches the HAL's checkout, its venv or the unit | Claude or you |
| 3. Deploy | **yes**: your yes, you at the robot | you type every `sudo` |
| 4. Record | no | Claude or you |
| 5. Roll back | **yes** | you |

Section 6 (the local portal and local env file, for P2's gates) comes after a deploy.
Section 7 is the robot's Orin (`robot-orin`, P1r): what differs there, and its own checks.

The robot rules in `~/krabby/CLAUDE.md` apply throughout: one named robot session, a yes per
robot-affecting action, stopping always allowed.

## 1. Preflight (read-only)

```bash
ssh bench-orin '
  echo "== hold";   systemctl show krabby-locomotion -p DropInPaths -p ActiveState -p UnitFileState -p NeedDaemonReload
                    test -e /etc/krabby/locomotion-allowed && echo "ALLOW FILE PRESENT: stop" || echo "no allow file (held)"
  echo "== stop rule"; sudo -n -l | grep -F "systemctl stop krabby-bench-hal krabby-locomotion"
  echo "== units";  systemctl is-active krabby-bench-hal krabby-agent krabby-locomotion
  echo "== can0";   ip -details -statistics link show can0
  echo "== census"; timeout 5 candump -L can0 | awk "{print \$3}" | cut -d"#" -f1 | sort | uniq -c
  echo "== zed";    lsusb | grep -i 2b03 || echo "no ZED on USB"
  echo "== checkout"; git -C ~/krabby-hal/krabby-research rev-parse HEAD 2>/dev/null && git -C ~/krabby-hal/krabby-research status --porcelain | head
  echo "== venv";   readlink -f ~/krabby-hal/venv 2>/dev/null || echo "no venv link yet"
'
```

Stop and tell Nick if the hold is missing, the allow file exists, the stop rule isn't listed,
the census shows a `0x100` sender, or the checkout is dirty. `candump` is listen-only: it sends nothing.

## 2. Stage (not robot-affecting)

**2a. The commit must be on origin.** No unpushed commit goes on the robot.

```bash
git fetch --prune origin && git branch -r --contains "$SHA" | grep -E '^\s*origin/' || echo "NOT ON ORIGIN: stop"
```

**2b. Push it into the bare staging repository** (first time only: create it).

```bash
ssh bench-orin 'mkdir -p ~/krabby-hal && test -d ~/krabby-hal/staging.git || git init --bare ~/krabby-hal/staging.git'
git push bench-orin:krabby-hal/staging.git "$SHA:refs/heads/staged/$S"
```

The first push carries the whole history (about 1.8 GB). There are no GitHub credentials on the Orin.

**2c. A scratch worktree of the commit** (never the HAL's checkout):

```bash
ssh bench-orin "git -C ~/krabby-hal/staging.git worktree add --detach /tmp/krabby-stage-$S $SHA"
```

**2d. The venv, if the lock changed.** The unit runs `~/krabby-hal/venv`; a new lock gets a new
venv beside it, and the deploy swaps the link.

```bash
ssh bench-orin "bash /tmp/krabby-stage-$S/scripts/jetson/krabby-bench-hal/build-venv.sh"
```

It prints `build-venv: OK <venv>`, the lock's and the freeze's sha256, and where `pyzed` loads
from. A venv already built for the same lock is only re-checked. It needs read access to
`/usr/local/zed` (the HAL user is in group `zed`).

**2e. Import smoke and commit check, under the unit's environment,** with the commit's own env
file, the new venv, and the scratch worktree as working directory and `PYTHONPATH`. The check
also gets the unit's two defaults (`KRABBY_BENCH_TELEOP_URL=127.0.0.1`, an empty
`KRABBY_BENCH_CONTROL_CORE`) and then the local env file's lines if it exists, in the unit's order,
so it judges what the HAL would get; it reads the local file itself too (its keys and its sha256):

```bash
ssh bench-orin "cd /tmp/krabby-stage-$S && V=\$(readlink -f ~/krabby-hal/venvs/\$(sha256sum scripts/jetson/krabby-bench-hal/requirements.lock | cut -c1-12)) && \
  env -i HOME=\$HOME PATH=/usr/bin:/bin PYTHONUNBUFFERED=1 \$(grep -E '^[A-Z_]+=' scripts/jetson/krabby-bench-hal/bench-orin.env) PYTHONPATH=\$PWD \
    \$V/bin/python -u -c 'import runpy, sys; runpy.run_path(sys.argv[1], run_name=\"__main__\")' scripts/jetson/krabby-bench-hal/import_smoke.py && \
  env -i HOME=\$HOME PATH=/usr/bin:/bin KRABBY_BENCH_TELEOP_URL=127.0.0.1 KRABBY_BENCH_CONTROL_CORE= \$(grep -E '^[A-Z_]+=' scripts/jetson/krabby-bench-hal/bench-orin.env) \$(grep -sE '^[A-Z_]+=' /etc/krabby/krabby-bench-hal.local.env) PYTHONPATH=\$PWD \
    bash scripts/jetson/krabby-bench-hal/krabby-bench-hal-check \$V/bin/python"
```

Pass: `IMPORT SMOKE OK` (interfaces `('can0',)`, BRS `False`, every module from the worktree, no
torch) and `krabby-bench-hal-check: OK` with the commit. It opens no CAN socket and no camera.
Then remove the scratch worktree:

```bash
ssh bench-orin "git -C ~/krabby-hal/staging.git worktree remove --force /tmp/krabby-stage-$S"
```

## 3. Deploy (robot-affecting: Nick's yes, Nick at the robot)

Nick runs the `sudo` lines in his own terminal (`ssh -t bench-orin`); Claude never types a
password. The stop rule is the only passwordless `sudo`. That terminal is a new shell on the
Orin: set the commit there first, the same as on the desktop:

```bash
SHA=<full commit hash>; S=${SHA:0:12}
```

1. **Stop the HAL** through the stop rule:
   ```bash
   sudo -n systemctl stop krabby-bench-hal krabby-locomotion
   ```
2. **Check the commit out** in the HAL's checkout. First deploy only, create it:
   ```bash
   git clone --no-checkout ~/krabby-hal/staging.git ~/krabby-hal/krabby-research
   ```
   Every deploy, as one command, so a failed fetch or checkout can't leave the old commit in
   place unnoticed:
   ```bash
   [ ${#SHA} -eq 40 ] && cd ~/krabby-hal/krabby-research && \
     git fetch origin "refs/heads/staged/$S" && git checkout --detach "$SHA" && \
     [ "$(git rev-parse HEAD)" = "$SHA" ] && [ -z "$(git status --porcelain)" ] && \
     echo "CHECKED OUT $SHA, clean" || echo "DEPLOY STEP 2 FAILED: stop"
   ```
3. **Swap the venv** if 2d built a new one. The unit's commit check refuses to start on a venv
   that wasn't built from the checked-out commit's lock, so a missed swap fails the start, safely:
   ```bash
   ln -sfn "venvs/$(sha256sum ~/krabby-hal/krabby-research/scripts/jetson/krabby-bench-hal/requirements.lock | cut -c1-12)" ~/krabby-hal/venv
   ```
4. **Install the unit files** if any of them changed (first deploy: always). Compare first:
   ```bash
   cd ~/krabby-hal/krabby-research/scripts/jetson/krabby-bench-hal
   sha256sum krabby-bench-hal.service krabby-bench-portal.service bench-orin.env krabby-bench-can-up krabby-bench-hal-check
   sha256sum /etc/systemd/system/krabby-bench-hal.service /etc/systemd/system/krabby-bench-portal.service /etc/krabby/krabby-bench-hal.env /usr/local/sbin/krabby-bench-can-up /usr/local/sbin/krabby-bench-hal-check
   sudo bash install.sh        # installs, daemon-reload, enable; doesn't start
   ```
   `install.sh` runs from the clean checkout at the commit just checked out, and prints each
   installed file's hash beside the repo copy's. It installs and enables the portal unit too,
   and starts neither unit. It never touches `/etc/krabby/krabby-bench-hal.local.env`.
5. **Start:**
   ```bash
   sudo systemctl start krabby-bench-hal
   ```

## 4. Record (into the test's log)

```bash
ssh bench-orin '
  cd ~/krabby-hal/krabby-research
  echo "commit $(git rev-parse HEAD) ($(git symbolic-ref -q --short HEAD || echo detached)), porcelain lines: $(git status --porcelain | wc -l)"
  sha256sum scripts/jetson/krabby-bench-hal/{krabby-bench-hal.service,bench-orin.env,krabby-bench-can-up,krabby-bench-hal-check,requirements.lock} \
            /etc/systemd/system/krabby-bench-hal.service /etc/krabby/krabby-bench-hal.env \
            /usr/local/sbin/krabby-bench-can-up /usr/local/sbin/krabby-bench-hal-check
  echo "venv $(readlink -f ~/krabby-hal/venv); freeze sha256 $(~/krabby-hal/venv/bin/python -m pip freeze | sha256sum | cut -c1-64)"
  grep -E "#define ZED_SDK_(MAJOR|MINOR|PATCH)_VERSION" /usr/local/zed/include/sl/Camera.hpp
  ~/krabby-hal/venv/bin/python -m pip show pyzed | grep -E "^(Name|Version)"
  journalctl -u krabby-bench-hal -b -o short-iso --no-pager | head -n 80
'
```

The journal is volatile (lost at reboot). Copy it out before any reboot:

```bash
ssh bench-orin 'journalctl -u krabby-bench-hal -b -o short-iso --no-pager' > "journal-krabby-bench-hal-$(date +%Y%m%d-%H%M%S).txt"
```

## 5. Roll back (robot-affecting: Nick's yes)

Back to the pre-repo runtime in `~/v03merge` (its unit text is also in P0's `RESULTS.md`):

```bash
sudo -n systemctl stop krabby-bench-hal krabby-locomotion
sudo install -m 755 -o root -g root ~/v03merge/benchunit/krabby-bench-can-up /usr/local/sbin/krabby-bench-can-up
sudo install -m 644 -o root -g root ~/v03merge/benchunit/krabby-bench-hal.service /etc/systemd/system/krabby-bench-hal.service
sudo systemctl daemon-reload
sudo systemctl start krabby-bench-hal
```

To roll back to an earlier repo commit instead, deploy that commit by steps 2-4.

## 6. The local portal, the local env file and the control core (P2; for the robot session later)

This section is for the robot session that runs P2's bench gates, with Nick's yes at each
robot-affecting step. Nothing here is to be run until Nick says so. It follows a deploy (section 3)
of a commit that has the portal unit.

| Step | Robot-affecting? | Who |
|---|---|---|
| 6a. Write the local env file | **yes**: it can turn the control core on and change the CAN interfaces the HAL sends on | Nick, with sudo |
| 6b. Start the local portal | no: it serves a page and sends nothing on CAN | Nick, with sudo (`sudo systemctl start krabby-bench-portal`) |
| 6c. Open the page through the tunnel | no on its own. With the HAL running and the page connected it can command the robot: **yes** | Nick at the robot |
| 6d. Read the check's lines | no (read-only) | Claude or you |

**6a. The local file.** The robot session gives Nick the lines; Nick writes the file as root, 0644
(`krabby-bench-hal.local.env.example` in this folder explains each line). The gates' values:

```bash
sudo install -m 644 -o root -g root /dev/stdin /etc/krabby/krabby-bench-hal.local.env <<'EOF'
KRABBY_BENCH_CONTROL_CORE=--control-core
KRABBY_BENCH_TELEOP_URL=ws://127.0.0.1:9100/ws/robot
KRABBY_RUN_LOG_DIR=/home/nicks-bench-orin/krabby-hal/run-logs
KRABBY_CONTROL_SOCKET=/run/krabby-bench-hal/control.sock
KRABBY_ALLOWED_ROUTINES=zero_hold
KRABBY_CAN_INTERFACES=can0
EOF
```

At the gates' setup step, once Nick has wired the second board, `KRABBY_CAN_INTERFACES=can0,can1`
(the committed `bench-orin.env` stays `can0`). The check refuses any key but the seven named
settings: P3a adds `KRABBY_CALIBRATION_FILE=/var/lib/krabby-bench-hal/calibration.json`, which
P2's gates don't need (they drive nothing). With the control core on, teleop and routines send
zero to every joint that file doesn't list. The duty caps (sticks 0.3, routines 1.0) stay in the
unit. Deleting the file puts the HAL back as P1 left it.

**6b and 6c. The page.** On the desktop, forward the port and open the local page (loopback only,
never the fleet page):

```bash
ssh -L 9100:127.0.0.1:9100 bench-orin      # leave it open; then http://localhost:9100
```

Starting the HAL or opening the page with the HAL running is robot-affecting (Nick's yes, Nick at
the robot). The page's STOP button and Esc always work while the control channel is open; the
stop rule on the Orin (`sudo -n systemctl stop krabby-bench-hal krabby-locomotion`) is still the
way to stop the HAL.

**6d. What the check logs** (`journalctl -u krabby-bench-hal -b`, and `-u krabby-bench-portal`),
before its git checks:

```
krabby-bench-hal-check: local env /etc/krabby/krabby-bench-hal.local.env present, sha256 <64 hex>   (or: absent (the HAL runs as P1 left it))
krabby-bench-hal-check: setting KRABBY_BENCH_CONTROL_CORE=--control-core
krabby-bench-hal-check: setting KRABBY_BENCH_TELEOP_URL=ws://127.0.0.1:9100/ws/robot
krabby-bench-hal-check: setting KRABBY_RUN_LOG_DIR=/home/nicks-bench-orin/krabby-hal/run-logs
krabby-bench-hal-check: setting KRABBY_CONTROL_SOCKET=/run/krabby-bench-hal/control.sock
krabby-bench-hal-check: setting KRABBY_ALLOWED_ROUTINES=zero_hold
krabby-bench-hal-check: setting KRABBY_CAN_INTERFACES=can0
```

Put them, and the file's sha256, into the test's log with the commit. A `REFUSED:` line names the
key or line at fault: the HAL doesn't start, and `Restart=always` retries every 5 s.

## 7. The robot's Orin (`robot-orin`, krabigail; P1r)

The robot's Orin (`krabigail@192.168.1.193`, hostname `krabigail-desktop`, fleet name `nick-orin`)
runs the same unit, check, lock and venv recipe as the bench Orin. Sections 1 to 5 apply there
with these differences:

- **Host and user:** `ssh robot-orin` for `ssh bench-orin`, and `/home/krabigail/` for
  `/home/nicks-bench-orin/`. The layout under `~/krabby-hal/` is the bench's.
- **Install:** `sudo bash install.sh robot-orin` (3.4). It renders the two unit files with
  `User=krabigail` and `/home/krabigail/` (nothing else changes), installs `robot-orin.env` as
  `/etc/krabby/krabby-bench-hal.env`, and enables both units; it starts neither. It prints each
  installed unit's sha256 beside the rendered copy's and the repo copy's.
- **Hash compares (3.4, 4):** the installed unit files are the rendered ones, so they never match
  the repo copies' sha256. Compare them against `install.sh`'s own table, which prints the rendered
  copy's hash, or render by hand:
  `for u in krabby-bench-hal.service krabby-bench-portal.service; do sed -e 's#^User=nicks-bench-orin$#User=krabigail#' -e 's#/home/nicks-bench-orin/#/home/krabigail/#g' "$u" | sha256sum; done`
  (both unit files are rendered).
- **Rollback:** 7e replaces section 5 (there is no `~/v03merge` here). No commit before P1r's can
  be deployed here: its `install.sh` ignores the Orin's name and installs the bench's user and env
  file (the start then fails, safely, as there's no such user).
- **Env file:** `robot-orin.env`, wherever sections 2 to 4 say `bench-orin.env` (2e's smoke and
  check, 3.4's compare, 4's record). It sets `can0`, BRS off, `PYTHONPATH` in krabigail's checkout,
  and `KRABBY_BENCH_TELEOP_URL=ws://127.0.0.1:9100/ws/robot`.
- **The local portal, never the fleet shim** (P1r decision 10). The committed env file points the
  HAL at the local portal (`krabby-bench-portal`, `127.0.0.1:9100`), so no `nick-orin` fleet page
  can drive this robot's buses. The robot's cameras show only on the local page, through
  `ssh -L 9100:127.0.0.1:9100 robot-orin`. A `nick-orin` fleet page opened while the HAL is up
  makes the agent try to start `krabby-locomotion`; that start job stops `krabby-bench-hal`
  (`Conflicts=`) even though the hold then skips the start. That fails safe. Teammates stay off
  `nick-orin` during robot sittings.
- **No local env file here for P1r.** If one is ever written on this Orin, it must not name
  `KRABBY_BENCH_TELEOP_URL`: it is read after the committed file, so it would win.
- **The hold:** `krabby-locomotion` (the pre-v0.3 fleet container, `Requires=docker.service`) is
  disabled and held by the bench's drop-in. Docker runs here, so a viewer's start attempt reaches
  the hold and is skipped (7d); its image stays on disk for the rollback (7e).
- **Stop:** `sudo -n systemctl stop krabby-bench-hal krabby-locomotion`, as on the bench, and since
  B1 the only passwordless line here. Sitting A kept the old one-unit line, `… stop krabby-locomotion`;
  it was removed at B1 (Nick, 2026-12-17, "Remove it at B1"; 7c). From B2 that command alone would
  return 0 and leave `krabby-bench-hal` running, a silent non-stop for a session holding the old
  `CLAUDE.md` text. Without the line, sudo refuses it, and the robot rules say to tell Nick at once.
- **Board USB:** none, ever, on this Orin: a USB `ARM` takes drive from CAN, and the old image's
  Mega path opens `/dev/ttyACM0`. The STM boards enumerate as `0483:5740`. The three ToF sensors
  are FTDI `0403:6010` (`/dev/ttyUSB*`, `/dev/krabby-tof-*`); those are expected.

### 7a. Sitting A, as run (2026-12-17; one-time, done)

The log is `~/krabby/plans/orin-stand-net/P1r-robot-runtime/sitting-A-20261217.md`.

**A1 staging** (the robot session; only `/tmp`):

```bash
timeout 40 ssh -o BatchMode=yes robot-orin 'umask 022
printf "krabigail ALL=(root) NOPASSWD: /usr/bin/systemctl stop krabby-locomotion\nkrabigail ALL=(root) NOPASSWD: /usr/bin/systemctl stop krabby-bench-hal krabby-locomotion\n" > /tmp/krabby-stop
printf "[Unit]\nConditionPathExists=/etc/krabby/locomotion-allowed\n" > /tmp/10-bench-hold.conf
ls -la /tmp/krabby-stop /tmp/10-bench-hold.conf; sha256sum /tmp/krabby-stop /tmp/10-bench-hold.conf; cat /tmp/krabby-stop'
```

`/tmp/krabby-stop` is 163 B, sha256 `595d18c52219876d4cdb592b3328373dfbc283767a679ffa360633ae2285b0ea`:
both lines, so the old one-unit line stayed until B1 (P0's bench command wrote one line; this file kept two).
`/tmp/10-bench-hold.conf` is 58 B, sha256 `f6b14a9b7bc5ab5d0d995625192c22cb2328e46637b6db1e635cfd584355e14a`,
identical to the bench's installed drop-in.

**A1 stop rule and hold** (Nick, robot-affecting):

```bash
ssh -t robot-orin 'set -e; printf "%s  %s\n" 595d18c52219876d4cdb592b3328373dfbc283767a679ffa360633ae2285b0ea /tmp/krabby-stop f6b14a9b7bc5ab5d0d995625192c22cb2328e46637b6db1e635cfd584355e14a /tmp/10-bench-hold.conf | sha256sum -c; sudo visudo -cf /tmp/krabby-stop; sudo install -o root -g root -m 0440 /tmp/krabby-stop /etc/sudoers.d/krabby-stop; sudo visudo -c; sudo install -d -o root -g root -m 0755 /etc/systemd/system/krabby-locomotion.service.d; sudo install -o root -g root -m 0644 /tmp/10-bench-hold.conf /etc/systemd/system/krabby-locomotion.service.d/10-bench-hold.conf; sudo systemctl daemon-reload; echo A1 done'
```

Pass (seen 14:29): `sudo -n -l` lists both `(root) NOPASSWD: /usr/bin/systemctl stop krabby-locomotion`
and `(root) NOPASSWD: /usr/bin/systemctl stop krabby-bench-hal krabby-locomotion`; the file is
163 B, root 0440; `DropInPaths` names the hold; no allow file. (The one-unit line was removed later,
at B1: 7c.)

**A2 retire the container** (Nick, robot-affecting):

```bash
ssh -t robot-orin 'set -e; systemctl show -p DropInPaths krabby-locomotion | grep -q 10-bench-hold.conf; sudo -n systemctl stop krabby-locomotion; sudo systemctl disable krabby-locomotion; echo A2 done'
```

(Since B1, sudo refuses that one-unit stop; a redo of A2 uses `sudo -n systemctl stop krabby-bench-hal krabby-locomotion`.)

Pass (seen 14:31): inactive, disabled, the hold still loaded, `docker ps -a` empty, no HAL process.

**A3 the hold probe:** 7d's procedure, with no HAL, CAN down and no board, so its `0x100` check
didn't apply. Pass at 14:34-14:37, on the journal's skip line, 9 ms after the page's `hello`.

**A4 the ZED SDK on the host:** "One-time: the ZED SDK on the host" below. Here the SDK file was
copied from the bench's G0b folder (same sha256), unpacked by hand, and the bench's trimmed
`99-slabs.rules` used. Nick's install, from the unpacked folder:

```bash
ssh -t robot-orin 'set -e; cd ~/g0-scratch/a4/sdk-extracted; printf "%s  %s\n" c3ca53d7ecf5578d5a430f80bcdea9c2f59b3272114abe0f69a67b67d5e5d8e5 99-slabs.rules c55f60fb2c557cb93385352271cfd89ba7c5b2281b56cd55716ad0612295f226 linux_install_release.sh | sha256sum -c; ./linux_install_release.sh --runtime_only --skip_python --skip_cuda --skip_drivers; echo A4 install done'
```

### 7b. Preflight on the robot's Orin (read-only; before every robot-affecting step)

Section 1's preflight with `robot-orin`, plus:

```bash
ssh robot-orin '
  echo "== ntp";        timedatectl show -p NTPSynchronized --value
  echo "== hold";       systemctl show krabby-locomotion -p DropInPaths -p ActiveState -p UnitFileState -p NeedDaemonReload
                        test -e /etc/krabby/locomotion-allowed && echo "ALLOW FILE PRESENT: stop" || echo "no allow file (held)"
  echo "== container";  docker ps -a --filter "name=^krabby\$" --format "{{.Names}} {{.Status}}"; echo "(end of list)"
  echo "== stop rule";  sudo -n -l | grep -F "/usr/bin/systemctl stop krabby"
                        echo "one-unit lines: $(sudo -n -l | grep -cF "systemctl stop krabby-locomotion")"
  echo "== board usb";  ls /dev/ttyACM* 2>/dev/null || echo "no ttyACM"; lsusb -d 0483:5740 || echo "no STM board on USB"
  echo "== units";      systemctl is-active krabby-bench-hal krabby-bench-portal krabby-agent krabby-locomotion
                        systemctl is-enabled krabby-bench-hal krabby-bench-portal krabby-locomotion
  echo "== can";        ip -br link show can0; ip -br link show can1
  echo "== local env";  ls -la /etc/krabby/krabby-bench-hal.local.env 2>/dev/null || echo "no local env file"
'
```

Stop and tell Nick unless:
- `NTPSynchronized` is `yes` (robot steps wait for it; stamps in a boot's first minute carry the old date);
- `DropInPaths` names `krabby-locomotion.service.d/10-bench-hold.conf`, and there's no allow file;
- `krabby-locomotion` is `inactive` and `disabled`;
- the container list is empty (no `krabby` container, running or exited);
- the stop rule: **before B1**, both `… stop krabby-locomotion` and `… stop krabby-bench-hal krabby-locomotion`
  (`one-unit lines: 1`); **from B1 on**, exactly the widened line and `one-unit lines: 0`. A one-unit
  line after B1 is a stop;
- there's no `/dev/ttyACM*` and no `0483:5740` device;
- `can1` is DOWN (P1r runs `can0` only);
- there's no local env file (7, "No local env file").

`systemctl show` may print `ConditionTimestampMonotonic=0` and no `InactiveEnterTimestamp` for
`krabby-locomotion`: systemd garbage-collects the inactive, disabled unit and loads it fresh for each
query. That is expected.

### 7c. Before the HAL's first start here (B2)

**At B1, the stop rule loses its one-unit line** (Nick, 2026-12-17, "Remove it at B1";
robot-affecting: Nick types the `sudo`). It lands in the same step as his `CLAUDE.md` edit, after
3.4's `install.sh robot-orin` and before B2, while no HAL runs here. After the install, because the
widened command names `krabby-bench-hal`: before that unit is installed, `systemctl stop` prints
"Unit krabby-bench-hal.service not loaded" and exits 5 (it still stops `krabby-locomotion`), so the
only passwordless stop would report an error. For the same reason, section 3 step 1's stop on this
Orin's first deploy prints that line and exits 5: expected, not a failed stop. As A1 did: the robot session stages the file in `/tmp`, and Nick checks
its hash, syntax-checks it, installs it and checks the whole sudoers tree again.

```bash
timeout 40 ssh -o BatchMode=yes robot-orin 'umask 022
printf "krabigail ALL=(root) NOPASSWD: /usr/bin/systemctl stop krabby-bench-hal krabby-locomotion\n" > /tmp/krabby-stop
ls -la /tmp/krabby-stop; sha256sum /tmp/krabby-stop; cat /tmp/krabby-stop'
```

Expect 90 B, sha256 `d65eec243d5ced98772323c9c6f49a5c8b9dd91e2715a1a10bbe804d59cbc1c5`. Then Nick:

```bash
ssh -t robot-orin 'set -e; printf "%s  %s\n" d65eec243d5ced98772323c9c6f49a5c8b9dd91e2715a1a10bbe804d59cbc1c5 /tmp/krabby-stop | sha256sum -c; sudo visudo -cf /tmp/krabby-stop; sudo install -o root -g root -m 0440 /tmp/krabby-stop /etc/sudoers.d/krabby-stop; sudo visudo -c; echo B1 stop rule done'
```

Pass: `sudo -n -l` lists `(root) NOPASSWD: /usr/bin/systemctl stop krabby-bench-hal krabby-locomotion`
and no one-unit line (7b's `one-unit lines: 0`); `/etc/sudoers.d/krabby-stop` is 90 B, root 0440.
If the hash check or `visudo -cf` fails, `set -e` stops before the install and the old file stays.
If `B1 stop rule done` doesn't print for any other reason (the install or the final `visudo -c`),
run 7b's stop-rule lines before anything else: no widened line listed means no passwordless stop
here, and nothing starts until Nick has fixed it.

**Then `CLAUDE.md`.** On the desktop, `CLAUDE.md`'s stop command for this Orin must name `krabby-bench-hal` (Nick's
edit, at B1). Until it does, a session reading it would run the one-unit command, which sudo
refuses since the step above; the HAL would keep running until Nick is told. The whole file is checked, since the stop command appears both in "The rules" and
in the robot's section: no one-unit stop command may be left anywhere, and the widened one must be
there (the widened string doesn't contain the one-unit string):

```bash
grep -nF 'systemctl stop krabby-locomotion' ~/krabby/CLAUDE.md && echo "a one-unit stop command is still there: stop"
grep -qF 'sudo -n systemctl stop krabby-bench-hal krabby-locomotion' ~/krabby/CLAUDE.md || echo "no widened stop command: stop"
```

Pass: neither line prints `stop`. A line that quotes the old one-unit sudoers rule in full also
trips the first check (a false stop, which is safe): word it without the full command.

Then, with 7b passing, the start is the bench's (3.5), local portal first:

```bash
sudo systemctl start krabby-bench-portal   # the page only; sends nothing
sudo systemctl start krabby-bench-hal      # robot-affecting: Nick's yes, Nick at the robot
```

That the HAL reached the local portal and not the fleet shim (G2), read-only:

```bash
ssh robot-orin '
  journalctl -u krabby-bench-hal -b -o short-iso --no-pager | grep -E "setting KRABBY_BENCH_TELEOP_URL|commit .* clean|krabby-bench-can-up|OK$"
  ss -tnpH state established "( dport = :9100 or dport = :9000 )"
'
```

Pass: `setting KRABBY_BENCH_TELEOP_URL=ws://127.0.0.1:9100/ws/robot`, and the HAL's python holds a
connection to `127.0.0.1:9100` and none to `:9000` (the shim).

### 7d. G3: the stop test, then the hold probe (robot-affecting: Nick's yes, Nick at the robot)

**The stop test** is P1's G3 on the local page (P1r's plan, G3): the page at `localhost:9100`
through the tunnel, override on and no leg selected, so the stream is all zero; a listen-only
`candump -t a can0`; the stop command, timed, in one SSH call. Pass: frames in the second before the
stop; the stream ends between -0.1 s and +1.0 s; at most one more `0x100`, the closing zero; two
minutes later both units inactive and no HAL process.

Before the stop test starts, the robot session follows the journals into a file, and keeps it
running through the hold probe. Any `krabby-locomotion` line around the stop is recorded (the local
page doesn't reach the agent, so none is expected):

```bash
ssh robot-orin 'timeout 2400 journalctl -f -o short-monotonic --no-hostname -u krabby-agent -u krabby-locomotion -u krabby-bench-hal' > hold-journal.txt & echo "JOURNAL_PID=$!"
```

Each background job here prints its local PID: record it in the test log. The robot session's
commands run in separate shells, so `jobs` can't find these later; check and stop them by PID
(`kill -0 <pid>`, `kill <pid>`), never by `pkill -f 'ssh robot-orin'`, which would also end Nick's
terminal and the page's tunnel.

**The hold probe** runs next, with the HAL still stopped and `can0` still up. **It is judged on
systemd's journal skip line** (Nick, 2026-12-17, "Yes, same as A3"): systemd garbage-collects the
inactive, disabled unit as soon as a skipped start job ends, so `ConditionTimestampMonotonic` and
`systemctl status`'s Condition line can't be relied on. They are recorded only if caught.

1. **Watch** (the robot session, every process time-limited; the journal follow from the stop test
   is still running). A listen-only capture of `can0` into a file, for the whole probe:
   ```bash
   ssh robot-orin 'echo "CAPTURE-START uptime $(cut -d" " -f1 /proc/uptime)"; timeout 900 candump -t a can0; echo "CAPTURE-END rc=$? uptime $(cut -d" " -f1 /proc/uptime)"' > hold-can.txt & echo "CAN_PID=$!"
   ```
   And A3's watcher, which records both units, the container and HAL processes every 0.5 s, and
   stops by the stop rule if anything starts (stopping is always allowed):
   ```bash
   ssh robot-orin 'end=$((SECONDS+900)); while [ $SECONDS -lt $end ]; do
     s=$(systemctl show krabby-locomotion -p ActiveState -p ConditionResult -p ConditionTimestampMonotonic | tr "\n" " ")
     b=$(systemctl is-active krabby-bench-hal)
     c=$(docker ps -aq --filter "name=^krabby\$" | wc -l); h=$(pgrep -fc "[k]rabby run|[h]al.server.jetson.main")
     printf "%s %s bench-hal=%s ctr=%s hal=%s\n" "$(cut -d" " -f1 /proc/uptime)" "$s" "$b" "$c" "$h"
     case "$s" in *ActiveState=inactive*) ;; *) sudo -n systemctl stop krabby-bench-hal krabby-locomotion; echo "STARTED: stopped";; esac
     if [ "$b" != inactive ] || [ "$c" != 0 ] || [ "$h" != 0 ]; then sudo -n systemctl stop krabby-bench-hal krabby-locomotion; echo "HAL OR CONTAINER: stopped"; fi
     sleep 0.5; done' > hold-poll.txt & echo "POLL_PID=$!"
   ```
   While the watcher runs, no other command on the Orin may contain `hal.server.jetson.main` or
   `krabby run` (no `pgrep -af …` or `ps | grep …` for them): its `pgrep -f` counts any such command
   line as a HAL process and stops the HAL. That is a false stop, never a false pass.
2. **Quiet first.** Nick closes the page. The robot session waits until the agent's journal has shown
   no new `type=hello` or `type=offer` for at least 60 s, and the journal no `krabby-locomotion` line
   in that time. Pings aren't logged, so this rests on the page being closed; the wait also clears
   the agent's 60 s start limit.
3. **Baseline** (recorded, not judged): `systemctl show krabby-locomotion -p ConditionResult -p ConditionTimestampMonotonic`.
4. **Nick opens the `nick-orin` fleet page.**
5. **Pass**, all of:
   - within a few seconds of the agent's `type=hello` line, the journal shows
     `Condition check resulted in Krabby locomotion stack being skipped.` Confirm its fields:
     ```bash
     ssh robot-orin 'journalctl -b UNIT=krabby-locomotion.service JOB_TYPE=start -o json --output-fields=MESSAGE,PRIORITY,JOB_TYPE,JOB_RESULT --no-pager | tail -n 5'
     ```
     `PRIORITY` `6`, `JOB_TYPE` `start`, `JOB_RESULT` `done`; `__MONOTONIC_TIMESTAMP` just after the hello's;
   - for two minutes after the hello, in `hold-poll.txt`: `ActiveState=inactive`, `bench-hal=inactive`,
     `ctr=0` and `hal=0` on every line, and no `stopped` line;
   - no `0x100` on `can0` in that time. `candump -t a` puts the stamp first, so the ID is field 3:
     ```bash
     awk '$3 ~ /^(100|00000100)$/' hold-can.txt | head
     ```
     prints nothing;
   - **both captures covered the whole window.** A capture that ended early shows no `0x100` and no
     start, however many lines it has, so this is a pass condition, not a note. At or after the
     hello + 120 s, with `H` the hello's monotonic stamp from `hold-journal.txt` (the journal's
     monotonic clock and `/proc/uptime` agree on the Orin, which doesn't suspend):
     ```bash
     H=...; CAN_PID=...; POLL_PID=...   # fill in: the hello's monotonic stamp, and the PIDs step 1 printed
     kill -0 "$CAN_PID" && kill -0 "$POLL_PID" && echo "both captures still running" || echo "A CAPTURE ENDED: re-run the probe"
     grep -h "CAPTURE-" hold-can.txt
     awk -v h="$H" '$1 ~ /^[0-9.]+$/ {if (f == "") f = $1; l = $1}
       END {print "poll", f, "to", l; print ((f != "" && f <= h && l >= h + 120) ? "poll covers hello..hello+120" : "POLL SHORT: re-run the probe")}' hold-poll.txt
     ```
     Pass: both still running; `CAPTURE-START` at or before `H`, and no `CAPTURE-END` line; the poll
     covers `H` to `H` + 120. Otherwise the probe is **re-run** (the HAL still stopped),
     never passed: a short capture proves nothing either way. Re-run from step 1, so the captures restart;
   - record `ConditionTimestampMonotonic` moving and the Condition line in `systemctl status` if caught.
     Not caught is not a fail.
6. **No skip line:** the hold isn't proven. The robot session stops, brings Nick the journals, and the
   HAL stays down until he decides. **The container or the HAL starts:** Nick closes the page first,
   then the stop command runs (the watcher does it at once), and the same.
7. Nick closes the page. Stop the three background jobs by PID (`kill "$CAN_PID" "$POLL_PID" "$JOURNAL_PID"`;
   the watcher would stop the HAL). After a pass, the HAL is started again on Nick's yes, before G5
   (the reboot).

### 7e. Roll back the robot's Orin (robot-affecting: Nick's yes, Nick at the robot)

Back to the pre-P1r state: the fleet container as the HAL. Nick runs it in `ssh -t robot-orin`, in
this order, so `can0` is down and no board is on USB before the hold comes off:

```bash
sudo -n systemctl stop krabby-bench-hal krabby-locomotion
sudo systemctl stop krabby-bench-portal
sudo systemctl disable krabby-bench-hal krabby-bench-portal
sudo ip link set can0 down
ip -br link show can0; ip -br link show can1                 # both DOWN
ls /dev/ttyACM* 2>/dev/null && echo "BOARD ON USB: stop" ; lsusb -d 0483:5740 && echo "STM BOARD ON USB: stop"
```

Go on only if both links show DOWN and neither `stop` line printed. Then, as a second paste:

```bash
sudo rm /etc/systemd/system/krabby-locomotion.service.d/10-bench-hold.conf
sudo rmdir /etc/systemd/system/krabby-locomotion.service.d
sudo systemctl daemon-reload
sudo systemctl enable krabby-locomotion                      # starts at the next boot, or at the next nick-orin viewer
```

- **Keep this Orin free of board USB** while the old image can run: its Mega path opens
  `/dev/ttyACM0`, and its `--stm` CAN path (29-bit IDs, BRS on, no duty cap) is off only because
  `locomotion.json` has no `stm` key. Leave `can0` and `can1` down.
- Starting `krabby-locomotion` now is its own yes. Without the hold, the agent starts it at the next
  `nick-orin` viewer ping, so opening that page is a start.
- **Nick reverts the `CLAUDE.md` edit, except the stop command.** The robot section's HAL, hold,
  local-portal and board bullets go back as they were before B1, including "a stop doesn't hold
  while a fleet viewer is connected" (true again once the hold is off). The stop command stays the
  widened one. Since B1 the sudoers file holds only
  `… stop krabby-bench-hal krabby-locomotion`, which also stops `krabby-locomotion` when the
  container is the HAL again, so the one-unit line doesn't come back. A revert to the old one-unit
  stop command would be refused by sudo here.
- Left in place: the sudoers file (the widened line only), the unit files (disabled; keep them, since
  the stop command names `krabby-bench-hal` and exits 5 without its unit file), `/etc/krabby/krabby-bench-hal.env`,
  `~/krabby-hal/`, and the ZED SDK on the host.

To roll back to an earlier repo commit instead, deploy that commit by sections 2 to 4 with 7's differences.

## One-time: the ZED SDK on the host

Done on the bench Orin on 2026-12-14 (P1's G0b). For another Orin with the same image:

- **SDK:** `ZED_SDK_Tegra_L4T36.4_v5.1.2.zstd.run` from `https://download.stereolabs.com/zedsdk/5.1/l4t36.4/jetsons`
  (sha256 `15c3924c0ff8b0ef387bd82e5deee74c55f739103019b82be18633d527c6b18f`), unpacked by hand into an empty folder.
- **Install,** after an `apt-get -s` dry run of its apt line shows no `nvidia-l4t-*`, kernel or JetPack change:
  `./linux_install_release.sh --runtime_only --skip_python --skip_cuda --skip_drivers`. Never MAXN.
- **udev:** trim `99-slabs.rules` to the ZED lines (vendor `2b03`, and the `0424:2512` hub's autosuspend lines).
- **Groups:** the HAL user goes in `zed` and `video`; the HAL needs a restart to pick them up.
- **First open** downloads the camera's calibration and optimizes the NEURAL depth model (about 9 minutes),
  cached under `/usr/local/zed/resources/` for the HAL's user. Do it once outside the HAL, so the HAL's
  start isn't a 9-minute wait. At VGA the SDK falls back from NEURAL PLUS to NEURAL.
- `pyzed` comes from `requirements.lock`, into the HAL venv only.
