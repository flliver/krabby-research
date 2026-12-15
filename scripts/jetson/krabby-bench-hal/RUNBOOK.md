# Deploy runbook: a pushed commit onto the bench Orin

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
file, the new venv, and the scratch worktree as working directory and `PYTHONPATH`:

```bash
ssh bench-orin "cd /tmp/krabby-stage-$S && V=\$(readlink -f ~/krabby-hal/venvs/\$(sha256sum scripts/jetson/krabby-bench-hal/requirements.lock | cut -c1-12)) && \
  env -i HOME=\$HOME PATH=/usr/bin:/bin PYTHONUNBUFFERED=1 \$(grep -E '^[A-Z_]+=' scripts/jetson/krabby-bench-hal/bench-orin.env) PYTHONPATH=\$PWD \
    \$V/bin/python -u -c 'import runpy, sys; runpy.run_path(sys.argv[1], run_name=\"__main__\")' scripts/jetson/krabby-bench-hal/import_smoke.py && \
  env -i HOME=\$HOME PATH=/usr/bin:/bin \$(grep -E '^[A-Z_]+=' scripts/jetson/krabby-bench-hal/bench-orin.env) PYTHONPATH=\$PWD \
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
   sha256sum krabby-bench-hal.service bench-orin.env krabby-bench-can-up krabby-bench-hal-check
   sha256sum /etc/systemd/system/krabby-bench-hal.service /etc/krabby/krabby-bench-hal.env /usr/local/sbin/krabby-bench-can-up /usr/local/sbin/krabby-bench-hal-check
   sudo bash install.sh        # installs, daemon-reload, enable; doesn't start
   ```
   `install.sh` runs from the clean checkout at the commit just checked out, and prints each
   installed file's hash beside the repo copy's.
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
