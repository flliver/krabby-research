# krabby-bench-hal: the bench Orin's HAL, from a named commit

The runtime the bench Orin (`nicks-bench-orin`, `bench-orin`) runs for portal teleop of the
v0.3 STM boards over CAN, with the ZED 2i on USB. It replaces the hand-patched `~/v03merge`
copy: the Orin runs a clean checkout of a pushed commit, and the unit refuses to start on
anything else.

**Not to be confused with** `bench/systemd/krabby-bench.*` or `krabby-bench install` (the
bench harness package), or the fleet's `krabby-locomotion` container. Nothing on `main`
installs, enables or starts this unit: no CI job, no `krabby install`/`enroll`, no watchdog.
It reaches an Orin only through [RUNBOOK.md](RUNBOOK.md)'s deploy step, which a person runs
with sudo. Every deploy, start, stop test and drive is robot-affecting and follows the robot
rules in `~/krabby/CLAUDE.md`.

## Files

| File | Installed as | What it is |
|---|---|---|
| `krabby-bench-hal.service` | `/etc/systemd/system/krabby-bench-hal.service` | The unit. Runs `python -m hal.server.jetson.main --control-source portal --teleop-ip 127.0.0.1 --stm --stm-max-duty 0.3` from the checkout, as `nicks-bench-orin`. Keeps the pre-repo unit's name, `Restart=always`, `RestartSec=5`, `Conflicts=krabby-locomotion.service`, and default stop settings |
| `bench-orin.env` | `/etc/krabby/krabby-bench-hal.env` | `KRABBY_CAN_INTERFACES=can0`, `KRABBY_CAN_BRS=0`, `PYTHONPATH` = the checkout |
| `krabby-bench-can-up` | `/usr/local/sbin/krabby-bench-can-up` | Root `ExecStartPre=+`: brings up each interface in `KRABBY_CAN_INTERFACES` at 1M/5M FD |
| `krabby-bench-hal-check` | `/usr/local/sbin/krabby-bench-hal-check` | `ExecStartPre`, as the HAL user: refuses a dirty tree, a non-checkout, or a venv not built from the commit's lock; logs the commit, the env, the venv and where the packages resolve |
| `install.sh` | run with sudo | Installs the four files above root-owned, `daemon-reload`, `enable`; doesn't start |
| `requirements.lock` | — | The HAL venv, exactly: the pre-repo venv's freeze, the crypto pins, `pyzed` by URL and sha256 |
| `build-venv.sh` | run as the HAL user | Builds `~/krabby-hal/venvs/<lock sha12>` from the lock, checks its freeze and runs `pip check` |
| `import_smoke.py` | run at staging | Imports the portal path, the `--stm` path (with its DBC) and `pyzed` under the unit's environment, in a scratch worktree; opens no CAN socket or camera |
| `RUNBOOK.md` | — | How a pushed commit gets onto the bench Orin: preflight, stage, deploy, record, roll back |

The root-run scripts are installed root-owned and never run from the checkout, which the HAL's
user can write.

## Layout on the bench Orin

```
/home/nicks-bench-orin/krabby-hal/
  staging.git/          bare repository the desktop pushes to; nothing runs from it
  krabby-research/      the HAL's checkout: a detached, clean commit fetched from staging.git
  venvs/<lock sha12>/   one venv per lock, built by build-venv.sh
  venv -> venvs/<sha12> the venv the unit runs, swapped at a deploy
```

`~/v03merge` and `~/v03venv` (the pre-repo runtime) stay as the rollback until P1 closes.

## What the HAL logs that a test reads

- `krabby-bench-hal-check: commit <sha> (detached) clean, …`, then the env, the venv and the lock it was
  built for, and each package's path.
- `krabby-bench-can-up: can0 state UP state ERROR-ACTIVE bitrate 1000000 dbitrate 5000000` (the first
  `state` is the link's, the second the CAN controller's).
- `Starting production loop at 100.0 Hz`.
- `base IMU: source=zed quat_xyzw=(…) ang_vel_b=(…) rad/s` once a second while the primary ZED's IMU
  feeds the base state. Other labels, for G2 and G5:
  - `source=waiting`: the ZED IMU is enabled but hasn't delivered its first sample. That is normal only
    in the first 5 s after the HAL's loop starts (the sample is empty until the camera's first grab).
  - `source=placeholder`: the base state is the zero placeholder. Either there is no ZED IMU, or it gave
    no sample within those 5 s, or it stopped delivering after it had. After the camera opens, any
    `placeholder` line is a fault.
- At every stop, six `(Argus) Error EndOfFile …` lines from the ZED SDK after the camera closes: harmless.

If the commit check refuses, the unit fails its start and `Restart=always` retries every 5 s, each
time refusing again; nothing is sent on CAN. Anything the HAL writes into the checkout that git
doesn't ignore would make the next start refuse too.

**Known limit (accepted by Nick, 2026-12-14).** The commit check catches changes to tracked files,
untracked files, and a folder that isn't a checkout: that covers accidental hand edits and unnamed
code. It can't see deliberate bypasses, such as an ignored `.so` placed beside a `.py` (Python loads
the `.so`) or an edit hidden with `git update-index --assume-unchanged`. It relies on everyone with
access to the Orin following the robot rules in `~/krabby/CLAUDE.md`.
