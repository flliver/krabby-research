#!/usr/bin/env python3
"""Generate ``sh_runner_obs_parity.npz``: rows built by the stand-net ROBOT RUNNER's own ``ObsBuilder`` at f8699f9f.

Run ONCE (2026-11-30) from a read-only extraction of the runner, never at test time::

    git archive f8699f9f parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr \
        | tar -x -C <scratch>
    python -I gen_sh_runner_obs_parity.py --runner <scratch>/parkour/.../runner --out sh_runner_obs_parity.npz

Scenario: 3 envs x 13 global steps; every env's episode starts at step 0, env 1 restarts at step 7 and env 2 at step 3
(the runner's ``reset_net`` = ``ObsBuilder.reset``), so the 5-step heights refresh falls on different global steps per
env; ``h_prev`` (the limiter state before the step) ramps and crosses the +1 heights clip; hip / knee angles, the IMU
and the executed stand action are seeded random. The kin is an identity stand-in (``joint_obs`` returns the angles it
is given: the angle columns are pass-through for D4). Built twice: ``imu_mode`` zeros (the runner passes ``imu=None``)
and live (an ``ImuSample``), with the runner's default ``Pins`` (= runner_settings.json's joint_vel / cams / delay /
tile flags).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

N_ENV, T = 3, 13
RESETS = {1: (7,), 2: (3,)}       # env -> global steps where its episode restarts (all start at 0)


class IdentityKin:
    def joint_obs(self, hips, knees):
        return [float(x) for x in hips], [float(x) for x in knees]


def build(obs_mod, imu_live: bool, rng_seed: int = 20261130):
    rng = np.random.default_rng(rng_seed)
    builders = [obs_mod.ObsBuilder(IdentityKin(), obs_mod.Pins(), period_s=0.02) for _ in range(N_ENV)]
    rows = np.zeros((T, N_ENV, 1149), dtype=np.float32)
    h_prev = np.zeros((T, N_ENV), dtype=np.float64)
    start = np.zeros((T, N_ENV), dtype=bool)
    hips = rng.uniform(-0.6, 0.6, size=(T, N_ENV, 6))
    knees = rng.uniform(-0.6, 0.6, size=(T, N_ENV, 6))
    gyro = rng.uniform(-0.5, 0.5, size=(T, N_ENV, 3))
    rp = rng.uniform(-0.2, 0.2, size=(T, N_ENV, 2))
    acts = rng.uniform(-1.5, 1.5, size=(T, N_ENV, 18)).astype(np.float32)
    for e in range(N_ENV):
        base = 0.72 + 0.05 * e
        for t in range(T):
            if t == 0 or t in RESETS.get(e, ()):
                builders[e].reset()
                start[t, e] = True
            h_prev[t, e] = base + 0.06 * t + rng.uniform(-0.002, 0.002)   # crosses 1.3 (clip at +1) for env 2
            imu = obs_mod.ImuSample(tuple(gyro[t, e]), float(rp[t, e, 0]), float(rp[t, e, 1])) if imu_live else None
            js = obs_mod.JointState(list(hips[t, e]), list(knees[t, e]))
            rows[t, e] = builders[e].build(js, imu, float(h_prev[t, e]))
            builders[e].note_action(acts[t, e])
    return rows, h_prev, start


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", required=True, help="the extracted runner/ dir (contains snr/)")
    ap.add_argument("--out", required=True)
    o = ap.parse_args(argv)
    sys.path.insert(0, str(Path(o.runner).resolve()))
    from snr import obs as obs_mod  # noqa: PLC0415  (the runner's own module, from the extraction)

    rz, h, s = build(obs_mod, imu_live=False)
    rl, h2, s2 = build(obs_mod, imu_live=True)
    assert np.array_equal(h, h2) and np.array_equal(s, s2)
    np.savez_compressed(o.out, rows_zeros=rz, rows_live=rl, h_prev=h, episode_start=s,
                        source=np.array("f8699f9f"), scenario=np.array(f"N={N_ENV} T={T} resets={RESETS}"))
    print(f"wrote {o.out}: rows {rz.shape} x 2, refresh/start mask {s.sum()} starts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
