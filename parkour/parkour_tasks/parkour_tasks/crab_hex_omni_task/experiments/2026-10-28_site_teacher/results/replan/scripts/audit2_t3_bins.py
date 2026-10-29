"""Audit pass 2: does PLAN_rev1's T3 (level-matched blocker crash line) have any qualifying bin under B2?

Simulates one blocker column under B2 (up = not failed, down = failed; loop-back at level >= 10 -> U{0..9};
start U{0,1,2}), 12-13 envs, episode ends every ~1557 steps / 24 steps per it (~65 its; falls end earlier).
Counts episode ends per level in windows [200, 500) and [1700, 2000) and reports whether any level bin has >= 20
episode ends in BOTH windows (PLAN_rev1 T3 rule). CPU only, numpy only.
"""
import json
import sys

import numpy as np


def sim(F, n_env=13, its=2000, ep_its_mean=60.0, seed=0, n_rows=10):
    rng = np.random.default_rng(seed)
    w1 = np.zeros(n_rows, int)
    w2 = np.zeros(n_rows, int)
    for e in range(n_env):
        lvl = int(rng.integers(0, 3))
        t = float(rng.uniform(0, ep_its_mean))  # staggered first episode end (env resets are staggered)
        while t < its:
            failed = rng.random() < F
            # episode ends at t with level lvl
            if 200 <= t < 500:
                w1[lvl] += 1
            if 1700 <= t < 2000:
                w2[lvl] += 1
            lvl = lvl - 1 if failed else lvl + 1
            lvl = max(lvl, 0)
            if lvl >= n_rows:
                lvl = int(rng.integers(0, n_rows))
            # failed episodes are shorter
            dur = ep_its_mean * (0.5 if failed else 1.0) * rng.uniform(0.8, 1.2)
            t += dur
    return w1, w2


def main():
    out = {}
    for F in (0.09, 0.15, 0.24, 0.35, 0.45):
        for n_env in (12, 13):
            q = []
            ex = None
            for s in range(400):
                w1, w2 = sim(F, n_env=n_env, seed=s)
                ok = (w1 >= 20) & (w2 >= 20)
                q.append(bool(ok.any()))
                if ex is None:
                    ex = {"w1": w1.tolist(), "w2": w2.tolist()}
            out[f"F{F}_env{n_env}"] = {"p_any_bin_qualifies": float(np.mean(q)), "example": ex}
    # reference: pilot-1-like stuck column (down-drift), to show T3 is readable only when levels do NOT move
    def sim_cur(p_up, p_down, n_env=13, seed=0):
        rng = np.random.default_rng(seed)
        w1 = np.zeros(10, int); w2 = np.zeros(10, int)
        for e in range(n_env):
            lvl = int(rng.integers(0, 3)); t = float(rng.uniform(0, 60))
            while t < 2000:
                u = rng.random()
                if 200 <= t < 500: w1[lvl] += 1
                if 1700 <= t < 2000: w2[lvl] += 1
                if u < p_up: lvl += 1
                elif u < p_up + p_down: lvl = max(lvl - 1, 0)
                if lvl >= 10: lvl = int(rng.integers(0, 10))
                t += 60 * rng.uniform(0.6, 1.2)
        return w1, w2
    q = []
    for s in range(400):
        w1, w2 = sim_cur(0.05, 0.55, seed=s)
        q.append(bool(((w1 >= 20) & (w2 >= 20)).any()))
    out["pilot1_like_stuck_pup0.05_pdown0.55"] = {"p_any_bin_qualifies": float(np.mean(q)),
                                                    "example": {"w1": w1.tolist(), "w2": w2.tolist()}}
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
