"""Step-8 probe outputs <-> the row's own stamp (CPU only): load the probe's per-wave npz, find the harness stamp the
same process wrote, and label every sample exactly as probe_cpu/data.py labels a frame:

* episode = wave * num_envs + env (category-suite rows: one raw file per episode, W * E of them) or env (single pass);
* the sample is kept only on a VALID step of its episode (``data.valid_steps``: t >= 30 and before the first
  done / crab_failure) -- the probe samples alive envs at t % cadence == 0, so this only drops the last sample before
  a fall and any sample at a fall step;
* command category / unit travel direction from the raw ``cmd_applied[t]`` (``data.categorize``), dropping cat < 0;
* stance height h = root z - median of the six ``terrain_z[t]`` and its bin (``data.stance_bin``);
* an ALIGNMENT check: the probe's own joint_pos copy must equal the raw npz ``joint_pos[t]`` bitwise.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
sys.path.insert(0, str(CAMP / "probe_cpu"))
import data as cpu_data  # noqa: E402

RAW_KEYS = ("cmd_applied", "root_pos_w", "root_quat_w", "terrain_z", "done", "crab_failure", "joint_pos")


def find_stamp(run_dir: Path, scenario: str | None = None) -> Path | None:
    run_dir = Path(run_dir)
    pats = [f"{scenario}/seed*/*/run_meta.json"] if scenario else ["*/seed*/*/run_meta.json"]
    cands = sorted({p.parent for pat in pats for p in run_dir.glob(pat)}, key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


def load_probe(probe_dir: Path):
    probe_dir = Path(probe_dir)
    meta = json.loads((probe_dir / "probe_meta.json").read_text())
    if not meta.get("complete"):
        raise RuntimeError(f"{probe_dir}: probe_meta.json not complete")
    parts, draws = [], {}
    for f in sorted(probe_dir.glob("probe_w*.npz")):
        z = np.load(f)
        w = int(f.stem.split("_w")[1])
        if "idx" in z.files:
            parts.append({k: z[k] for k in z.files if k != "ep_draws"})
        draws[w] = z["ep_draws"]
    if not parts:
        raise RuntimeError(f"{probe_dir}: no samples")
    arr = {k: np.concatenate([p[k] for p in parts], 0) for k in parts[0]}
    return meta, arr, draws


def join(arr: dict, stamp: Path, *, align_check: bool = True):
    """Per-sample labels from the stamp. Returns (labels dict of arrays, keep mask, report dict, frames dict)."""
    rm = json.loads((Path(stamp) / "run_meta.json").read_text())
    E = int(rm["num_envs"])
    idx = arr["idx"]
    wave, env, t = idx[:, 0].astype(np.int64), idx[:, 1].astype(np.int64), idx[:, 2].astype(np.int64)
    suite = bool(rm.get("suite"))
    episode = wave * E + env if suite else env
    S = len(idx)
    lab = {k: np.zeros(S) for k in ("ux", "uy", "h")}
    lab.update(cat=np.full(S, -1), sbin=np.full(S, -1), episode=episode, t=t, wave=wave, env=env)
    frames = {"joint_pos": np.zeros((S, 24)), "root_pos": np.zeros((S, 3)), "root_quat": np.zeros((S, 4)),
              "terrain_z": np.zeros((S, 6))}
    keep = np.zeros(S, bool)
    rep = {"samples": S, "align_mismatch": 0, "beyond_raw": 0, "invalid_step": 0, "cat_neg": 0, "suite": suite,
           "waves_with_samples": sorted(int(w) for w in np.unique(wave))}
    if not suite and len(np.unique(wave)) > 1:
        rep["warning"] = "samples from more than one probe wave on a single-pass row (an extra env.reset?)"
    for e in np.unique(episode):
        rows = np.flatnonzero(episode == e)
        f = Path(stamp) / "raw" / f"episode_{int(e):02d}.npz"
        z = np.load(f)
        d = {k: z[k] for k in RAW_KEYS}
        n = len(d["joint_pos"])
        vs = set(cpu_data.valid_steps(d).tolist())
        tt = t[rows]
        inr = tt < n
        rep["beyond_raw"] += int((~inr).sum())
        rows, tt = rows[inr], tt[inr]
        ok = np.array([x in vs for x in tt], bool)
        rep["invalid_step"] += int((~ok).sum())
        rows, tt = rows[ok], tt[ok]
        if len(rows) == 0:
            continue
        if align_check:
            mm = ~np.all(arr["joint_pos"][rows] == d["joint_pos"][tt], axis=1)
            rep["align_mismatch"] += int(mm.sum())
        cat, u = cpu_data.categorize(d["cmd_applied"][tt].astype(np.float64))
        zg = np.median(d["terrain_z"][tt].astype(np.float64), axis=1)
        h = d["root_pos_w"][tt, 2].astype(np.float64) - zg
        lab["cat"][rows], lab["ux"][rows], lab["uy"][rows] = cat, u[:, 0], u[:, 1]
        lab["h"][rows], lab["sbin"][rows] = h, cpu_data.stance_bin(h)
        frames["joint_pos"][rows] = d["joint_pos"][tt]
        frames["root_pos"][rows] = d["root_pos_w"][tt]
        frames["root_quat"][rows] = d["root_quat_w"][tt]
        frames["terrain_z"][rows] = d["terrain_z"][tt]
        good = cat >= 0
        rep["cat_neg"] += int((~good).sum())
        keep[rows[good]] = True
    rep["kept"] = int(keep.sum())
    rep["episodes"] = int(len(np.unique(episode[keep])))
    # a misjoined row would print plausible tables with wrong labels: refuse it
    bad = {k: rep[k] for k in ("align_mismatch", "beyond_raw") if rep[k]}
    if (align_check and bad) or "warning" in rep:
        raise RuntimeError(f"{stamp}: probe samples do not join the raw npz ({bad or rep['warning']})")
    return lab, keep, rep, frames, rm


def episode_lengths(rm: dict) -> dict:
    """Checklist item 12 (hole row): T* episode lengths and termination reasons from the stamp's run_meta."""
    import ast
    n = rm.get("n_steps_per_env")
    n = ast.literal_eval(n) if isinstance(n, str) else n
    tr = rm.get("termination_reason")
    tr = ast.literal_eval(tr) if isinstance(tr, str) else tr
    n = np.asarray(n, float)
    planned = float(rm.get("n_steps_planned") or n.max())
    reasons = {r: int(sum(1 for x in tr if x == r)) for r in sorted(set(tr))} if tr else {}
    return {"episodes": int(len(n)), "planned": planned, "median_frac": float(np.median(n) / planned),
            "p10_frac": float(np.percentile(n, 10) / planned), "mean_frac": float(n.mean() / planned),
            "reasons": reasons, "fall_frac": reasons.get("fall", 0) / max(1, len(n))}
