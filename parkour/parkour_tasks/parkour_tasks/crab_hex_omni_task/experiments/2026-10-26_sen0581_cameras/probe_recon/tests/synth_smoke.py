"""CPU smoke of the trainer + reader on a SYNTHETIC dataset laid out exactly like a collection run (recon parts +
recon_meta.json + a harness-shaped stamp with raw npz), with a planted answer:

* rig ``RA``: every image's mean depth encodes the episode-sample's hole depth (the ring ground truth is that depth
  times a fixed pattern) -> RA must beat ZERO and C0;
* rig ``C0``: pure-noise images -> C0 must NOT beat ZERO;
* proprio: noise (carries nothing).

    CUDA_VISIBLE_DEVICES="" ~/krabby/isaac_venv/bin/python -B tests/synth_smoke.py --root <scratch dir>
Exit 0 = the reader's verdicts match the plant (RA useful, C0 not, RA beats C0).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
PR = HERE.parent
sys.path.insert(0, str(PR))
import numpy as np  # noqa: E402

import recon_lib as RL  # noqa: E402

PY = sys.executable


def build(root: Path, n_eps=24, n_samp=20, seed=0):
    rng = np.random.default_rng(seed)
    pattern = rng.uniform(0.2, 1.0, size=(RL.N_RINGS, 113)).astype(np.float32)
    cams = [dict(name=f"{r}|{k}", attr=f"rc{i:02d}", lens=[0, 0, 0], yaw_deg=0.0, pitch_deg=60.0, role=k, rigs=[r])
            for i, (r, k) in enumerate([(r, k) for r in ("RA", "C0") for k in RL.K_ORDER])]
    rigs = {"RA": [0, 1, 2, 3], "C0": [4, 5, 6, 7]}
    for row in ("holes", "suite"):
        rd = root / row
        stamp = rd / f"{row}__omni" / "seed001" / "2026-01-01_00-00-00"
        (stamp / "raw").mkdir(parents=True, exist_ok=True)
        (rd / "recon").mkdir(parents=True, exist_ok=True)
        T = 30 + 10 * n_samp + 5
        recs = {k: [] for k in ("idx", "img100", "img50", "prop", "scan", "ring", "cmd", "joint_pos", "zref",
                                "tz_feet", "root_pos", "root_quat", "ext")}
        for e in range(n_eps):
            jp = rng.standard_normal((T, 24)).astype(np.float32)
            cmd = np.tile(np.array([[0.25, 0.0, 0.0]], np.float32), (T, 1))
            np.savez(stamp / "raw" / f"episode_{e:02d}.npz", cmd_applied=cmd,
                     root_pos_w=np.tile(np.array([[0, 0, 1.0]], np.float32), (T, 1)),
                     root_quat_w=np.tile(np.array([[1, 0, 0, 0]], np.float32), (T, 1)),
                     terrain_z=np.zeros((T, 6), np.float32), done=np.zeros(T, bool), crab_failure=np.zeros(T, bool),
                     joint_pos=jp)
            for j in range(n_samp):
                t = 30 + 10 * j
                depth = rng.uniform(-0.3, 0.0) if row == "holes" else rng.uniform(-0.05, 0.0)
                lvl = (depth + 0.3) / 0.3                                         # 0..1
                ra = np.clip(lvl + 0.05 * rng.standard_normal((4, 100, 100)), 0, 1)
                c0 = rng.uniform(0, 1, (4, 100, 100))
                im = np.concatenate([ra, c0], 0)
                valid = rng.uniform(0, 1, im.shape) > 0.1
                code = np.where(valid, 1 + np.round(im * 254), 0).astype(np.uint8)
                code50 = code.reshape(8, 50, 2, 50, 2)[:, :, 0, :, 0]
                recs["idx"].append(np.array([[0, e, t]], np.int32))
                recs["img100"].append(code[None])
                recs["img50"].append(code50[None])
                recs["prop"].append(rng.standard_normal((1, 87)).astype(np.float32))
                recs["scan"].append((depth * np.ones((1, 108))).astype(np.float16))
                recs["ring"].append((depth * pattern)[None].astype(np.float16))
                recs["cmd"].append(cmd[t:t + 1])
                recs["joint_pos"].append(jp[t:t + 1])
                recs["zref"].append(np.zeros(1, np.float32))
                recs["tz_feet"].append(np.zeros((1, 6), np.float32))
                recs["root_pos"].append(np.array([[0, 0, 1.0]], np.float32))
                recs["root_quat"].append(np.array([[1, 0, 0, 0]], np.float32))
                recs["ext"].append(np.zeros((1, 8, 6), np.float16))
        np.savez(rd / "recon" / "part_w00_000.npz", **{k: np.concatenate(v, 0) for k, v in recs.items()})
        (stamp / "run_meta.json").write_text(json.dumps({"num_envs": n_eps, "suite": False}))
        for f in ("scenario_metrics.json", "summary.md"):
            (stamp / f).write_text("{}")
        (rd / "recon" / "recon_meta.json").write_text(json.dumps(
            {"complete": True, "cameras": cams, "rigs": rigs, "argv": ["x", "--scenario", f"{row}__omni"]}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--epochs", type=int, default=6)
    a = ap.parse_args()
    root = Path(a.root)
    data = root / "runs"
    build(data)
    tr = root / "train"
    cmd = [PY, "-B", str(PR / "s81_recon_train.py"), "--data", str(data), "--out", str(tr), "--rigs", "RA,C0",
           "--res-rig", "RA", "--shuffle-seeds", "1,2", "--device", "cpu", "--max-epochs", str(a.epochs), "--patience", "3", "--batch", "64",
           "--lr", "1e-3"]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    subprocess.run([PY, "-B", str(PR / "s81_recon_read.py"), "--train", str(tr), "--out", str(root / "results"),
                    "--boot", "2000"], check=True)
    rep = json.loads((root / "results" / "recon_read.json").read_text())
    pw = rep["rule"]["pairwise"]
    ra_wins = (pw.get("RA@100 vs C0@100", {}).get("pooled", {}).get("verdict") == "X"
               or pw.get("C0@100 vs RA@100", {}).get("pooled", {}).get("verdict") == "Y")
    ok = "RA@100" in rep["useful"] and "C0@100" not in rep["useful"] and ra_wins and rep["winner"] == ["RA@100"] and rep["useful_vs_shuffled"] == ["RA@100"]
    print("SYNTH SMOKE", "PASS" if ok else "FAIL", rep["verdict"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
