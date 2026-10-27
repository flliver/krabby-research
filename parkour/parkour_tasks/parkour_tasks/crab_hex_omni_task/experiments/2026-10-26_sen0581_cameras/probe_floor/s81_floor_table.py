"""PLAN step 9 part (c): the stand-net TABLE / GROUND STAND-UP cells of SH_T4F19 -- a WRAPPER around the stand-height
campaign's K3 driver ``experiments/2026-10-13_stand_height/scripts/sh_table_test.py``, run UNMODIFIED via runpy.

The K3 job runs exactly as the recorded SH_T4F19 table stamp (parkour/logs/videos/sh_table/2026-10-23_18-59-15_full,
job ``stats_stand_net_s<seed>``: ``--controller stand_net --cells all --envs-per-cell 100 --seed S --jitter
--stand-ckpt <SH_T4F19 model_5000> --label ... --deadband 0.25`` beside the T* walker = the SN_WALKER_* override in
the launch env); the driver itself replaces every KRABBY_* from the walker's REFS stamp before Kit, disables
crab_failure / total_terminates (falls are recorded by its classifier) and writes its cell JSONs / summary / traces
into --out. Patched INSIDE THIS PROCESS ONLY, after ``gym.make``: an instance-level ``step`` hook on the unwrapped
env records, per step (PRE-step state), the camera-envelope terrain clearance with the kinematic table
(``scene.sh_table``, top = floor + cell top; the ground cells park it 5 m below the floor) as terrain inside its
footprint, and the trajectory (root pose, joint pos every step, body_pos_w every --body-stride steps) of EVERY env
(the driver's own traces keep one env per cell); flushed at ``env.close()``.

    <isaac python> -B s81_floor_table.py --floor-out DIR [--floor-tag table] [--body-stride 10]
        <every sh_table_test.py argument (--headless, --controller stand_net, --out DIR2, --prefix P, ...)>
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[2]
SHT = PKG / "experiments" / "2026-10-13_stand_height" / "scripts" / "sh_table_test.py"

own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
own.add_argument("--floor-out", required=True)
own.add_argument("--floor-tag", default="table")
own.add_argument("--body-stride", type=int, default=10)
O, REST = own.parse_known_args(sys.argv[1:])
FLOOR_OUT = Path(O.floor_out).resolve()
FLOOR_OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
WALKER_ENV = {k: os.environ.get(k) for k in ("SN_WALKER_CK", "SN_WALKER_ST", "P2_REANCHOR")}

import gymnasium  # noqa: E402

_orig_make = gymnasium.make


def _setup(u, cfg):
    import floor_hook  # noqa: PLC0415

    size = tuple(float(s) for s in cfg.scene.sh_table.spawn.size)
    rec = floor_hook.FloorRecorder(u, FLOOR_OUT, O.floor_tag, record_traj=True, body_stride=O.body_stride,
                                   table=dict(asset=u.scene["sh_table"], size=size))
    floor_hook.install_step_hook(u, rec)
    orig_close = u.close

    def close():
        meta = dict(part="c", driver="s81_floor_table.py (runpy wrapper of the unmodified sh_table_test.py)",
                    sh_table_test=str(SHT), sh_argv=REST, walker_env=WALKER_ENV, table_size_m=size,
                    krabby_env_at_close={k: v for k, v in sorted(os.environ.items()) if k.startswith("KRABBY_")},
                    body_stride=O.body_stride,
                    terrain_rule="max(terrain mesh, table top) inside the table footprint (table frame |x| <= sx/2, "
                                 "|y| <= sy/2, z >= table bottom); the mesh elsewhere")
        rec.finalize(meta)
        return orig_close()

    u.close = close
    print(f"[S81FLOOR] part c armed: table {size}, {rec.C} cameras x {rec.K} corners", flush=True)


def _make(*a, **kw):
    env = _orig_make(*a, **kw)
    _setup(env.unwrapped, kw.get("cfg"))
    return env


gymnasium.make = _make
(FLOOR_OUT / f"{O.floor_tag}_launch.json").write_text(json.dumps(dict(argv=sys.argv, sh_argv=REST,
                                                                      walker_env=WALKER_ENV), indent=1))
sys.argv = [str(SHT)] + REST
runpy.run_path(str(SHT), run_name="__main__")
