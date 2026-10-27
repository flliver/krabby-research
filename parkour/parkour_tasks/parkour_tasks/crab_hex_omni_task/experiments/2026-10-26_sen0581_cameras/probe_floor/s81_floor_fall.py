"""PLAN step 9 part (a): T* field_hard with crab_failure held off for 5 s past its trigger -- a WRAPPER around the
hash-pinned eval harness (``crab_hex_forward_task/scripts/eval_crab_hex_gait.py``), run UNMODIFIED via runpy.

The row runs exactly as the Task 4 gate row (``gate_row.sh``: same harness args, the composed env file as the launch
env) and still writes its normal stamp (raw npz per episode). Patched INSIDE THIS PROCESS ONLY, after ``gym.make``
built the env (the TerminationManager has already validated the original term signatures):
  * ``crab_failure`` (``terminate_crab_hex_failure``: tilt > limit_angle (0.5 rad on this cfg) or hip contact > 500 N):
    the original is computed every step; its FIRST firing in an episode is logged (step k = the harness's record
    index) and the term then returns False until ``hold_steps`` = round(hold_s / step_dt) steps later, when it
    returns True and ends the episode (the harness classifies it as a fall, as before);
  * ``total_terminates`` (``terminate_episode_no_goals``: |roll| or |pitch| > 1.5 rad, root z < -0.25, time-out):
    unchanged until the env's crab_failure trigger; inside the hold window only its time-out clause acts (the robot
    may roll past 86 deg while lying down), its raw value is logged;
  * ``gait_eval.report.write_run``'s ``history_root`` -> <floor-out>/metrics_history (the harness would otherwise
    append to <checkout>/parkour/logs/rsl_rl/metrics_history);
  * an instance-level ``step`` hook on the unwrapped env records the camera-envelope terrain clearance of the
    PRE-step state (floor_hook.FloorRecorder; telemetry only), and a ``_reset_idx`` hook clears the trigger state.
Pre-trigger the episode is the gate row's own (nothing on its path changes); the policy keeps acting in the window.

    <isaac python> -B s81_floor_fall.py --floor-out DIR [--floor-tag fall] [--hold-s 5.0]
        [--test-trigger-step K [--test-trigger-env I]]   # SHAKEDOWN ONLY: force a trigger on one env at step K
        <every eval_crab_hex_gait.py argument, exactly as gate_row.sh passes them>
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
EVAL = REPO / "parkour" / "parkour_tasks" / "parkour_tasks" / "crab_hex_forward_task" / "scripts" / "eval_crab_hex_gait.py"

own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
own.add_argument("--floor-out", required=True)
own.add_argument("--floor-tag", default="fall")
own.add_argument("--hold-s", type=float, default=5.0)
own.add_argument("--test-trigger-step", type=int, default=None)
own.add_argument("--test-trigger-env", type=int, default=0)
O, REST = own.parse_known_args(sys.argv[1:])
FLOOR_OUT = Path(O.floor_out).resolve()
FLOOR_OUT.mkdir(parents=True, exist_ok=True)
KRABBY_ENV = {k: v for k, v in sorted(os.environ.items()) if k.startswith("KRABBY_")}   # read only, never written
sys.path.insert(0, str(HERE))

import gymnasium  # noqa: E402  (pure python; the harness imports the same module object after Kit)
from gait_eval import report as _report  # noqa: E402  (numpy only)

_orig_write_run = _report.write_run


def _write_run(*a, **kw):
    if kw.get("history_root") is not None:
        kw["history_root"] = FLOOR_OUT / "metrics_history"
    return _orig_write_run(*a, **kw)


_report.write_run = _write_run
_orig_make = gymnasium.make
STATE: dict = {}


def _setup(u):
    import torch  # noqa: PLC0415

    import floor_hook  # noqa: PLC0415

    tm = u.termination_manager
    names = list(tm._term_names)
    if "crab_failure" not in names or "total_terminates" not in names:
        raise SystemExit(f"[S81FLOOR] termination terms {names}: crab_failure / total_terminates missing")
    cf_cfg = tm._term_cfgs[names.index("crab_failure")]
    tt_cfg = tm._term_cfgs[names.index("total_terminates")]
    step_dt = float(u.step_dt)
    hold = int(round(O.hold_s / step_dt))
    E = int(u.num_envs)
    dev = u.device
    rec = floor_hook.FloorRecorder(u, FLOOR_OUT, O.floor_tag, record_traj=False)
    st = dict(trig=torch.full((E,), -1, dtype=torch.long, device=dev), cf_raw=[], tt_raw=[], cf_out=[], events=[],
              cf_now=torch.zeros(E, dtype=torch.bool, device=dev), tt_now=torch.zeros(E, dtype=torch.bool, device=dev),
              out_now=torch.zeros(E, dtype=torch.bool, device=dev), tt_early=[])
    orig_cf, orig_tt = cf_cfg.func, tt_cfg.func

    def cf(env, **kw):
        raw = orig_cf(env, **kw).bool()
        k = rec.k - 1
        if O.test_trigger_step is not None and k == O.test_trigger_step:
            raw = raw.clone()
            raw[O.test_trigger_env] = True
        new = raw & (st["trig"] < 0)
        st["trig"] = torch.where(new, torch.full_like(st["trig"], k), st["trig"])
        held = st["trig"] >= 0
        out = held & ((k - st["trig"]) >= hold)
        st["cf_now"], st["out_now"] = raw, out
        return out

    def tt(env, **kw):
        raw = orig_tt(env, **kw).bool()
        held = st["trig"] >= 0
        to = env.episode_length_buf >= env.max_episode_length
        st["tt_now"] = raw
        return torch.where(held, to, raw)

    cf_cfg.func, tt_cfg.func = cf, tt
    orig_reset = u._reset_idx

    def reset_idx(env_ids):
        ids = torch.as_tensor(env_ids, device=dev).reshape(-1).long() if env_ids is not None else torch.arange(E, device=dev)
        for i in ids.tolist():
            t0 = int(st["trig"][i])
            if t0 >= 0:
                st["events"].append(dict(env=i, trigger_k=t0, end_k=rec.k - 1, held_steps=rec.k - 1 - t0))
        st["trig"][ids] = -1
        return orig_reset(env_ids)

    u._reset_idx = reset_idx

    def after():
        st["cf_raw"].append(st["cf_now"].cpu().numpy().copy())
        st["tt_raw"].append(st["tt_now"].cpu().numpy().copy())
        st["cf_out"].append(st["out_now"].cpu().numpy().copy())

    floor_hook.install_step_hook(u, rec, after=after)
    orig_close = u.close

    def close():
        import numpy as np  # noqa: PLC0415

        open_trig = [dict(env=i, trigger_k=int(t), end_k=None, held_steps=rec.k - 1 - int(t))
                     for i, t in enumerate(st["trig"].tolist()) if t >= 0]
        cf_raw = np.stack(st["cf_raw"]) if st["cf_raw"] else np.zeros((0, E), bool)
        tt_raw = np.stack(st["tt_raw"]) if st["tt_raw"] else np.zeros((0, E), bool)
        meta = dict(part="a", driver="s81_floor_fall.py (runpy wrapper of the unmodified eval harness)",
                    eval_harness=str(EVAL), harness_argv=REST, hold_s=O.hold_s, hold_steps=hold, step_dt=step_dt,
                    test_trigger_step=O.test_trigger_step, test_trigger_env=O.test_trigger_env,
                    krabby_env=KRABBY_ENV, trigger_events=st["events"], open_triggers_at_close=open_trig,
                    crab_failure_cfg={k: str(v) for k, v in cf_cfg.params.items()},
                    total_terminates_rule="|roll|,|pitch| > 1.5 rad or root z < -0.25 or time-out; only the "
                                          "time-out acts inside the hold window",
                    harness_history_root=str(FLOOR_OUT / "metrics_history"))
        rec.finalize(meta, dict(crab_failure_raw=cf_raw, total_terminates_raw=tt_raw,
                                crab_failure_out=np.stack(st["cf_out"]) if st["cf_out"] else np.zeros((0, E), bool)))
        return orig_close()

    u.close = close
    STATE.update(rec=rec, st=st, hold=hold)
    print(f"[S81FLOOR] part a armed: crab_failure held {hold} steps ({O.hold_s} s) past its trigger; "
          f"{rec.C} cameras x {rec.K} corners; test trigger {O.test_trigger_step}", flush=True)


def _make(*a, **kw):
    env = _orig_make(*a, **kw)
    _setup(env.unwrapped)
    return env


gymnasium.make = _make
(FLOOR_OUT / f"{O.floor_tag}_launch.json").write_text(json.dumps(
    dict(argv=sys.argv, harness_argv=REST, krabby_env=KRABBY_ENV, hold_s=O.hold_s), indent=1))
sys.argv = [str(EVAL)] + REST
runpy.run_path(str(EVAL), run_name="__main__")
