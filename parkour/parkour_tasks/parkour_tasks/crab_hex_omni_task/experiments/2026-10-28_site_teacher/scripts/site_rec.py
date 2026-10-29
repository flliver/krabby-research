"""Site recorder: the observation-bank and crash recorder around the UNMODIFIED eval harness (DESIGN §8.2; Kit entry).

A WRAPPER, not a driver (modelled on ``2026-10-26_sen0581_cameras/probe_isaac/s81_probe8.py``): it runs the
hash-pinned harness (``eval_crab_hex_gait.py``) through ``runpy`` exactly as ``gate_row.sh`` would, so every row
writes its normal stamp. Hooks only, all READ-ONLY: ``gymnasium.make`` is wrapped to attach to the built env, then
instance attributes on the unwrapped env wrap ``step`` / ``reset`` / ``close`` and the instance's
``observation_manager.compute``. The wrapper draws NO random number and writes NO env state (the one attribute it
causes is ``site_raster``'s own layers cache, ``_krabby_site_layers``, the same tensors the parkour term builds);
bitwise neutrality against an unwrapped row is a main Kit smoke (DESIGN §10.4), not assumed.

    <isaac python> site_rec.py --rec-out DIR [--no-crash] [--banks] [--cadence 10] -- <harness args, incl. --headless>

Records into ``DIR`` (``site_row.sh`` moves it into ``<stamp>/site_rec/`` once the stamp exists):

* ``layers.npz`` (always): ``site_raster.dump_site_layers`` once, after env construction (``site`` False on a ring
  / field generator: the height field and frame only).
* ``crash_w<k>.npz`` (``--crash``, default ON; one per wave): at every step, aligned with the raw npz's step index
  (read BEFORE ``env.step``, as the harness's raw buffers are): ``f_xy`` (T, N, B) float16 = horizontal contact
  force norm of every non-foot body (``body``, ``*_Hip``, ``*_Femur``, ``*_Tibia``, resolved by NAME in the
  contact sensor, in ``site_task_math``'s order), ``xy`` (T, N, B, 2) float32 of those bodies, ``heading`` (T, N)
  float32 (the chassis heading); AFTER the step: ``done`` (T, N) and one ``term_<name>`` (T, N) bool per active
  termination term. ``xy`` is float32, not the DESIGN's float16 (float16 resolves 0.06-0.12 m at the terrain's
  60-250 m coordinates, coarser than the 0.15 m attribution radius).
* ``bank_w<k>.npz`` (``--banks``, about 2x row cost): at every ``--cadence``-th step: ``obs`` (N, W) float32 = the
  policy group observation as RETURNED TO THE HARNESS (cloned in the hooked ``observation_manager.compute`` before
  the harness's in-place estimator write), ``action`` (the action the harness then applies, from the hooked
  ``step``), ``env_index``, ``t``, ``alive``, ``root_pos_w``, ``root_quat_w``, ``foot_pos_w`` (FEET order, by
  name), ``foot_force`` (norms), ``scan_z`` (the height scanner's z), ``level_root`` (``site_raster.level_under``
  at the scanner xy), ``vel_command_b``, ``slot`` (the omni command term's ``slot_id``).
* ``meta.json`` with ``{"complete": true}`` written LAST, when the env closes.

NEUTRALITY PAIR (DESIGN §10.4, main runs it through the queue): one row twice with the same checkpoint, env file,
manifest, scenario and env seed -- ``TP/pipeline/gate_row.sh`` (unwrapped) and ``site_row.sh`` with
``TP_REC_ARGS=--banks`` (the heaviest hooks) -- then every ``raw/episode_XX.npz`` array (``np.array_equal`` per key)
and every ``scenario_metrics.json`` episode record must be equal between the two stamps.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import runpy
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
OMNI = CAMP.parents[1]                       # .../crab_hex_omni_task
TASKS = OMNI.parent                          # .../parkour_tasks (inner)
HARNESS = TASKS / "crab_hex_forward_task" / "scripts" / "eval_crab_hex_gait.py"
SITE_RASTER_PY = OMNI / "mdp" / "site_raster.py"
SITE_TASK_MATH_PY = OMNI / "mdp" / "site_task_math.py"
FEET = ("FL", "FR", "ML", "MR", "RL", "RR")
#: non-foot bodies (DESIGN §7.5), when ``site_task_math`` names no list of its own
NON_FOOT_PATTERNS = ("body", ".*_Hip", ".*_Femur", ".*_Tibia")


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse(argv):
    if "--" not in argv:
        raise SystemExit("site_rec: put the harness arguments after '--'")
    k = argv.index("--")
    own, rest = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description="site-teacher observation-bank / crash recorder (wrapper)")
    ap.add_argument("--rec-out", required=True)
    ap.add_argument("--crash", dest="crash", action="store_true", default=True)
    ap.add_argument("--no-crash", dest="crash", action="store_false")
    ap.add_argument("--banks", action="store_true")
    ap.add_argument("--cadence", type=int, default=10)
    o = ap.parse_args(own)
    if not Path(o.rec_out).is_absolute():
        raise SystemExit(f"--rec-out must be absolute: {o.rec_out}")
    if o.cadence < 1:
        raise SystemExit("--cadence must be >= 1")
    return o, rest


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Recorder:
    def __init__(self, opts):
        self.o = opts
        self.out = Path(opts.rec_out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.attached = self.closed = False
        self.wave = -1
        self.t = 0
        self.next_t = 0
        self.crash_buf = self.bank_buf = None
        self.last_obs = None
        self.started = datetime.now(timezone.utc).isoformat()
        self.notes = []
        self.counts = {"steps": 0, "bank_samples": 0}

    # ------------------------------------------------------------------ attach (after gym.make)
    def attach(self, u):
        import torch

        self.torch, self.u = torch, u
        self.sr = _load("site_rec_site_raster", SITE_RASTER_PY)
        stm = _load("site_rec_site_task_math", SITE_TASK_MATH_PY) if SITE_TASK_MATH_PY.is_file() else None
        sc = u.scene
        self.robot = sc["robot"]
        self.sensor = sc.sensors["contact_forces"]
        self.scanner = sc.sensors.get("height_scanner")
        self.N = int(u.num_envs)
        pats = list(getattr(stm, "NON_FOOT_BODY_PATTERNS", NON_FOOT_PATTERNS)) if stm is not None else \
            list(NON_FOOT_PATTERNS)
        self.nf_sensor_ids, self.nf_names = self.sensor.find_bodies(pats, preserve_order=True)
        self.nf_body_ids, rn = self.robot.find_bodies(self.nf_names, preserve_order=True)
        if list(rn) != list(self.nf_names):
            raise RuntimeError(f"[SITEREC] non-foot bodies differ between sensor {self.nf_names} and robot {rn}")
        pads = [f"{f}_Footpad" for f in FEET]
        self.foot_body_ids, _ = self.robot.find_bodies(pads, preserve_order=True)
        self.foot_sensor_ids, _ = self.sensor.find_bodies(pads, preserve_order=True)
        self.term_names = list(u.termination_manager.active_terms)
        self.cmd = u.command_manager.get_term("base_velocity")
        self.sr.dump_site_layers(u, self.out / "layers.npz")
        orig_step, orig_reset, orig_close = u.step, u.reset, u.close
        om = u.observation_manager
        orig_compute = om.compute

        def compute(*a, **kw):
            out = orig_compute(*a, **kw)
            if self.o.banks and self.wave >= 0 and self.next_t % self.o.cadence == 0 and isinstance(out, dict):
                self.last_obs = out["policy"].detach().clone()
            return out

        def step(action):
            t = self.t
            if self.wave >= 0:
                self._pre_step(t, action)
            self.next_t = t + 1
            out = orig_step(action)
            if self.wave >= 0:
                self._post_step(out)
            self.t += 1
            return out

        def reset(*a, **kw):
            if kw.get("env_ids") is not None or (len(a) >= 2 and a[1] is not None):
                raise RuntimeError("[SITEREC] partial env.reset(env_ids=...) is not supported by the wave bookkeeping")
            self._end_wave()
            self._begin_wave()
            return orig_reset(*a, **kw)

        def close(*a, **kw):
            try:
                self.finish()
            finally:
                return orig_close(*a, **kw)

        om.compute = compute
        u.step, u.reset, u.close = step, reset, close
        self.attached = True
        print(f"[SITEREC] attached: {self.N} envs, {len(self.nf_names)} non-foot bodies, crash={self.o.crash}, "
              f"banks={self.o.banks} cadence={self.o.cadence}, terms {self.term_names}", flush=True)

    # ------------------------------------------------------------------ per step (read-only)
    def _np(self, x, dt=None):
        a = x.detach().to("cpu").numpy()
        return a.astype(dt) if dt is not None else a

    def _pre_step(self, t, action):
        import numpy as np
        d = self.robot.data
        if self.o.crash:
            f = self.sensor.data.net_forces_w_history[:, 0, self.nf_sensor_ids, :2].norm(dim=-1)
            self.crash_buf["f_xy"].append(self._np(f, np.float16))
            self.crash_buf["xy"].append(self._np(d.body_pos_w[:, self.nf_body_ids, :2], np.float32))
            self.crash_buf["heading"].append(self._np(d.heading_w, np.float32))
        if self.o.banks and t % self.o.cadence == 0:
            if self.last_obs is None:
                self.notes.append(f"wave {self.wave} t {t}: no captured observation (bank sample skipped)")
                return
            sp = self.scanner.data.pos_w if self.scanner is not None else d.root_pos_w
            lvl = self.sr.level_under(self.u, sp[:, 0], sp[:, 1])
            b = self.bank_buf
            b["obs"].append(self._np(self.last_obs, np.float32))
            b["action"].append(self._np(action, np.float32))
            b["env_index"].append(np.arange(self.N, dtype=np.int32))
            b["t"].append(np.full(self.N, t, np.int32))
            b["alive"].append(self.alive.copy())
            b["root_pos_w"].append(self._np(d.root_pos_w, np.float32))
            b["root_quat_w"].append(self._np(d.root_quat_w, np.float32))
            b["foot_pos_w"].append(self._np(d.body_pos_w[:, self.foot_body_ids], np.float32))
            b["foot_force"].append(self._np(
                self.sensor.data.net_forces_w_history[:, 0, self.foot_sensor_ids].norm(dim=-1), np.float32))
            b["scan_z"].append(self._np(sp[:, 2], np.float32))
            b["level_root"].append(self._np(lvl, np.float32))
            b["vel_command_b"].append(self._np(self.cmd.vel_command_b, np.float32))
            b["slot"].append(self._np(getattr(self.cmd, "slot_id", self.torch.zeros(self.N)), np.int16))
            self.counts["bank_samples"] += 1
            self.last_obs = None

    def _post_step(self, out):
        import numpy as np
        dones = (out[2] | out[3]).bool().reshape(-1)
        if self.o.crash:
            self.crash_buf["done"].append(self._np(dones, bool))
            for n in self.term_names:
                self.crash_buf[f"term_{n}"].append(self._np(self.u.termination_manager.get_term(n).bool(), bool))
        self.alive &= ~self._np(dones, bool)
        self.counts["steps"] += 1

    # ------------------------------------------------------------------ waves
    def _begin_wave(self):
        import numpy as np
        self.wave += 1
        self.t = self.next_t = 0
        self.alive = np.ones(self.N, bool)
        self.last_obs = None
        self.crash_buf = {k: [] for k in ("f_xy", "xy", "heading", "done", *[f"term_{n}" for n in self.term_names])}
        self.bank_buf = {k: [] for k in ("obs", "action", "env_index", "t", "alive", "root_pos_w", "root_quat_w",
                                         "foot_pos_w", "foot_force", "scan_z", "level_root", "vel_command_b", "slot")}
        self.wave_t0 = time.time()

    def _end_wave(self):
        import numpy as np
        if self.wave < 0 or self.crash_buf is None:
            return
        if self.o.crash and self.crash_buf["f_xy"]:
            T = min(len(v) for v in self.crash_buf.values())
            out = {k: np.stack(v[:T], 0) for k, v in self.crash_buf.items()}
            out["body_names"] = np.array(self.nf_names)
            np.savez_compressed(self.out / f"crash_w{self.wave:02d}.npz", **out)
        if self.o.banks and self.bank_buf["obs"]:
            np.savez_compressed(self.out / f"bank_w{self.wave:02d}.npz",
                                **{k: np.concatenate(v, 0) for k, v in self.bank_buf.items()})
        print(f"[SITEREC] wave {self.wave}: {self.t} steps written ({time.time() - self.wave_t0:.0f} s)", flush=True)
        self.crash_buf = self.bank_buf = None

    def finish(self):
        if self.closed or not self.attached:
            return
        self._end_wave()
        self.closed = True
        meta = {"tool": "site_rec.py", "started_utc": self.started, "ended_utc": datetime.now(timezone.utc).isoformat(),
                "argv": sys.argv, "opts": vars(self.o), "num_envs": self.N, "waves": self.wave + 1,
                "non_foot_bodies": list(self.nf_names), "feet": list(FEET), "termination_terms": self.term_names,
                "counts": self.counts, "notes": self.notes, "harness_sha256": _sha(HARNESS),
                "site_rec_sha256": _sha(Path(__file__)),
                "krabby_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("KRABBY_")},
                "complete": True}
        (self.out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
        print(f"[SITEREC] meta.json written: {self.counts}", flush=True)


def main():
    opts, rest = parse(sys.argv[1:])
    rec = Recorder(opts)
    import gymnasium
    orig_make = gymnasium.make
    state = {"makes": 0}

    def make(env_id, *a, **kw):
        state["makes"] += 1
        env = orig_make(env_id, *a, **kw)
        if not rec.attached:
            rec.attach(env.unwrapped)
        return env

    gymnasium.make = make
    (Path(opts.rec_out) / "rec_start.json").write_text(json.dumps(
        {"argv": sys.argv, "harness_sha256": _sha(HARNESS), "started_utc": datetime.now(timezone.utc).isoformat()},
        indent=1))
    print(f"[SITEREC] harness={HARNESS} argv={rest}", flush=True)
    sys.argv = [str(HARNESS)] + rest
    g = runpy.run_path(str(HARNESS), run_name="site_rec_harness")
    hg = g["main"].__globals__
    app = hg.get("simulation_app")
    try:
        hg["main"]()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        rec.finish()
        print(f"[SITEREC] harness main returned (gym.make calls {state['makes']})", flush=True)
        if app is not None:
            app.close()


if __name__ == "__main__":
    main()
