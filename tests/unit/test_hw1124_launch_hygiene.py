"""hw1124 retrain, PLAN step 2 (launch hygiene), CPU only: the realized-plant stamp, the plant-aware readers and the lock.

Pinned:
* ``distill.sh`` hands the trainer THIS checkout's PYTHONPATH, composed from the script's own location (a scratch copy);
* ``tools/realized_plant.py``: the stamp's exact key set read from the (expanded) process environment, the import roots,
  the plant check (a hw stamp on a hw spec passes; a legacy stamp, a dropped plant, or a hw stamp on the legacy spec is a
  mismatch), the plant facts (hw mass re-summed from the USD, the YH8 rating) and the legacy numbers unchanged;
* the stamps are written where they are launched (``train.py`` params, the eval harness run_meta);
* ``pipeline.py``: ``gen`` for a hw spec (the plant's USD omitted from launcher env files, the leg / hip / spawn keys in),
  ``gen`` for the Task 4 spec byte-identical, the composed env a post-activation row stamp matches key for key, the
  readers' children carry the spec plant (a legacy spec's children carry none), the lock pins the hw files and tolerates a
  spec without ``bundled_s1`` while a legacy lock is untouched;
* ``payload_read``: robot mass / rated loads / sh_kin from the plant, legacy output unchanged, a plant mismatch INVALID,
  rod-force exceptions counted;
* ``report`` refuses a stamp of another plant.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "parkour/parkour_tasks/parkour_tasks"
OMNI = TASKS / "crab_hex_omni_task"
EXP = OMNI / "experiments"
TOOLS = EXP / "tools"
TP = TOOLS / "pipeline"
PL = EXP / "2026-10-16_task4_pipeline"
SPEC = PL / "pipeline.yaml"
HW = "A15+B_hw1124"
HW_USD = "crab_simple__splay15_axis2p5in_body194lb_hw1124.usda"
HW_ENV = {"KRABBY_PLANT": HW, "KRABBY_LEG_GEOMETRY": "hw_2026_11_24", "KRABBY_HIP_ACTUATOR": "yh8_500",
          "KRABBY_HEX_SPAWN_Z": "0.940"}


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


@pytest.fixture(scope="module")
def RP():
    return _load(TOOLS / "realized_plant.py", "tp_realized_plant")


@pytest.fixture(scope="module")
def P():
    return _load(TP / "pipeline.py", "tp_pipeline")


@pytest.fixture(scope="module")
def PR(P):
    return P.PR()


@pytest.fixture(scope="module")
def S(P):
    return P.Spec(SPEC)


@pytest.fixture()
def H(S):
    """The Task 4 spec as an hw1124 spec (in memory: plant + the carry check that names it)."""
    h = copy.deepcopy(S)
    h.d["plant"] = HW
    h.d["carry_env"]["common"]["KRABBY_PLANT"] = HW
    return h


def _hw_environ(**over):
    env = {**HW_ENV, "KRABBY_HEX_USD_PATH": str(REPO / "assets/variants" / HW_USD)}
    env.update(over)
    return env


# ============================================================================== distill.sh
def _distill_dry(root: Path, tmp_path: Path):
    rel = TP.relative_to(REPO) / "distill.sh"
    dst = root / rel
    dst.parent.mkdir(parents=True)
    shutil.copy2(TP / "distill.sh", dst)
    spec_rel = (OMNI / "config/crab_hex/omni_student_spec.py").relative_to(REPO)
    (root / spec_rel).parent.mkdir(parents=True)
    shutil.copy2(OMNI / "config/crab_hex/omni_student_spec.py", root / spec_rel)
    envf, ck, ddc = tmp_path / "t.env", tmp_path / "model_1.pt", tmp_path / "ddc"
    envf.write_text("KRABBY_OMNI_PHASE=2a\nKRABBY_PLANT=A15+B\n")
    ck.write_bytes(b"x")
    ddc.mkdir()
    r = subprocess.run(["bash", str(dst), "--dry-run", "--name", "T", "--checkpoint", str(ck), "--env-file", str(envf),
                        "--seed", "19", "--iterations", "5"], capture_output=True, text=True, timeout=60,
                       env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "TP_DDC": str(ddc),
                            "PYTHONPATH": "/caller/should/not/matter"})
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def test_distill_sh_pins_its_own_checkout_pythonpath(tmp_path):
    root = tmp_path / "checkout"
    lines = _distill_dry(root, tmp_path)
    assert f"PYTHONPATH={root}/parkour/parkour_tasks:{root}/parkour" in lines, lines
    assert not any("/caller/should/not/matter" in ln for ln in lines)
    src = (TP / "distill.sh").read_text()
    assert 'PYTHONPATH="$PYP"' in src and "PYP=$R/parkour/parkour_tasks:$R/parkour" in src   # composed from $R, the script's root


# ============================================================================== the stamp
def test_stamp_keys_and_values_come_from_the_expanded_environment(RP, tmp_path):
    roots = {"parkour_tasks": "/w/pt", "parkour_isaaclab": "/w/pil", "scripts": "/w/sc"}
    st = RP.build(_hw_environ(), roots)
    assert list(st) == ["plant", "usd_path", "leg_geometry", "hip_actuator", "spawn_z", "import_roots"]
    assert st["plant"] == HW and st["leg_geometry"] == "hw_2026_11_24" and st["hip_actuator"] == "yh8_500"
    assert st["spawn_z"] == "0.940" and st["usd_path"].endswith(HW_USD)
    assert st["import_roots"] == roots and list(st["import_roots"]) == ["parkour_tasks", "parkour_isaaclab", "scripts"]
    legacy = RP.build({"KRABBY_OMNI_PHASE": "2a"}, roots)
    assert [legacy[k] for k in ("plant", "usd_path", "leg_geometry", "hip_actuator", "spawn_z")] == [None] * 5
    f = tmp_path / "params" / "realized_plant.json"
    assert RP.write_json(f, _hw_environ(), roots) == st
    assert json.loads(f.read_text()) == {"realized_plant": st}


def test_import_root_resolves_regular_and_namespace_packages(RP, tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    (a / "nspkg").mkdir(parents=True)
    (b / "nspkg").mkdir(parents=True)
    (a / "regpkg").mkdir()
    (a / "regpkg/__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(b))
    monkeypatch.syspath_prepend(str(a))
    assert RP.import_root("regpkg") == str((a / "regpkg").resolve())
    assert RP.import_root("nspkg") == str((a / "nspkg").resolve())      # the first portion: where submodules resolve
    assert RP.import_root("no_such_pkg_hw1124") is None
    real = RP.import_root("json")
    assert real == str(Path(json.__file__).resolve().parent)


def test_namespace_root_is_the_portion_its_code_came_from_not_kits_first_portion(RP, tmp_path, monkeypatch):
    """Kit puts ``extscache/<ext>/scripts`` first on sys.path; ``scripts.rsl_rl`` resolves from the checkout's
    ``parkour/scripts``. The stamp reports the checkout's portion (CHARTER 2026-11-26 12:19 follow-up)."""
    kit = tmp_path / "venv/lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-1/hwns"
    repo = tmp_path / "w/parkour/hwns"
    (kit).mkdir(parents=True)
    (repo / "rsl_hw").mkdir(parents=True)
    (repo / "rsl_hw/__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(repo.parent))
    monkeypatch.syspath_prepend(str(kit.parent))
    for k in [k for k in sys.modules if k == "hwns" or k.startswith("hwns.")]:
        monkeypatch.delitem(sys.modules, k)
    assert RP.import_root("hwns") == str(repo.resolve())                 # nothing loaded: first non-site portion
    import importlib
    importlib.import_module("hwns.rsl_hw")
    try:
        assert RP.import_root("hwns") == str(repo.resolve())             # loaded: the portion holding the submodule
        assert RP.namespace_portion("hwns", [str(kit), str(repo)]) == str(repo.resolve())
        assert RP.namespace_portion("nothing_loaded_ns", [str(kit)]) == str(kit.resolve())   # only site portions
        assert RP.namespace_portion("nothing_loaded_ns", []) is None
    finally:
        for k in [k for k in sys.modules if k == "hwns" or k.startswith("hwns.")]:
            sys.modules.pop(k, None)


def test_a_process_stamps_the_activated_environment_in_a_fresh_interpreter(RP):
    """The helper is Isaac-free and standard-library only: a bare ``-I`` interpreter loads it by path and stamps."""
    code = ("import importlib.util as u, json, sys; s = u.spec_from_file_location('rp', sys.argv[1]); m = u.module_from_spec(s);"
            "s.loader.exec_module(m); print(json.dumps(m.build()))")
    r = subprocess.run([sys.executable, "-I", "-c", code, str(TOOLS / "realized_plant.py")], capture_output=True,
                       text=True, timeout=60, env={**HW_ENV, "PATH": os.environ["PATH"]})
    assert r.returncode == 0, r.stderr
    st = json.loads(r.stdout)
    assert st["plant"] == HW and st["leg_geometry"] == "hw_2026_11_24" and set(st["import_roots"]) == {
        "parkour_tasks", "parkour_isaaclab", "scripts"}


def test_the_stamps_are_written_where_the_processes_are_launched():
    """train.py (params/realized_plant.json, after the env dump) and the eval harness (run_meta.realized_plant) both load
    the helper by path from THEIR checkout; the helper exists at that path."""
    helper = TOOLS / "realized_plant.py"
    assert helper.is_file()
    tr = (REPO / "parkour/scripts/rsl_rl/train.py").read_text()
    assert '"experiments", "tools", "realized_plant.py"' in tr
    assert tr.index('dump_yaml(os.path.join(log_dir, "params", "env.yaml")') < tr.index(
        '_write_realized_plant(os.path.join(log_dir, "params", "realized_plant.json"))') < tr.index("runner.learn(")
    ev = (TASKS / "crab_hex_forward_task/scripts/eval_crab_hex_gait.py").read_text()
    assert '"tools" / "realized_plant.py"' in ev and '"realized_plant": _rp_mod.build(),' in ev
    assert ev.index("_rp_mod.build()") > ev.index("run_meta = {") and ev.index("_rp_spec.loader.exec_module") < ev.index(
        "run_meta = {")


# ============================================================================== the plant check
def _meta(env=None, rp=None, usd=None):
    m = {"env_vars": env or {}}
    if rp is not None:
        m["realized_plant"] = rp
    if usd is not None:
        m["usd_path"] = usd
    return m


def test_plant_check_matrix(RP):
    hw_stamp = _meta(_hw_environ(), RP.build(_hw_environ(), {}), "/x/assets/variants/" + HW_USD)
    assert RP.plant_problems(hw_stamp, HW) == []
    # an older stamp (no realized_plant): the env_vars + spawned usd are read
    assert RP.plant_problems(_meta(_hw_environ(), usd="/x/" + HW_USD), HW) == []
    # a legacy stamp on the hw spec: plant, leg, hip, spawn and usd all mismatch
    legacy = _meta({"KRABBY_PLANT": "A15+B"}, usd="/x/assets/crab.usda")
    probs = RP.plant_problems(legacy, HW, "row")
    assert len(probs) == 5 and all(p.startswith("row: plant mismatch") for p in probs), probs
    # a launch that DROPPED the plant (default A15+B + the legacy leg) is the quiet failure: a mismatch, not a pass
    assert RP.plant_problems(_meta({}, RP.build({}, {}), "/x/assets/crab.usda"), HW)
    # a partial expansion (the plant named, the leg missing) is a mismatch too
    partial = _hw_environ()
    partial.pop("KRABBY_LEG_GEOMETRY")
    assert any("leg geometry" in p for p in RP.plant_problems(_meta(partial, usd="/x/" + HW_USD), HW))
    # a hw stamp on the legacy spec
    assert RP.plant_problems(hw_stamp, "A15+B")
    # every recorded legacy stamp shape still matches the legacy spec: no plant info / plant named / 350 lb / 194 lb usd
    for m in (_meta({}), _meta({"KRABBY_PLANT": "A15+B"}, usd="/x/assets/crab.usda"),
              _meta({}, usd="/x/assets/variants/crab_simple__splay15_axis2p5in.usda"),
              _meta({"KRABBY_PLANT": "A15+B"}, RP.build({"KRABBY_PLANT": "A15+B"}, {}), "/x/crab.usda"),
              _meta({"KRABBY_HEX_USD_PATH": "<default>"}, usd="<unknown>")):
        assert RP.plant_problems(m, "A15+B") == [], m
    # spawn z compared numerically
    assert RP.plant_problems(_meta(_hw_environ(KRABBY_HEX_SPAWN_Z="0.94"), usd="/x/" + HW_USD), HW) == []
    assert any("spawn z" in p for p in RP.plant_problems(_meta(_hw_environ(KRABBY_HEX_SPAWN_Z="1.085"), usd="/x/" + HW_USD), HW))


def test_stamp_directory_check_needs_a_run_meta(RP, tmp_path):
    assert RP.stamp_plant_problems(tmp_path, HW) == []                       # a driver run dir: no run_meta, not this check's
    (tmp_path / "run_meta.json").write_text(json.dumps(_meta({"KRABBY_PLANT": "A15+B"})))
    assert RP.stamp_plant_problems(tmp_path, HW, "lab") and RP.stamp_plant_problems(tmp_path, "A15+B") == []


# ============================================================================== plant env, facts
def test_plant_env_is_empty_for_the_main_plant_and_full_for_hw(RP):
    assert RP.plant_env("A15+B") == {} and RP.plant_env(None) == {} and RP.plant_extra_env("A15+B") == {}
    env = RP.plant_env(HW)
    assert {k: v for k, v in env.items() if k != "KRABBY_HEX_USD_PATH"} == HW_ENV
    assert env["KRABBY_HEX_USD_PATH"] == str(REPO / "assets/variants" / HW_USD)
    assert RP.plant_extra_env(HW) == {k: v for k, v in HW_ENV.items() if k != "KRABBY_PLANT"}
    with RP.applied(HW) as added:
        assert os.environ["KRABBY_LEG_GEOMETRY"] == "hw_2026_11_24" and set(added) == set(env)
    assert "KRABBY_LEG_GEOMETRY" not in os.environ and "KRABBY_PLANT" not in os.environ


def test_plant_facts_legacy_unchanged_hw_from_the_usd_and_dimensions(RP):
    assert RP.robot_kg("A15+B") == 230.06 and RP.robot_kg(None) == 230.06
    assert RP.robot_kg(HW) == 159.30                                           # re-summed from the USD
    usd = REPO / "assets/variants" / HW_USD
    assert abs(RP.usd_mass_kg(usd) - 159.3016) < 1e-3
    assert RP.robot_kg("A15+B_350lb") == 230.06                                # the legacy body, summed: same number
    leg = RP.actuator_rating("A15+B")
    assert (leg["hip"]["force_n"], leg["hip"]["speed_m_s"], leg["hip"]["self_lock_n"]) == (2000.0, 0.028, 2800.0)
    assert (leg["knee"]["force_n"], leg["knee"]["speed_m_s"], leg["knee"]["self_lock_n"]) == (500.0, 0.033, 4500.0)
    hw = RP.actuator_rating(HW)
    assert (hw["hip"]["force_n"], hw["hip"]["speed_m_s"]) == (500.0, 0.0266)
    assert (hw["knee"]["force_n"], hw["knee"]["speed_m_s"]) == (500.0, 0.0335)
    assert hw["hip"]["self_lock_n"] == 4500.0
    assert RP.effort_caps_nm() == {"hip": 1000.0, "knee": 400.0}


# ============================================================================== pipeline: gen / env / expect
def test_gen_for_the_task4_spec_is_byte_identical_and_carries_no_hw_key(P, S):
    for run in ("R18", "F19", "dry"):
        assert P.gen(S, run, check=True) == [], run
        for rel, text in P.gen_files(S, run).items():
            assert "hw_2026_11_24" not in text and "KRABBY_HEX_SPAWN_Z" not in text and "yh8_500" not in text, rel


def test_gen_for_an_hw_spec_runs_and_leaves_the_checkout_path_out(P, H):
    """Before: ``gen`` raised on KRABBY_HEX_USD_PATH = <checkout>/assets/... (a launcher env file may carry no checkout
    path). The plant's own usd path is derived from KRABBY_PLANT at activation, so the file omits it."""
    files = P.gen_files(H, "F19")
    for rel, text in files.items():
        assert str(REPO) not in text and "/home/" not in text and "KRABBY_HEX_USD_PATH" not in text, rel
        if rel.endswith(".env") and not rel.startswith("envs/levels/") and ".train." not in rel:
            kv = dict(ln.split("=", 1) for ln in text.splitlines())
            assert kv["KRABBY_PLANT"] == HW, rel
            if ".distill." in rel or rel.count(".") == 1 or kv.get("KRABBY_LEG_GEOMETRY"):
                assert {k: kv[k] for k in HW_ENV} == HW_ENV, rel
    assert P.validate_generated(H, "F19") == []
    # a path inside the checkout that is NOT the plant's own usd is still refused
    with pytest.raises(ValueError, match="KRABBY_B"):
        P.launcher_env_text({"KRABBY_B": str(REPO / "parkour/x.npz")}, "x.env", HW)
    # ... and a legacy plant exempts nothing
    with pytest.raises(ValueError, match="KRABBY_HEX_USD_PATH"):
        P.launcher_env_text({"KRABBY_HEX_USD_PATH": str(REPO / "assets/crab.usda")}, "x.env", "A15+B")


def _ctx_for(P, H, tmp_path, sid="p2a", fam="suite"):
    """A minimal ctx for ``expect_for``: the generated env file of ``sid`` on disk, the plan entry that names it."""
    files = P.gen_files(H, "F19")
    for rel, text in files.items():
        if rel.startswith("envs/"):
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_text(text)
    pe = json.loads(files["plan.json"])["stages"][sid]
    return types.SimpleNamespace(plan={"stages": {sid: pe}}, spec=H, env_file=lambda rel: tmp_path / rel,
                                 pin=lambda: {"code_sha": "c", "eval_sha": "e"}), files


def _write_stamp(d: Path, env: dict, rp: dict, usd: str):
    d.mkdir(parents=True)
    (d / "run_meta.json").write_text(json.dumps({"env_vars": env, "realized_plant": rp, "usd_path": usd}))
    (d / "scenario_metrics.json").write_text("{}")
    (d / "summary.md").write_text("")
    (d / "raw").mkdir()
    (d / "tp_row.json").write_text("{}")
    (d / "code_state.json").write_text(json.dumps({"code_sha": "c", "eval_sha": "e", "dirty": "False"}))


def test_a_hw_row_matches_the_composed_env_key_for_key_and_a_dropped_plant_is_invalid(P, H, RP, tmp_path):
    sid = "p2a"
    ctx, files = _ctx_for(P, H, tmp_path / "gen", sid)
    fam = next(iter(json.loads(files["plan.json"])["stages"][sid]["row_env"]))
    exp = P.expect_for(ctx, sid, {"family": fam, "key": "k"}, source="row", head={"sha256": None})
    exp["ckpt_sha"], exp["trained"], exp["level_kg"] = None, None, None
    assert exp["plant"] == HW and exp["env"]["KRABBY_HEX_USD_PATH"].endswith(HW_USD)
    assert exp["env"]["KRABBY_LEG_GEOMETRY"] == "hw_2026_11_24" and exp["env"]["KRABBY_HIP_ACTUATOR"] == "yh8_500"
    # the row process records the POST-activation env: the file's keys + the plant's usd (which activation derived)
    post = dict(exp["env"])
    usd = post["KRABBY_HEX_USD_PATH"]
    del exp["level_kg"]
    good = tmp_path / "good"
    _write_stamp(good, post, RP.build(post, {}), usd)
    assert P.GR.stamp_problems(good, exp) == []
    # the same row with the plant dropped (legacy leg, default plant, crab.usda): INVALID on the plant AND the env compare
    legacy_env = {k: v for k, v in post.items() if k not in HW_ENV and k != "KRABBY_HEX_USD_PATH"}
    bad = tmp_path / "bad"
    _write_stamp(bad, legacy_env, RP.build(legacy_env, {}), str(REPO / "assets/crab.usda"))
    probs = P.GR.stamp_problems(bad, exp)
    assert any("plant mismatch" in p for p in probs) and any("env_vars differ" in p for p in probs), probs
    # the usd path is compared by file name (a stamp read from another checkout of the same plant is still the plant)
    moved = tmp_path / "moved"
    other = dict(post, KRABBY_HEX_USD_PATH="/elsewhere/assets/variants/" + HW_USD)
    _write_stamp(moved, other, RP.build(other, {}), other["KRABBY_HEX_USD_PATH"])
    assert P.GR.stamp_problems(moved, exp) == []


def test_expect_for_adds_nothing_for_the_legacy_plant(P, S, tmp_path):
    """Legacy: no usd added to the composed env, ``plant`` named for the (lenient) stamp check."""
    files = P.gen_files(S, "F19")
    for rel, text in files.items():
        if rel.startswith("envs/"):
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_text(text)
    pe = json.loads(files["plan.json"])["stages"]["p2a"]
    ctx = types.SimpleNamespace(plan={"stages": {"p2a": pe}}, spec=S, env_file=lambda rel: tmp_path / rel,
                                pin=lambda: {})
    fam = next(iter(pe["row_env"]))
    exp = P.expect_for(ctx, "p2a", {"family": fam, "key": "k"}, source="row", head={"sha256": None})
    assert exp["plant"] == "A15+B"
    assert exp["env"] == P.L.read_env_file(tmp_path / pe["row_env"][fam])      # exactly the file: nothing added
    assert not [k for k in exp["env"] if k in HW_ENV and k != "KRABBY_PLANT"] and "KRABBY_HEX_USD_PATH" not in exp["env"]


# ============================================================================== pipeline: runtime children, SN_PLANT
def _env_probe(rt):
    rc, out = rt.capture([sys.executable, "-c", "import os, json; print(json.dumps({k: v for k, v in os.environ.items() "
                          "if k.startswith(('KRABBY_', 'SN_'))}))"])
    assert rc == 0
    return json.loads(out)


def test_reader_children_carry_the_spec_plant_and_a_legacy_spec_carries_none(P, RP, S, H, tmp_path, monkeypatch):
    monkeypatch.setenv("KRABBY_STRAY", "1")
    monkeypatch.setenv("SN_WALKER_X", "1")
    hw = _env_probe(P.Runtime(tmp_path / "l.log", plant_env=RP.plant_env(HW)))
    assert hw == RP.plant_env(HW)                                              # clean_env strips the stray, the plant stays
    assert _env_probe(P.Runtime(tmp_path / "l2.log")) == {}
    assert _env_probe(P.Runtime(tmp_path / "l3.log", plant_env=RP.plant_env("A15+B"))) == {}
    # the queue builds its Runtime from the spec's plant (a Ctx writes nothing on construction)
    assert P.Ctx(H, "dry").rt.plant_env == RP.plant_env(HW) and P.Ctx(S, "dry").rt.plant_env == {}
    # an explicit env of the call wins over the plant's (the launchers' own composition is never overridden)
    rt = P.Runtime(tmp_path / "l4.log", plant_env=RP.plant_env(HW))
    rc, out = rt.capture([sys.executable, "-c", "import os; print(os.environ['KRABBY_PLANT'])"],
                         env={"KRABBY_PLANT": "A15+B"})
    assert out.strip() == "A15+B"


def test_stand_stages_carry_the_plant_to_the_dagger_trainers(P, H, S):
    """SN_PLANT reaches the DAgger trainers on a non-main plant (sn_dagger_spec.PLANT reads it; default A15+B); a legacy
    spec's stand env is exactly as before."""
    for spec, want in ((H, {"SN_PLANT": HW}), (S, {})):
        q = P.Queue.__new__(P.Queue)
        q.spec = spec
        q.ctx = types.SimpleNamespace(run="F19", dir=Path("/d"), head=lambda sid: {
            "ckpt": "/c/model_1.pt", "sha256": "x", "driver_stamp": "/d/stamp"})
        q.tstar = lambda: {"stage": "p3b"}
        ref = next(s for s in spec.d["stages"] if s.get("walker") == "bundled_s1")["id"]
        ts = next(s for s in spec.d["stages"] if s.get("walker") == "tstar" and s["kind"] == "dagger_sn")["id"]
        for sid in (ref, ts):
            env = q.walker_spec_env(sid)
            assert env["P2_REANCHOR"] == "1"
            assert {k: v for k, v in env.items() if k == "SN_PLANT"} == want, (spec.d["plant"], sid, env)
        assert "SN_WALKER_SPEC" in q.walker_spec_env(ts) and "SN_WALKER_SPEC" not in q.walker_spec_env(ref)


# ============================================================================== lock
def test_lock_pins_the_hw_files_and_a_legacy_lock_is_unchanged(P, S, H):
    leg = {P.L.rel(p) for p in P.lock_files(S)}
    hw = {P.L.rel(p) for p in P.lock_files(H)}
    base = "parkour/parkour_tasks/parkour_tasks/"
    extra = hw - leg
    assert extra == {"assets/variants/" + HW_USD,
                     base + "crab_hex_omni_task/experiments/2026-10-13_stand_height/facts_hw1124.json",
                     base + "crab_hex_forward_task/mdp/crab_hex_dimensions.py",
                     base + "crab_hex_forward_task/mdp/crab_hex_linkage.py",
                     base + "crab_hex_forward_task/config/crab_hex/crab_hex_phases.py",
                     base + "crab_hex_omni_task/experiments/tools/realized_plant.py"}, extra
    assert leg <= hw
    # legacy: exactly the committed lock's file set (plus nothing of the hw plant), crab.usda and facts.json pinned as before
    committed = set(json.loads((PL / "pipeline.lock.json").read_text())["files"])
    assert not (leg - committed), leg - committed
    assert "assets/crab.usda" in leg and any(f.endswith("2026-10-13_stand_height/facts.json") for f in leg)
    assert not any(f.endswith(("facts_hw1124.json", HW_USD, "realized_plant.py")) for f in leg)


def test_lock_tolerates_a_spec_without_bundled_s1(P, S, H):
    legacy = {P.L.rel(p) for p in P.lock_files(S)}
    s1 = S.d["bundled_s1"]["ckpt"]
    assert any(f.endswith(s1) for f in legacy)                                # the legacy spec still pins its S1 head
    for spec in (S, H):
        nb = copy.deepcopy(spec)
        nb.d.pop("bundled_s1")
        got = {P.L.rel(p) for p in P.lock_files(nb)}                          # no KeyError
        assert got == {P.L.rel(p) for p in P.lock_files(spec)} - {P.L.rel(P.L.REPO / s1)}


# ============================================================================== payload_read
LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")


def _actuator_stamp(d: Path, *, rp=None, env=None, usd=None, steps=20):
    """A stamp with one raw episode: 12 pitch joints (hip, knee), constant torque, zero-ish pose."""
    d.mkdir(parents=True)
    names = [f"{leg}_Hip_Femur_RevoluteJoint" for leg in LEGS] + [f"{leg}_Femur_Tibia_RevoluteJoint" for leg in LEGS]
    meta = {"joint_names": names, "env_vars": env or {}}
    if rp is not None:
        meta["realized_plant"] = rp
    if usd:
        meta["usd_path"] = usd
    (d / "run_meta.json").write_text(json.dumps(meta))
    (d / "raw").mkdir()
    tau = np.zeros((steps, 12))
    tau[:, :6] = 990.0                                                          # >= 0.98 x the 1000 N m hip cap
    tau[:, 6:] = 100.0
    np.savez(d / "raw" / "episode_000.npz", done=np.zeros(steps, bool), applied_torque=tau,
             joint_pos=np.zeros((steps, 12)), foot_force_norm=np.full((steps, 6), 100.0))
    return d


class _FakeKin:
    SIDE = np.ones(6)

    def rod_forces(self, th, tk, tau_h, tau_k):
        return np.full(th.shape, 1000.0), np.full(th.shape, 100.0)


class _BoomKin(_FakeKin):
    def rod_forces(self, *a):
        raise ValueError("unreadable pose range")


def test_payload_read_legacy_output_is_unchanged(PR, P, S, tmp_path, monkeypatch):
    monkeypatch.setattr(P.L, "SPEC_PLANT", "A15+B")
    P.L.configure(S.d)
    monkeypatch.setattr(PR, "sh_kin", lambda plant=None: _FakeKin())
    a = PR.actuator_load(_actuator_stamp(tmp_path / "s", env={"KRABBY_PLANT": "A15+B"}), 90.0)
    assert a["available"] and "plant_facts" not in a and "rod_force_errors" not in a
    assert a["rod_force_n"]["hip"] == {"p50": 1000.0, "p90": 1000.0, "rated": 2000.0, "self_lock": 2800.0}
    assert a["rod_force_n"]["knee"] == {"p50": 100.0, "p90": 100.0, "rated": 500.0, "self_lock": 4500.0}
    assert a["cap_share"] == {"hip": 1.0, "knee": 0.0}
    assert abs(a["sum_foot_force_ratio"] - 600.0 / ((230.06 + 90.0) * 9.81)) < 1e-12
    assert "(230 + L) g" in a["sum_foot_force_note"]
    assert PR.plant_facts("A15+B") == {"plant": "A15+B", "legacy": True, "robot_kg": 230.06,
                                       "cap_nm": {"hip": 1000.0, "knee": 400.0}, "rated_n": {"hip": 2000.0, "knee": 500.0},
                                       "self_lock_n": {"hip": 2800.0, "knee": 4500.0}, "rated_speed_m_s": None}
    assert (PR.ROBOT_KG, PR.RATED_N, PR.SELF_LOCK_N, PR.CAP_NM) == (230.06, {"hip": 2000.0, "knee": 500.0},
                                                                   {"hip": 2800.0, "knee": 4500.0},
                                                                   {"hip": 1000.0, "knee": 400.0})


def test_payload_read_takes_mass_and_rating_from_the_hw_plant(PR, RP, tmp_path, monkeypatch):
    monkeypatch.setattr(PR, "sh_kin", lambda plant=None: _FakeKin())
    env = _hw_environ()
    a = PR.actuator_load(_actuator_stamp(tmp_path / "s", rp=RP.build(env, {}), env=env, usd="/x/" + HW_USD), 90.0, HW)
    assert a["available"]
    assert a["rod_force_n"]["hip"]["rated"] == 500.0 and a["rod_force_n"]["hip"]["self_lock"] == 4500.0
    assert a["rod_force_n"]["knee"]["rated"] == 500.0
    assert abs(a["sum_foot_force_ratio"] - 600.0 / ((159.3 + 90.0) * 9.81)) < 1e-12
    assert "(159.3 + L) g" in a["sum_foot_force_note"]
    assert a["plant_facts"] == {"plant": HW, "robot_kg": 159.3,
                                "rated_n": {"hip": 500.0, "knee": 500.0},
                                "rated_speed_m_s": {"hip": 0.0266, "knee": 0.0335},
                                "cap_nm": {"hip": 1000.0, "knee": 400.0},
                                "self_lock_n": {"hip": 4500.0, "knee": 4500.0}}


def test_payload_read_refuses_a_stamp_of_another_plant(PR, tmp_path):
    legacy = _actuator_stamp(tmp_path / "s", env={"KRABBY_PLANT": "A15+B"}, usd="/x/assets/crab.usda")
    a = PR.actuator_load(legacy, 0.0, HW)
    assert a["available"] is False and "INVALID" in a["why"] and any("plant mismatch" in p for p in a["invalid"])
    lv = PR.level_reads({"suite@1": legacy}, {"lines": [{"id": "p3a.stable90.survival.fwd.es1", "line": 0.9,
                                                         "direction": ">="}]}, plant=HW)
    assert lv["stable"] is False and lv["failed"] == ["INVALID: plant"] and lv["invalid"]


def test_rod_force_exceptions_are_counted_not_swallowed(PR, tmp_path, monkeypatch):
    monkeypatch.setattr(PR, "sh_kin", lambda plant=None: _BoomKin())
    a = PR.actuator_load(_actuator_stamp(tmp_path / "s"), 0.0, "A15+B")
    assert a["available"] and a["rod_force_errors"] == {"episodes_failed": 1, "episodes_read": 1,
                                                        "first": "ValueError: unreadable pose range"}
    assert a["rod_force_n"]["hip"]["p50"] is None


def test_sh_kin_is_imported_under_the_spec_plant_and_the_environment_is_restored(PR, P, S, monkeypatch):
    P.L.configure(S.d)
    for k in HW_ENV:
        monkeypatch.delenv(k, raising=False)
    hw = PR.sh_kin(HW)
    leg = PR.sh_kin("A15+B")
    assert hw.HW_LEG is True and hw.H_SETTLED == 0.9134 and hw.HIP_FORCE_N == 500.0 and hw.HIP_SPEED_M_S == 0.0266
    assert leg.HW_LEG is False and leg.H_SETTLED == 1.064 and leg.HIP_FORCE_N == 2000.0 and leg.HIP_SPEED_M_S == 0.028
    assert "KRABBY_LEG_GEOMETRY" not in os.environ and "KRABBY_PLANT" not in os.environ
    assert leg is sys.modules["tp_sh_kin"] and hw is not leg and PR.sh_kin(HW) is hw    # cached per plant


# ============================================================================== report
def test_report_refuses_a_stamp_of_another_plant_and_names_the_hw_robot(P, RP, S, tmp_path):
    rep = _load(TP / "report.py", "tp_report")
    R = rep.Report(SPEC, "F19")
    st_hw = tmp_path / "hw"
    st_hw.mkdir()
    (st_hw / "run_meta.json").write_text(json.dumps(_meta(_hw_environ(), usd="/x/" + HW_USD)))
    st_leg = tmp_path / "leg"
    st_leg.mkdir()
    (st_leg / "run_meta.json").write_text(json.dumps(_meta({"KRABBY_PLANT": "A15+B"}, usd="/x/crab.usda")))
    # the legacy spec reads the legacy stamp, refuses the hw one
    assert "unreadable" not in R.get(rep.run_meta, st_leg) and "INVALID plant" in R.get(rep.run_meta, st_hw)["unreadable"]
    # an hw spec reads the hw stamp, refuses the legacy one
    R.spec.d["plant"] = HW
    R.memo.clear()
    R._plant_memo.clear()
    assert "unreadable" not in R.get(rep.run_meta, st_hw) and "INVALID plant" in R.get(rep.run_meta, st_leg)["unreadable"]
    assert rep.reconciliation_items("A15+B") is rep.RECONCILIATION
    items = rep.reconciliation_items(HW)
    assert "159.3 kg" in items[0] and "500 N @ 26.6 mm/s" in items[1] and "500 N @ 33.5 mm/s" in items[1]
