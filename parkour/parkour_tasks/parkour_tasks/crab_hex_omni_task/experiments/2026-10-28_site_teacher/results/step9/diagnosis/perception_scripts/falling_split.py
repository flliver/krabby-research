"""Report-only decomposition of gate-d saliency contrast (CPU): falling vs pre-fall hazard states, scan vs patch
saliency, flat-counterfactual vs the suite reference.  Uses probes.py's own definitions (imported, not copied).

    falling_split.py OUT_JSON CACHE_DIR  name=ckpt=suite_bank ...  --rows name:kind:label:bank_dir ...
"""
import sys
sys.dont_write_bytecode = True
import importlib.util, json
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(16)
SCRIPTS = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/"
               "parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/scripts")
spec = importlib.util.spec_from_file_location("site_teacher_probes", str(SCRIPTS / "probes.py"))
P = importlib.util.module_from_spec(spec); sys.modules["site_teacher_probes"] = P; spec.loader.exec_module(P)
TL, AT = P.TL, P.AT
OL = TL.obs_layout()
DT = 0.02


def block_saliency(actor, est, layout, x, batch=512):
    """(n, k) |grad| sums per terrain sub-block (scan, foot_patches if v2)."""
    sl = OL.block_slices(layout.name)
    names = [n for n in ("scan", "foot_patches") if n in sl]
    out = []
    for i in range(0, x.shape[0], batch):
        xb = x[i:i + batch].clone().requires_grad_(True)
        a = TL.eval_forward(actor, est, layout, xb)
        s = torch.zeros(xb.shape[0], len(names), dtype=torch.float64)
        for d in range(a.shape[1]):
            (g,) = torch.autograd.grad(a[:, d].sum(), xb, retain_graph=d < a.shape[1] - 1)
            for j, n in enumerate(names):
                s[:, j] += g[:, sl[n]].abs().sum(1).double()
        out.append(s.numpy())
    return names, np.concatenate(out)


def flat_cf(actor, est, layout, bank, x):
    fv = OL.flat_reading(torch.as_tensor(np.asarray(bank["scan_z"], np.float32)),
                         torch.as_tensor(np.asarray(bank["level_root"], np.float32)), layout.name)
    return P.flat_counterfactual(actor, est, layout, x, fv)


def mean_or_none(v):
    return float(np.mean(v)) if len(v) else None


def main():
    out_json, cache = Path(sys.argv[1]), Path(sys.argv[2])
    cache.mkdir(parents=True, exist_ok=True)
    args = sys.argv[3:]
    k = args.index("--rows")
    teachers = {}
    for t in args[:k]:
        name, ck, suite = t.split("=")
        teachers[name] = (Path(ck), Path(suite))
    rows = [r.split(":", 3) for r in args[k + 1:]]
    res = {"definitions": {"falling_1s": "hazard state of an env whose episode ends in crab_failure, t >= fail_t - 1.0 s",
                           "falling_2s": "same with 2.0 s", "pre_fall": "hazard state with t < fail_t - 2 s or env never fails",
                           "contrast": "probes.contrast (phase-matched, w = subset's own hazard bin shares) vs the suite moving no-hazard pool",
                           "cf_ratio": "mean flat-counterfactual ||a - a_flat|| on the subset / on the suite moving pool"},
           "teachers": {}, "rows": []}
    models, refs = {}, {}
    for name, (ck, suite) in teachers.items():
        actor, est, layout = TL.load(ck)
        for p in (*actor.parameters(), *est.parameters()):
            p.requires_grad_(False)
        models[name] = (actor, est, layout)
        cf_path = cache / f"ref_{name}.npz"
        if cf_path.is_file():
            z = np.load(cf_path); refs[name] = {kk: z[kk] for kk in z.files}
        else:
            rb = P.load_bank(suite)
            mov = P.moving_mask(rb)       # the suite layers carry no site raster: every state is no-hazard
            rx = torch.as_tensor(np.asarray(rb["obs"], np.float32))[mov]
            names, BS = block_saliency(actor, est, layout, rx)
            sub = {kk: (v[mov] if hasattr(v, "shape") and v.shape[:1] == mov.shape else v) for kk, v in rb.items()}
            cf = flat_cf(actor, est, layout, sub, rx)
            refs[name] = {"S": BS.sum(1), "BS": BS, "bins": P.phase_bins(rb["foot_force"])[mov], "cf": cf}
            np.savez(cf_path, **refs[name])
        res["teachers"][name] = {"ckpt": str(ck), "suite_bank": str(suite), "layout": layout.name,
                                 "n_ref": int(len(refs[name]["S"])), "ref_S_mean": float(refs[name]["S"].mean()),
                                 "ref_cf_mean": float(refs[name]["cf"].mean()),
                                 "ref_block_S_mean": refs[name]["BS"].mean(0).tolist()}
        print("REF", name, res["teachers"][name], flush=True)
    for name, kind, label, bank_dir in rows:
        actor, est, layout = models[name]
        ref = refs[name]
        bank = P.load_bank(Path(bank_dir))
        R = AT.Raster.from_dump(Path(bank_dir) / "layers.npz")
        x = torch.as_tensor(np.asarray(bank["obs"], np.float32))
        cls, dist = P.gate_d_classes(bank, kind, R)
        bins = P.phase_bins(bank["foot_force"])
        names, BS = block_saliency(actor, est, layout, x)
        S = BS.sum(1)
        cf = flat_cf(actor, est, layout, bank, x)
        # failure times from the crash recorder (one episode per env: waves 1, frozen after done)
        fail_t = {}
        n_env = 0
        for f in sorted(Path(bank_dir).glob("crash_w*.npz")):
            w = int(f.stem.split("_w")[1])
            with np.load(f) as z:
                cf_ = z["term_crab_failure"]; dn = z["done"]
            n_env = max(n_env, cf_.shape[1])
            for e in range(cf_.shape[1]):
                idx = np.flatnonzero(cf_[:, e])
                d_idx = np.flatnonzero(dn[:, e])
                fail_t[(w, e)] = (int(idx[0]) if len(idx) else None, int(d_idx[0]) if len(d_idx) else None)
        wave = np.asarray(bank.get("wave", np.zeros(len(x), int)))
        env = np.asarray(bank["env_index"]); t = np.asarray(bank["t"])
        ft = np.array([fail_t.get((int(wv), int(e)), (None, None))[0] if fail_t.get((int(wv), int(e)), (None, None))[0] is not None else 10**9
                       for wv, e in zip(wave, env)])
        n_fail_env = sum(1 for v in fail_t.values() if v[0] is not None)
        haz = cls == 1
        fall1 = haz & (t >= ft - int(1.0 / DT)) & (ft < 10**9)
        fall2 = haz & (t >= ft - int(2.0 / DT)) & (ft < 10**9)
        pre = haz & ~fall2
        on_cell = haz & (dist <= 1e-9)
        near = haz & (dist > 1e-9)

        def con(mask, Svec=S, refS=ref["S"]):
            c = P.contrast(Svec, np.where(mask, 1, -1), bins, refS, ref["bins"])
            return {"n": c["n_hazard"], "contrast": c.get("contrast"),
                    "bins": {b: {kk: c["bins"][b].get(kk) for kk in ("w", "mean_hazard", "mean_ref")} for b in c["bins"]}}

        rec = {"teacher": name, "kind": kind, "row": label, "bank": bank_dir, "n_states": int(len(x)),
               "n_moving": int(P.moving_mask(bank).sum()), "n_env": n_env, "n_env_crab_failure": n_fail_env,
               "n_hazard": int(haz.sum()), "n_hazard_falling_1s": int(fall1.sum()), "n_hazard_falling_2s": int(fall2.sum()),
               "n_hazard_on_cell": int(on_cell.sum()),
               "contrast": {"all": con(haz), "falling_1s": con(fall1), "falling_2s": con(fall2), "pre_fall": con(pre),
                            "foot_on_hazard_cell": con(on_cell), "hazard_0_to_0p5m": con(near)},
               "block_contrast": {}, "cf": {}}
        for j, bn in enumerate(names):
            rec["block_contrast"][bn] = {"all": con(haz, BS[:, j], ref["BS"][:, j])["contrast"],
                                         "pre_fall": con(pre, BS[:, j], ref["BS"][:, j])["contrast"],
                                         "hazard_mean": mean_or_none(BS[haz, j]), "ref_mean": float(ref["BS"][:, j].mean())}
        refcf = float(ref["cf"].mean())
        far = cls == 0
        for lab, m in (("hazard", haz), ("falling_2s", fall2), ("pre_fall", pre), ("within_row_far", far)):
            v = cf[m]
            rec["cf"][lab] = {"n": int(m.sum()), "mean": mean_or_none(v),
                              "median": float(np.median(v)) if len(v) else None,
                              "ratio_to_suite": (float(v.mean()) / refcf) if len(v) else None}
        rec["cf"]["suite_ref_mean"] = refcf
        res["rows"].append(rec)
        print("ROW", name, label, "haz", rec["n_hazard"], "fall2", rec["n_hazard_falling_2s"],
              "c_all %.3f" % (rec["contrast"]["all"]["contrast"] or np.nan),
              "c_pre", rec["contrast"]["pre_fall"]["contrast"], "c_fall2", rec["contrast"]["falling_2s"]["contrast"],
              "blocks", {b: round(v["all"], 3) for b, v in rec["block_contrast"].items() if v["all"]},
              "cf haz/suite", rec["cf"]["hazard"]["ratio_to_suite"], flush=True)
        out_json.write_text(json.dumps(res, indent=1, default=float))
    out_json.write_text(json.dumps(res, indent=1, default=float))
    print("DONE", out_json)


if __name__ == "__main__":
    main()
