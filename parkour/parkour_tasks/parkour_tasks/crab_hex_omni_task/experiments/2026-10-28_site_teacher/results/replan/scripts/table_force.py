"""Print probe_force.json tables (rows pilot es1 / T* es1 / T* es2)."""
import json
from pathlib import Path

J = json.loads((Path(__file__).resolve().parents[1] / "probe_force.json").read_text())
R = J["rows"]
L = list(R)
f2 = lambda x: "-" if x is None else f"{x:.2f}"
f3 = lambda x: "-" if x is None else f"{x:.3f}"


def tri(fn):
    return " / ".join(fn(R[k]) for k in L)


print("dose", json.dumps(J["dose"], indent=0))
for k in L:
    r = R[k]
    print(k, "n_live", r["n_live"], "crash_steps", r["crash_steps"], "bodies/step", f2(r["bodies_per_crash_step"]),
          "rc_lb", r["reward_collision_lb_links_at_crash_steps"])
    print("  force", r["force_crash_bodysteps"])
    print("  band share bodysteps", {b: f3(v) for b, v in r["force_band_share_of_bodysteps"].items()})
    print("  penalty share by band", {b: (f3(v["A"]), f3(v["B"]), f3(v["Bcap"])) for b, v in r["share_of_penalty_by_band"].items()})
    print("  by group", {g: (f3(v["A"]), f3(v["B"]), v["force_p50"]) for g, v in r["share_of_penalty_by_body_group"].items()})
    print("  vn crash", r["vn_root_at_crash_steps"], "\n  vn pre2s", r["vn_root_2s_before_first_crash"],
          "\n  ttc crash", r["ttc_at_crash_steps"])
    print("  exposure", json.dumps(r["exposure"]))
print()
print("RUNS")
for k in L:
    ru = R[k]["runs"]
    print(k, "n", ru["n_runs"], "dur", ru["dur_s"], "fmax", ru["fmax_N"])
    for cn in ("brush_lt0.5s", "mid_0.5-2s", "push_ge2s"):
        c = ru[cn]
        print(f"  {cn}: n {c['n']} time-share {f3(c['share_of_crash_time'])} fmax p50 {c['fmax_N'].get('p50')}"
              f" fmed p50 {c['fmed_N'].get('p50')}")
        for dn in ("A_0.5", "A_2.0", "B_1x", "B_4x", "Bcap_1x", "Bcap_4x", "Croot_k2", "Clink_k1", "Cttc_q1"):
            d = c[dn]
            s = d["per_s_in_run"]
            t = d["total_per_run"]
            pre = d.get("pre2s_total", {})
            print(f"     {dn:10s} per_s p10/50/90 {f2(s.get('p10'))}/{f2(s.get('p50'))}/{f2(s.get('p90'))}"
                  f"  total/run p50 {f2(t.get('p50'))} mean {f2(t.get('mean'))}"
                  + (f"  pre2s mean {f2(pre.get('mean'))}" if pre else ""))
    print("  mass share push runs:", {dn: f3(v["push_ge2s"]) for dn, v in ru["penalty_mass_share"].items()
                                     if dn in ("A_0.5", "B_1x", "Bcap_1x", "Croot_k2", "Clink_k1", "Cttc_q1")})
    print("  mass share brush runs:", {dn: f3(v["brush_lt0.5s"]) for dn, v in ru["penalty_mass_share"].items()
                                      if dn in ("A_0.5", "B_1x", "Bcap_1x", "Croot_k2", "Clink_k1", "Cttc_q1")})
print()
print("PAYOFF stop - push (moving holds, crash steps)")
keys = ["A_0.5", "A_1.0", "A_2.0", "B_1x", "B_2x", "B_4x", "Bcap_1x", "Bcap_2x", "Bcap_4x", "Croot_k1", "Croot_k2",
        "Croot_k4", "Croot_k8", "CrootP_k2", "Clink_k1", "Clink_k2", "Clink_k4", "Cttc_q0.5", "Cttc_q1", "Cttc_q2"]
for sub in ("GB_on:all", "off:all", "GB_on:GB_uncovered", "off:GB_uncovered", "GB_on:f_ge500", "off:f_ge500",
            "off:f_500_600", "off:f_lt150", "precontact:GB_on", "precontact:off", "turn:GB_on", "turn:off"):
    print(sub, "n", tri(lambda r: str(r["payoff"][sub].get("n"))),
          "no-term", tri(lambda r: f2(r["payoff"][sub].get("stop_minus_push_no_term",
                                                          r["payoff"][sub].get("stop_minus_continue_no_term")))))
    for dn in keys:
        def g(r):
            d = r["payoff"][sub].get(dn)
            if d is None:
                return "-"
            v = d.get("stop_minus_push", d.get("stop_minus_continue"))
            sh = d.get("share_stop_beats_push", d.get("share_stop_beats_continue"))
            return f"{v:+.2f}(pen {d['pen_per_s']:.2f}" + (f", win {sh:.2f})" if sh is not None else ")")
        print(f"   {dn:10s}", tri(g))
print()
print("3x GATE")
for k in L:
    g = R[k]["replay_gate_3x"]
    print(k, "completed", g["n_completed"], "fallen", g["n_fallen"], "completed_with_crash", f3(g["completed_with_crash"]))
    for kk, v in g.items():
        if isinstance(v, dict):
            print(f"   {kk:28s} healthy {f3(v['healthy_ep_mean'])} degen {f3(v['degenerate_ep_mean'])} ratio "
                  f"{f2(v['ratio'])} {v['verdict']}")
print()
print("FP")
for k, v in J.get("fp_rows", {}).items():
    print(k, v)
