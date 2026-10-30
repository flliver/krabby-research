"""Print curriculum2_telemetry.json as text tables. Usage: cur2_tables.py JSON"""
import json
import sys

d = json.load(open(sys.argv[1]))


def f(x, n=2):
    return "-" if x is None else f"{x:.{n}f}"


print("n_env", d["n_env_first_match"])
print("\n== levels (p2 / p1) by window")
T = d["trajectories"]
print("kind".ljust(13), " ".join(w.rjust(11) for w in T["flat"]["windows"]))
for k, r in T.items():
    print(k.ljust(13), " ".join(f"{f(a)}/{f(b)}".rjust(11) for a, b in zip(r["p2_level"], r["p1_level"])),
          "| first", f(r["p2_level_first"]), "max", f(r["p2_level_max_iter"]), "p1max", f(r["p1_level_max_iter"]))
print("\n== metres (p2 b4 / p1 old ladder) by window")
for k, r in T.items():
    if "p2_metres" in r:
        print(k.ljust(13), " ".join(f"{f(a,3)}/{f(b,3)}".rjust(11) for a, b in zip(r["p2_metres"],
                                                                                  r["p1_metres_oldladder"])))
print("\n== pilot-2 counts per 500-it window")
for k, rows in d["counts_pilot2"].items():
    for w, c in rows.items():
        print(k.ljust(13), w.ljust(9), "end", f(c["end"], 0).rjust(4), "fail", f(c["fail_rate"]), "cross",
              f(c["cross_rate"]), "up", f(c["up_rate"]), "down", f(c["down_rate"]), "held", f(c["held_rate"]),
              "vote", f(c["vote_rate"]), "upsh", f(c["up_share"]), "drift", f(c["drift_per_episode"], 3),
              "dn/fall", f(c["down_per_fall"]), "L", f(c["mean_level"]), "Lse", f(c["level_start5"]), "->",
              f(c["level_end5"]), "clip", f(c.get("clipped_or_looped_net"), 1))
print("\n== pilot-1 shares")
for k, rows in d["pilot1_shares"].items():
    print(k.ljust(13), " ".join(f"{w}: up {f(c['up_share'])} fail {f(c['fail_frac_ring_end'])} cross "
                                f"{f(c['crossed_frac_ring_end'])} L {f(c['mean_level'])}" for w, c in rows.items()
                                if w in ("0-500", "1500-2000", "0-2000")))
print("\n== ecological level bands (pilot-2)")
for k, res in d["ecological_level_bands_pilot2"].items():
    for half, rr in res.items():
        print(k.ljust(13), half.ljust(14), " ".join(
            f"[{b}] n{f(c['end'],0)} F{f(c.get('fail_rate'))} X{f(c.get('cross_rate'))} u{f(c.get('up_rate'))} "
            f"d{f(c.get('down_rate'))}" for b, c in rr.items() if c["end"] >= 5))
print("\n== blockers by level (ends / crash)")
for k, r in d["blocker_by_level_pilot2"].items():
    for w, lv in r.items():
        print(k, w, " ".join(f"{L}:{f(c['end'],0)}/{f(c['crash'],0)}" for L, c in lv.items()))
print("\n== null vs real")
for k, c in d["null_vs_real"].items():
    print(k, {q: c[q] for q in c if q.startswith("real") or q.startswith("null_share")})
    for n, cs in c["null_column"].items():
        print("  null", n, {q: (round(v["mean"], 4), round(v["sd"], 4), round(v["p05"], 4), round(v["p95"], 4))
                            for q, v in cs.items()})
print("\n== F* loc q0.85")
for k, c in d["fstar_loc"].items():
    print(k.ljust(12), "F*", f(c["F_star_loc_q085"], 3), "flat", f(c["pilot2_flat_fail_rate_run"], 3), "margin",
          f(c["margin_vs_flat"], 3), "kind fail", f(c["pilot2_kind_fail_rate_run"], 3), "up", f(
              c["pilot2_kind_up_rate_run"], 3), "down", f(c["pilot2_kind_down_rate_run"], 3), "| pred@flat",
          c["at_flat_0227"])
print("\n== context")
for k, v in d["context"].items():
    print(k, {w: round(x, 6) for w, x in v.items()})
