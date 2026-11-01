import json, sys
S = json.load(open(sys.argv[1]))
for k, v in S.items():
    if k.startswith("paired"):
        for es, p in v.items():
            m = p["discordant_new_only_mechanism"]
            print(k, es, {kk: p[kk] for kk in p if kk != "discordant_new_only_mechanism"})
            if m["n"]:
                print("   mech", json.dumps(m))
        continue
    if "d_bins" in v:
        print(k)
        for b, x in v["d_bins"].items():
            print(f"   {b} n={x['n']} succ={x['success']['share'] if x['success'] else None} comp={x['completed']['share'] if x['completed'] else None} "
                  f"t_end_falls={x['t_end_falls_p50']} fall_after_loaded0={x['fall_after_loaded0_p50']} r_max={x['r_max_p50']} "
                  f"root_past_rim={x['root_past_rim']['share'] if x['root_past_rim'] else None}")
