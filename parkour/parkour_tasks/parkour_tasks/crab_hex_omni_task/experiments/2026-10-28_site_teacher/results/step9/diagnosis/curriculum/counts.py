import json
D = "/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/b9diag/curriculum/"
T = json.load(open(D + "traj.json"))
for stage, st in T.items():
    print(f"== {stage}")
    tot_end = {}
    for k, rec in st["kinds"].items():
        tot_end[k] = sum(w["end"] or 0 for w in rec["windows"])
    allend = sum(tot_end.values())
    for k, rec in st["kinds"].items():
        E = tot_end[k]
        U = sum(w["up"] or 0 for w in rec["windows"]); Dn = sum(w["down"] or 0 for w in rec["windows"])
        H = sum(w["held"] or 0 for w in rec["windows"]); C = sum(w["crossed"] or 0 for w in rec["windows"])
        F = sum(w["failed"] or 0 for w in rec["windows"])
        print(f"{k:13s} ends {E:7.0f} share {E/allend:.3f} up {U/E:.3f} down {Dn/E:.3f} held {H/E:.3f} crossed {C/E:.3f} failed {F/E:.3f}")
    for k in ("trench", "ledge_down", "pits", "straddle", "ledge_up", "flat"):
        print(" ", k)
        for w in st["kinds"][k]["windows"]:
            E = w["end"] or 1
            print(f"    {w['its']} L {w['level']:.2f} m {w['metres']} ends {w['end']:.0f} up {w['up']/E:.3f} dn {w['down']/E:.3f} held {w['held']/E:.3f} cross {w['crossed']/E:.3f} fail {w['failed']/E:.3f} trk50 {w['track_p50']}")
