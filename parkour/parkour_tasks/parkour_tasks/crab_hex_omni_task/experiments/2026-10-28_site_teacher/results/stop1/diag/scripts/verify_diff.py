#!/usr/bin/env python3
"""Per-episode diff between the investigator's primary_episodes.json and the verifier's verify_eps.json (pilot
trench es1): loaded-void timing and any-void counts, to locate the 125/200 vs 189/200 discrepancy."""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1]
A = json.load(open(D / "primary_episodes.json"))
B = json.load(open(D / "verify_eps.json"))
for key in ("pilot|site_trench__omni|es1", "tstar|site_trench__omni|es1", "pilot|site_ledge_down__omni|es1"):
    ea = A["rows"][key]["episodes"]
    sa = A["rows"][key]["summary"]
    print("==", key)
    print(" theirs: any_void_event", sa["any_void_event"], "any_void_contact", sa["any_void_contact"],
          "void_contact_in_last1s", sa["void_contact_in_last1s"])
    print(" t_void_contact0 theirs p50", sa["t_void_contact0_s"], )
    print(" fall_after_void_contact0 theirs", sa["fall_after_void_contact0_s"])
    print(" speed_last1s_before_lead_rim theirs", sa["speed_last1s_before_lead_rim"])
    print(" r_max theirs", sa["r_max"], "\n lead theirs", sa["lead_foot_r_max"])
    # which envs differ in 'loaded void' presence
    ta = {e["env"]: e["t_void_contact0_s"] for e in ea}
    print(" theirs n with contact:", sum(v is not None for v in ta.values()))
    print(" theirs first 10 t_void_contact0:", [ta[i] for i in range(10)])
    print(" theirs first 10 t_void0:", [next(e["t_void0_s"] for e in ea if e["env"] == i) for i in range(10)])
    print(" theirs first 10 t_end:", [next(e["t_end_s"] for e in ea if e["env"] == i) for i in range(10)])
