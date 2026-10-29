"""One-off: add the B3loc rule to promo_replay.py (helper edit script; run once)."""
from pathlib import Path

p = Path(__file__).resolve().parent / "promo_replay.py"
s = p.read_text()
if "dn_b3loc" not in s:
    s = s.replace("""    dn_b3h = torch.where(is_cv, failed & ~crossed & (ghost >= rh), dn_c)""", """    dn_b3h = torch.where(is_cv, failed & ~crossed & (ghost >= rh), dn_c)
    # B3loc: a fall votes only if the root was within L_REACH of the hazard's inner radius when it ended
    rf = torch.as_tensor([r["r_fall"] if r["r_fall"] is not None else -1.0 for r in recs], dtype=torch.float64)
    dn_b3loc = torch.where(is_cv, failed & ~crossed & (rf >= rh - L_REACH), dn_c)""")
    s = s.replace("""    for name, (u, d) in {"CUR": (up_c, dn_c), "B3": (up_b3, dn_b3), "B3h": (up_b3, dn_b3h),""",
                  """    for name, (u, d) in {"CUR": (up_c, dn_c), "B3": (up_b3, dn_b3), "B3h": (up_b3, dn_b3h),
                         "B3loc": (up_b3, dn_b3loc),""")
    s = s.replace("""UP, DOWN, MIN_CMD, CRASH_N = 0.7, 0.4, 1.0, 50.0""", """UP, DOWN, MIN_CMD, CRASH_N = 0.7, 0.4, 1.0, 50.0
L_REACH = 1.2   # root-to-toe reach margin (spawn feet at 0.98-1.06 m, diag curriculum_spawn_feet.json)""")
    s = s.replace("""for nm in ("CUR", "B3", "B3h", "F19")))""", """for nm in ("CUR", "B3", "B3h", "B3loc", "F19")))""")
    s = s.replace("""  F19   omni_exposure""", """  B3loc as B3 but a fall votes only if the root ended within L_REACH = 1.2 m of the hazard's inner radius
        (r_fall >= r_haz - 1.2): a hazard-localised fall
  F19   omni_exposure""")
    p.write_text(s)
print("patched", "dn_b3loc" in s)
