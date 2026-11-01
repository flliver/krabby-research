import json, sys
d = json.load(open(sys.argv[1]))
for r in d["rows"]:
    c = r["contrast"]
    print(f'{r["teacher"]:12s} {r["row"]:30s} env_fail {r["n_env_crab_failure"]}/{r["n_env"]} states {r["n_states"]} haz {r["n_hazard"]} '
          f'fall1 {r["n_hazard_falling_1s"]} fall2 {r["n_hazard_falling_2s"]} oncell {r["n_hazard_on_cell"]} | '
          f'all {c["all"]["contrast"]:.3f} pre {c["pre_fall"]["contrast"] if c["pre_fall"]["contrast"] is None else round(c["pre_fall"]["contrast"],3)} '
          f'f1 {c["falling_1s"]["contrast"] if c["falling_1s"]["contrast"] is None else round(c["falling_1s"]["contrast"],3)} '
          f'oncell {c["foot_on_hazard_cell"]["contrast"] if c["foot_on_hazard_cell"]["contrast"] is None else round(c["foot_on_hazard_cell"]["contrast"],3)} '
          f'near {c["hazard_0_to_0p5m"]["contrast"] if c["hazard_0_to_0p5m"]["contrast"] is None else round(c["hazard_0_to_0p5m"]["contrast"],3)} | '
          f'cf haz {r["cf"]["hazard"]["mean"]:.3f} pre {r["cf"]["pre_fall"]["mean"] if r["cf"]["pre_fall"]["mean"] is None else round(r["cf"]["pre_fall"]["mean"],3)} '
          f'far {r["cf"]["within_row_far"]["mean"] if r["cf"]["within_row_far"]["mean"] is None else round(r["cf"]["within_row_far"]["mean"],3)} suite {r["cf"]["suite_ref_mean"]:.3f}')
    print("      bins all:", {b: (round(v["w"], 2), v["mean_hazard"] and round(v["mean_hazard"], 1), v["mean_ref"] and round(v["mean_ref"], 1)) for b, v in c["all"]["bins"].items()})
