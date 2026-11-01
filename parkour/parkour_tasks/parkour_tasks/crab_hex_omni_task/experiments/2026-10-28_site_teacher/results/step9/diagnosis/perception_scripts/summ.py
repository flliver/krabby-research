import json, sys
for f in sys.argv[1:]:
    d = json.load(open(f))
    print("=====", f.split('/')[-1])
    print(" layout", d['layout'], "hist", d['hist_frames'], "ts", d['terrain_slice'], "n", d['n_states'], "mov", d['n_moving'],
          "haz", d['n_hazard'], "nohaz", d['n_no_hazard'], "refn", d['reference_pool']['n'])
    for key in ('saliency', 'saliency_within_row_report', 'saliency_legacy_report'):
        s = d[key]
        print(" ", key, "contrast", s.get('contrast'), "n_haz", s['n_hazard'], "n_ref", s['n_ref'], "dropped", s['dropped_bins'])
        for b, r in s['bins'].items():
            print("     ", b, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print("  sal_means", d['saliency_means'], "hazdist", d['hazard_distance_m'])
    print("  flatcf", d['flat_counterfactual'])
    if 'ig' in d:
        ig = d['ig']
        print("  ig n", ig['n_states'], "comp", ig['completeness_max_abs'], ig['completeness_ok'])
        print("   all", {k: round(v, 4) if v is not None else None for k, v in ig['all'].items()})
        for c, v in ig.get('by_class', {}).items():
            print("   ", c, {k: round(x, 4) if x is not None else None for k, x in v.items()})
