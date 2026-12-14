import json,sys
R=json.load(open(sys.argv[1]))
keys=["rootz_rel","belly_centre_-0.159","belly_lowest_corner","belly_edge_under_mid_hip(y=+-0.55)","side_face_lower_edge_between_mid_and_R_row(x=0.146,z=-0.159)","end_face_lower_edge_x=+-0.356_y=0","femur_pivot_bracket_mid(y=+-0.673,z=-0.271)","plate_bottom_mid_hip(z=-0.326)","plate_bottom_any_hip(z=-0.326)","centre_z=-0.326_(x=0,y=0)","top_centre_+0.159"]
short=["rootz","belly_c","belly_corner","belly_midhip_edge","sideface_lowedge","endface_lowedge","femurpivot_brkt","plate_bot_mid","plate_bot_any","centre_-0.326","top"]
for r in R:
    s=r['stats']
    print(f"### {r['group']}  eps={r['episodes']} steps={r['steps']} falls={r['falls']} hipcontact_steps={r['hip_contact_steps(any hip >1N)']} roll p99/max={s['roll_deg']['p99']}/{s['roll_deg']['max']} pitch p99/max={s['pitch_deg']['p99']}/{s['pitch_deg']['max']} gspread max={s['gspread']['max']}")
    for k,sh in zip(keys,short):
        v=s[k]; print(f"  {sh:18s} min {v['min']:.3f} p0.1 {v['p0.1']:.3f} p1 {v['p1']:.3f} p50 {v['p50']:.3f}")
    for f in r['fall_details']:
        mc=f['min_clear_last3s']
        print(f"   FALL {f['run'].split('/')[-3]}/{f['file']} T={f['T']} reason={f['reason']} root_end={f['final_rootz_rel']} rootmin3s={f['min_rootz_rel_last3s']} roll={f['final_roll_deg']} pitch={f['final_pitch_deg']} hipF={f['max_hip_contact_N_last3s']} | belly_c={mc['belly_centre_-0.159']} corner={mc['belly_lowest_corner']} plate_any={mc['plate_bottom_any_hip(z=-0.326)']} plate_mid={mc['plate_bottom_mid_hip(z=-0.326)']}")
