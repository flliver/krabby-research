import json,sys
R=json.load(open('cam_geometry_report.json'))
print(json.dumps(R['meta'])); print(json.dumps(R['plate_sweep'])); print(json.dumps(R['belly']))
for H,s in R['stance'].items(): print(H, s['hip_deg'], s['knee_deg'], s['reachable'], {k:v for k,v in s['toes'].items() if 'left' in k})
for cn,c in R['candidates'].items():
    print('\n=====',cn,c['S'],c['note'],'lowest_z',c['envelope_lowest_z'],'skid',c['skid_margin_to_plate_bottom'])
    clr={lg:{l:(v['min_rom'],v['min_reachable'],v['at_deg']) for l,v in d.items()} for lg,d in c['clearance_best_orientation'].items()}
    mins=min((v[0],lg,l,v[2]) for lg,d in clr.items() for l,v in d.items())
    minr=min((v[1],lg,l) for lg,d in clr.items() for l,v in d.items())
    print(' clearance min(box ROM)=',mins,' min(reachable)=',minr)
    for e in c['top']:
        print(f" yaw{e['yaw']:+d} pitch{e['pitch_down']} {'POR' if e['portrait'] else 'LAN'} score={e['score']} lens={e['lens']}")
        for H,r in e['per_height'].items():
            ft={k:(v['slant'],v['pad_px'],v['lower_tibia_frac']) for k,v in r['feet'].items() if v['in_range']}
            print(f"   H{H} nfeet={r['n_target_feet']} lensH={r['lens_height_m']} area={r['ground_area_m2']} near={r['ground_near_m']} far={r['ground_far_m']} covFeet={r['cov_feet']} covNear={r['cov_near']} covF={r['cov_front']} covR={r['cov_rear']} beyond1.5={r['fov_ground_beyond_rmax_frac']} <0.15={r['fov_ground_below_rmin_frac']} tib={r['lower_tibia_mean']} occLeg={r['ground_occl_by_legs']} occBody={r['ground_occl_by_body']} underbody={r['under_body_m2']}")
            print('      feet in range:',ft)
            if 'mc_toe_visible_unoccluded' in r: print('      MC toe vis:',r['mc_toe_visible_unoccluded'],' MC tib vis:',r['mc_lower_tibia_visible'])
