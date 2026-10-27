import sys, math, json, itertools
sys.path.insert(0, '/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/camplan/geometry')
import numpy as np
import cam_geometry as g

print("=== M3: full yaw x pitch x roll x H foot grid for the end-face cameras (in_range toes)")
for cn in ("F5_front_bot","F5_front_top","F5_rear_top","F5F6_rear_bot","F6_rear_bot_y300"):
    c=g.CANDS[cn]; S=np.array(c["S"],float); n=np.array(c["n"],float)
    hits=[]
    for yaw,pitch,por in itertools.product(g.YAWS,g.PITCHES,g.ROLLS):
        f,r,dn=g.cam_frame(c["base"],yaw,pitch,por)
        C,lens,env,ext=g.place_camera(S,n,f,r,dn,por)
        for H in g.HEIGHTS:
            poses,_=g.stance_poses(H)
            for lg in g.LEGS:
                yw,h,k=poses[lg]
                toe=g.leg_points(lg,yw,h,k)["toe"]
                fov,ok,rng=g.in_view(toe,lens,f,r,dn,por)
                if ok: hits.append((yaw,pitch,'POR' if por else 'LAN',H,g.LEGS[lg]["label"],round(float(rng),3)))
    print(cn, "n_grid_cells_with_a_toe_in_range:", len(hits), "of", len(g.YAWS)*len(g.PITCHES)*len(g.ROLLS)*len(g.HEIGHTS))
    for hh in hits[:40]: print("   ",hh)

print("\n=== M3: independent F6_y300 toe check (yaw0 p60 LAN) by hand")
f=np.array([-0.5,0,-math.sqrt(3)/2]); r=np.array([0,1.0,0]); dn=np.cross(f,r)
lens=np.array([-0.3809,0.30,-0.1333])
for H,toe in ((1.35,np.array([-0.389,0.971,-1.33])),(1.09,np.array([-0.389,0.971,-1.07]))):
    rel=toe-lens; fc=rel@f; print(H,"fc",round(fc,3),"|rc/fc|",round(abs(rel@r/fc),3),"(lim",round(math.tan(math.radians(35)),3),") |dc/fc|",round(abs(rel@dn/fc),3),"(lim",round(math.tan(math.radians(30)),3),") range",round(float(np.linalg.norm(rel)),3))
# off-axis angle of front feet from the front-bottom camera
lens=np.array([0.3809,0,-0.1333])
for H,z in ((0.72,-0.70),(1.09,-1.07),(1.35,-1.33)):
    toe=np.array([0.389,0.971,z]); rel=toe-lens
    horiz=math.degrees(math.atan2(rel[1],rel[0])); 
    print("front-left toe H",H,"horizontal bearing from +x",round(horiz,1),"deg; ahead of face x:",round(0.389-0.3556,3))
# max forward excursion of a front toe: splay15+yaw25 = 40 deg, reach from wall
reach=0.971/math.cos(math.radians(15))-0.6096  # toe lateral from wall along the leg plane
print("toe reach from wall along leg plane (m)",round(reach,3),"-> front toe x at 40deg:",round(0.2921+reach*math.sin(math.radians(40)),3),"ahead of face:",round(0.2921+reach*math.sin(math.radians(40))-0.3556,3))

print("\n=== K3: researcher's own composite score (score_side) best entry per side candidate")
R=json.load(open('cam_geometry_report.json'))
rows=[]
for cn,c in R['candidates'].items():
    if c['family']!='side': continue
    e=c['top'][0]
    rows.append((e['score'][0],e['score'][1],cn,e['yaw'],e['pitch_down'],'POR' if e['portrait'] else 'LAN'))
for row in sorted(rows,reverse=True): print("  ",row)
print("F3_y550 clearance min over ROM (any link, legs FR/MR/RR):", min((v['min_rom'],lg,l) for lg,d in R['candidates']['F3_y550']['clearance_best_orientation'].items() for l,v in d.items()))
print("F1_bot  clearance min over ROM:", min((v['min_rom'],lg,l) for lg,d in R['candidates']['F1_bot']['clearance_best_orientation'].items() for l,v in d.items()))
print("F2_y500 clearance min over ROM:", min((v['min_rom'],lg,l) for lg,d in R['candidates']['F2_y500']['clearance_best_orientation'].items() for l,v in d.items()))
print("F1_bot envelope lowest z", R['candidates']['F1_bot']['envelope_lowest_z'], "body bottom", -g.BZ)

print("\n=== M4: plate tip / body corner tilt geometry")
IN=0.0254
plate_bot=min(a for a,b in g.prof.HIP_OUTLINE_IN)*IN
print("plate bottom z (a_min*IN):",round(plate_bot,5),"body bottom:",round(-g.BZ,5),"gap:",round(-g.BZ-plate_bot,4))
tip_u=[b for a,b in g.prof.HIP_OUTLINE_IN if abs(a*IN-plate_bot)<1e-6][0]
print("plate bottom tip at outline b=",tip_u,"-> u = 2.5in - b =",2.5-tip_u,"in outboard of the wall; tip y =",round(g.WALL+(2.5-tip_u)*IN,4))
print("outer plate axes x = +-",round(g.OUTER_X,4),"; body ends x = +-",round(g.BX,4),"; corner outboard of outer plate by",round(g.BX-g.OUTER_X,4))
dx=g.BX-g.OUTER_X; dz=-g.BZ-plate_bot
for t in (10,20,30,45,60):
    print(f"  pitch {t:2d} deg about outer plate bottom edge: body-end bottom corner height = {dz*math.cos(math.radians(t))-dx*math.sin(math.radians(t)):.3f} m")
print("  corner touches at pitch =",round(math.degrees(math.atan2(dz,dx)),1),"deg")
# camera envelope vs nearest plate tip (rear-left tip) for F3 and F2: single-point tilt and hull argument
tips=np.array([[sx*g.OUTER_X if row!='M' else 0.0, sy*(g.WALL+0.0635), plate_bot] for row,sx in (('F',-1),('M',0),('R',1)) for sy in (-1,1)])
print("plate tips (x,y,z):",tips.round(4).tolist())
for name,env in (("F3_y550",R['candidates']['F3_y550']),("F2_y500",R['candidates']['F2_y500']),("F2_y590",R['candidates']['F2_y590'])):
    S=env['S']; lz=env['envelope_lowest_z']
    print(f"  {name}: S={S} lowest z {lz}; |x| {abs(S[0])+0.021:.3f} < {g.OUTER_X:.3f} and |y| {S[1]+0.021:.3f} < {g.WALL+0.0635:.3f} -> inside tip hull footprint; height above tip plane {lz-plate_bot:.4f}")
# single-tip tilt toward the camera (worst direction) -- only possible if no other tip goes lower, so report it as the hull caveat
