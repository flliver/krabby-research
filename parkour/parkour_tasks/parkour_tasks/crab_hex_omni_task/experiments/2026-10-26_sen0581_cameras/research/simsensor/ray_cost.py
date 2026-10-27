"""Ray-count / kernel-thread estimates: current Task-4 cameras vs 4x SEN0581 with self-occlusion. Pure arithmetic."""
import math
ENVS = 192; STEP = 0.02
def row(name, cams, h, w, hz, meshes, frac_envs_per_step=None):
    rays_upd = cams*h*w
    rays_s = rays_upd*hz
    f = frac_envs_per_step if frac_envs_per_step is not None else min(1.0, hz*STEP)
    rays_step = rays_upd*ENVS*f
    q_step = rays_step*meshes
    return name, rays_upd, rays_s, rays_step, q_step
base = row("current 4x58x87 @10Hz (lazy every 5th), 1 mesh", 4, 58, 87, 10, 1, 1/5)
rows = [base,
 row("SEN0581 4x100x100 @20Hz, ground only", 4, 100, 100, 20, 1),
 row("SEN0581 4x100x100 @20Hz, ground+body+1 side (12 links) =14", 4, 100, 100, 20, 14),
 row("SEN0581 4x100x100 @20Hz, ground+body+all 24 links =26", 4, 100, 100, 20, 26),
 row("SEN0581 4x50x50 (2x2 bin) @20Hz, 14 meshes", 4, 50, 50, 20, 14),
 row("SEN0581 4x100x100 @10Hz, 14 meshes", 4, 100, 100, 10, 14),
]
print(f"{'config':62s} {'rays/upd/env':>12s} {'rays/s/env':>11s} {'rays/step(192)':>14s} {'mesh-q/step':>12s} {'x rays':>7s} {'x q':>7s}")
for n, ru, rs, rst, q in rows:
    print(f"{n:62s} {ru:12d} {rs:11.0f} {rst:14.0f} {q:12.0f} {rst/base[3]:7.2f} {q/base[4]:7.2f}")
# pinhole apertures for 70x60 FOV at the spec focal length
f = 11.041
print("h_ap", 2*f*math.tan(math.radians(35)), "v_ap", 2*f*math.tan(math.radians(30)))
print("deg/px h", 70/100, "v", 60/100)
# 20 Hz under 50 Hz policy step: phase-locked accumulation vs base-class reset-to-read-time
def intervals(period, steps=30, phase_locked=True):
    last = 0.0; t = 0.0; out = []
    for k in range(1, steps):
        t = k*STEP
        if t - last + 1e-6 >= period:
            out.append(round(t - (out and 0 or 0) - (last if not phase_locked else last), 3))
            last = last + period if phase_locked else t
    return out
print("base-class lazy read every step, period .05 ->", intervals(0.05, phase_locked=False)[:8], "(=0.06 s, 16.7 Hz)")
print("phase-locked accumulation, period .05 ->", intervals(0.05, phase_locked=True)[:8])
# A010 UNIT=0 quantization step dd/dp = 2 sqrt(d_mm)/5.1 mm
for d in (150, 300, 600, 1000, 1500):
    print(f"UNIT0 quant step at {d} mm: {2*math.sqrt(d)/5.1:.1f} mm; max range {(255/5.1)**2:.0f} mm")
# buffer memory per camera (ray_starts, ray_directions, ray_hits_w, _ray_starts_w, _ray_directions_w) float32
mb = 5*ENVS*10000*3*4/1e6
print(f"persistent ray buffers per 100x100 camera @192 envs: {mb:.0f} MB; x4 = {4*mb:.0f} MB")
