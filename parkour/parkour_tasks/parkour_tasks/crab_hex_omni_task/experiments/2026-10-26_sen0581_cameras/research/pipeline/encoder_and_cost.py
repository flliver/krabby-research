"""CPU arithmetic for the SEN0581 pipeline decisions (encoder dims, params, MACs, rays, quantisation)."""
import math
def conv_dims(h, w):
    h1, w1 = h-4, w-4            # conv5
    h2, w2 = h1//2, w1//2        # maxpool2
    h3, w3 = h2-2, w2-2          # conv3
    return (h1, w1), (h2, w2), (h3, w3)
print("input | conv1 out | pool | conv2 out | flat | Linear params | MACs/img (M) | stored acts/img no-ckpt (MB fp32)")
for h, w in [(58, 87), (100, 100), (50, 50), (25, 25)]:
    (h1, w1), (h2, w2), (h3, w3) = conv_dims(h, w)
    flat = 64*h3*w3
    lin = flat*128 + 128
    macs = h1*w1*25*32 + h3*w3*9*32*64 + flat*128 + 128*32
    acts = (h1*w1*32*2 + h2*w2*32*2 + h3*w3*64*2) * 4 / 1e6   # pre/post act approx
    print(f"{h}x{w} | {h1}x{w1} | {h2}x{w2} | {h3}x{w3} | {flat} | {lin/1e6:.2f} M | {macs/1e6:.1f} | {acts:.2f}")
# rays per env per second
v0 = 4*58*87
print("v0 rays/update", v0, " lazy every 5th step (10 Hz):", v0*10)
for n, (h, w) in {"100x100": (100, 100), "50x50": (50, 50)}.items():
    r = 4*h*w
    print(n, "rays/update", r, "@20Hz", r*20, "x v0", round(r*20/(v0*10), 2), "@50Hz(every step)", r*50, round(r*50/(v0*10), 2))
# angular pixel size & footprint
for n, px in {"100": 100, "50": 50}.items():
    dh, dv = 70/px, 60/px
    print(f"{n}px: {dh:.2f} deg/px H, {dv:.2f} deg/px V; mm/px at 0.5/1.0/1.5 m:",
          [round(1000*d*math.tan(math.radians(dh)), 1) for d in (0.5, 1.0, 1.5)])
# A010 auto-unit quantisation d_mm = (p/5.1)^2
for d in (150, 300, 500, 1000, 1500, 2500):
    p = 5.1*math.sqrt(d)
    print(f"d={d} mm -> p={p:.1f}; step at that d = {2*p/5.1**2:.1f} mm")
# 20 Hz frames on a 50 Hz policy step grid: which step indices k (mod 5) see a new frame
print("new-frame steps k (0.02 s grid, 0.05 s frame):", [k for k in range(10) if math.floor(0.4*k+1e-9) > math.floor(0.4*(k-1)+1e-9) or k == 0])
# encodes per 120-step rollout
for name, per in {"every 5th (10 Hz)": 24, "on each 20 Hz frame": 48, "every step": 120}.items():
    print(name, "encodes/rollout", per)
# cost per student
h1k = 1.9184709919823542
for its in (1000, 2000, 5000):
    print(f"{its} its @ {h1k:.2f} h/1k = {its/1000*h1k:.1f} h")
