"""Derived numbers for the SEN0581 / MaixSense-A010 sensor model (CPU-only, numpy)."""
import numpy as np
# 1) depth encodings
p = np.arange(256)
d0 = (p/5.1)**2                       # UNIT=0 [mm]
print("UNIT=0: p=255 ->", d0[255].round(1), "mm; p for 150/200 mm:", round(5.1*150**.5,1), round(5.1*200**.5,1))
for dmm in [150, 200, 300, 500, 800, 1000, 1500, 2000, 2500]:
    print(f"  UNIT=0 step at {dmm:4d} mm = {2*np.sqrt(dmm)/5.1:5.1f} mm (half-step rms {2*np.sqrt(dmm)/5.1/np.sqrt(12):4.1f} mm)")
for u in range(1, 11):
    print(f"UNIT={u}: step {u} mm, ceiling p=255 -> {255*u} mm")
# 2) frame size and fps ceilings
for name, n in [("100x100", 10000), ("50x50", 2500), ("25x25", 625)]:
    fb = 20 + n + 2
    row = [f"{b}:{b/10/fb:6.1f}" for b in (115200, 921600, 1000000, 2000000, 3000000)]
    print(f"{name}: frame {fb} B; UART 8N1 fps ceilings:", " ".join(row), "| USB full-speed CDC ~1 MB/s ->", round(1.0e6/fb,1))
# 3) intrinsics
for lab, hf, vf in [("datasheet 70x60", 70, 60), ("jconnell measured 66.6x66.6", 66.6, 66.6)]:
    fx = 50/np.tan(np.radians(hf/2)); fy = 50/np.tan(np.radians(vf/2))
    print(f"{lab}: fx={fx:.1f} fy={fy:.1f} px; IFOV h={hf/100:.2f} deg/px")
print("jconnell f=76.1 px -> FOV", round(2*np.degrees(np.arctan(50/76.1)),1), "deg")
# 4) footprint of a pixel and of 1-in / 5-in plywood leg edges
for d in [0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.5]:
    fp = d/76.1
    print(f"d={d} m: pixel footprint {fp*1000:5.1f} mm; 25.4 mm edge-on leg = {0.0254/fp:4.1f} px; 127 mm face = {0.127/fp:5.1f} px")
# 5) power
print("4 units: 5V x 0.5A x 4 =", 5*0.5*4, "W (", 0.5*4, "A at 5 V )")
# 6) unambiguous range of CW iToF (only if CW; OPNOUS says pulse-hybrid)
for f in [60e6, 75e6, 100e6]:
    print(f"CW f_mod {f/1e6:.0f} MHz -> unambiguous range {3e8/(2*f):.2f} m")
