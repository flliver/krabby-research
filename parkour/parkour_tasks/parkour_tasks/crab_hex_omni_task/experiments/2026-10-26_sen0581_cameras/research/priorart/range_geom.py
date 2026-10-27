import math
R=1.5; RMIN=0.15
print("max horizontal ground reach for a ray hitting flat ground within R=1.5 m, camera height h")
for h in [0.6,0.75,0.85,0.93,1.0,1.1,1.19]:
    print(f" h={h:.2f} m -> reach {math.sqrt(max(R*R-h*h,0)):.2f} m; steepest-usable depression {math.degrees(math.asin(h/R)):.1f} deg below horizontal")
print("straight-down camera (70H x 60V): footprint and corner slant range")
for h in [0.6,0.85,0.93,1.1,1.19]:
    fx=2*h*math.tan(math.radians(35)); fy=2*h*math.tan(math.radians(30))
    corner=h*math.sqrt(1+math.tan(math.radians(35))**2+math.tan(math.radians(30))**2)
    print(f" h={h:.2f}: footprint {fx:.2f} x {fy:.2f} m, corner range {corner:.2f} m {'CLIPPED' if corner>R else 'ok'}")
print("angular pixel: 70/100=%.2f deg H, 60/100=%.2f deg V; footprint of 1 px at 1.0 m = %.1f mm"%(0.7,0.6,1000*math.tan(math.radians(0.7))))
print("tibia ~ (assume 1-in = 25 mm wide plate/tube, GUESS) at 0.5 m spans %.1f px; at 1.2 m %.1f px"%(25/(500*math.tan(math.radians(0.7))),25/(1200*math.tan(math.radians(0.7)))))
print("motion during one 20 fps frame at 0.35 m/s: %.1f mm"%(0.35/20*1000))
