"""Parse crab.usda (text) and report per-Mesh face/triangle/vertex counts, purpose, scale. Read-only."""
import re, sys
path = sys.argv[1]
lines = open(path).read().split("\n")
cur = None; stats = {}
for i, ln in enumerate(lines, 1):
    m = re.match(r'\s*def (Mesh|Cube|Xform|Plane) "([^"]+)"', ln)
    if m:
        cur = (m.group(1), m.group(2), i); stats[cur] = {}
        continue
    if cur is None: continue
    if "faceVertexCounts" in ln:
        counts = [int(x) for x in re.findall(r'-?\d+', ln.split("=",1)[1])]
        stats[cur]["faces"] = len(counts); stats[cur]["tris"] = sum(c-2 for c in counts)
        stats[cur]["quads"] = sum(1 for c in counts if c == 4); stats[cur]["ngon_max"] = max(counts)
    elif re.search(r'point3f\[\] points', ln):
        stats[cur]["verts"] = ln.count("(") - 0
    elif "purpose" in ln:
        stats[cur]["purpose"] = ln.split("=")[1].strip()
    elif "xformOp:scale" in ln and "double3" in ln or ("float3 xformOp:scale" in ln):
        stats[cur]["scale"] = ln.split("=")[1].strip()
tot = 0
for (t, n, i), s in stats.items():
    if t in ("Mesh", "Cube"):
        print(f"{i:5d} {t:5s} {n:22s} {s}")
        tot += s.get("tris", 12 if t == "Cube" else 0)
print("total triangles (Cube=12):", tot)
