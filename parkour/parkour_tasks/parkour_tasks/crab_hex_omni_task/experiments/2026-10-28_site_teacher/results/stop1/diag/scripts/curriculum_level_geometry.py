"""Level -> site difficulty -> metres, for every hazard kind (CPU; LADDERS / CAPS / CROSS_R read from site_terrains.py).

Curriculum mapping (pilot params/env.yaml): num_rows 10, difficulty_range (0.2, 1.0), gen_d_range (0.2, 1.0),
site_d_range (0, 1). Isaac Lab TerrainGenerator._generate_curriculum_terrains: d_gen = 0.2 + 0.8 * (row + U) / 10;
site_terrains.site_difficulty: u = (d_gen - 0.2) / 0.8 -> d_site = (row + U) / 10, i.e. level L spans [L/10, (L+1)/10).
"""
import ast
import json
import math
from pathlib import Path

SRC = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_isaaclab/"
           "terrains/omni/site_terrains.py").read_text()
tree = ast.parse(SRC)
G = {}
for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        name = node.targets[0].id
        if name in ("LADDERS", "CROSS_R", "DROP_CAP_M", "RISE_CAP_M", "GAP_CAP_M", "STRADDLE_CAP_M", "BAND_R_IN_M",
                    "BAND_R_OUT_M", "PIT_COVER", "PIT_MAX_COUNT", "TRENCH_R_M", "STRADDLE_R_M", "STRADDLE_WIDTH_M"):
            try:
                G[name] = ast.literal_eval(node.value)
            except ValueError:
                pass
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple):
        names = [t.id for t in node.targets[0].elts]
        vals = ast.literal_eval(node.value)
        G.update(dict(zip(names, vals)))
CAPS = {("ledge_down", "height_m"): G["DROP_CAP_M"], ("ledge_up", "height_m"): G["RISE_CAP_M"],
        ("trench", "width_m"): G["GAP_CAP_M"], ("straddle", "height_m"): G["STRADDLE_CAP_M"]}
PAD_R = 1.7


def lv(kind, p, d):
    lo, hi = G["LADDERS"][kind][p]
    v = lo + (hi - lo) * d
    c = CAPS.get((kind, p))
    return v if c is None else min(v, c)


def cross_r(kind, d):
    if kind in G["CROSS_R"]:
        return G["CROSS_R"][kind]
    if kind == "trench":
        return G["TRENCH_R_M"] + 0.5 * lv("trench", "width_m", d) + 0.5
    if kind in ("ledge_down", "ledge_up"):
        return PAD_R + 1.5
    if kind == "straddle":
        return f"{G['STRADDLE_R_M'] + 0.5 * G['STRADDLE_WIDTH_M'][0] + 0.5:.3f}-{G['STRADDLE_R_M'] + 0.5 * G['STRADDLE_WIDTH_M'][1] + 0.5:.3f}"
    return None


rows = []
area = math.pi * (G["BAND_R_OUT_M"] ** 2 - G["BAND_R_IN_M"] ** 2)
for L in (0, 1, 2, 3, 5, 9):
    for d in (L / 10, (L + 1) / 10):
        r = {"level": L, "d_site": d}
        for kind, params in G["LADDERS"].items():
            for p in params:
                r[f"{kind}.{p}"] = round(lv(kind, p, d), 4)
            cr = cross_r(kind, d)
            if cr is not None:
                r[f"{kind}.cross_r"] = cr if isinstance(cr, str) else round(cr, 3)
        s = lv("pits", "side_m", d)
        r["pits.count"] = min(G["PIT_MAX_COUNT"], int(round(G["PIT_COVER"] * area / (s * s))))
        rows.append(r)
print(json.dumps(rows, indent=0))
(Path(__file__).resolve().parents[1] / "curriculum_level_geometry.json").write_text(json.dumps(rows, indent=1))
