"""Fit check for the Uno v0.3 housing against the board's real 3D model.

Run from anywhere:
    blender -b --python hardware/Uno-v0.3/housing/check_fit.py

It exports the base and lid in the board frame with OpenSCAD, imports the
board OBJ from the repo zip, and checks:
  0. the whole board fits inside the cavity outline, so it drops straight in;
  1. no triangle overlaps between the housing and the board mesh;
  2. no overlaps between the housing and a keep-out box for each mating plug
     (the plug outline from the scad's connector list, 15 mm out past the wall);
  3. the snap lid: seated, it touches the base nowhere; lifted just past its
     play, every one of the four barbs catches on its pocket;
  4. the lid sheds falling debris: no straight path into the lid from directly
     above, or through its wall vents at 45 degrees or steeper;
  5. the lid clears the board's parts by at least MIN_LID_GAP, and the floor
     clears the through-hole leads by at least MIN_FLOOR_GAP.
It renders previews into previews/ and exits 0 on pass, 1 on fail.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
SCAD = os.path.join(HERE, "uno_v03_housing.scad")
BOARD_ZIP = os.path.join(HERE, "..", "3D_PCB-001 - Main Controller PCB_2026-11-05.zip")
PREVIEWS = os.path.join(HERE, "previews")
MIN_LID_GAP = 2.0
MIN_FLOOR_GAP = 1.0
PLUG_REACH = 15.0


def scad_values():
    text = open(SCAD).read()
    body = re.search(r"^connectors\s*=\s*\[(.*?)^\];", text, re.S | re.M).group(1)
    body = re.sub(r"//[^\n]*", "", body)
    conns = json.loads("[" + body + "]")
    cav_x, cav_y = ([float(v) for v in re.search(r"^%s\s*=\s*\[([-\d.]+),\s*([-\d.]+)\]" % k,
                                                    text, re.M).groups()] for k in ("cav_x", "cav_y"))
    wall = float(re.search(r"^wall\s*=\s*([\d.]+);", text, re.M).group(1))
    snap = {"play": float(re.search(r"^snap_play\s*=\s*([\d.]+);", text, re.M).group(1)),
            "y": [float(v) for v in re.search(r"^snap_y\s*=\s*\[([^\]]*)\]", text, re.M).group(1).split(",")],
            "w": float(re.search(r"^snap_w\s*=\s*([\d.]+);", text, re.M).group(1))}
    snap["split"] = float(re.search(r"^split\s*=\s*([\d.]+);", text, re.M).group(1))
    return conns, cav_x, cav_y, wall, snap


def export_stl(part, out_dir):
    path = os.path.join(out_dir, part + ".stl")
    subprocess.run(["openscad", "-q", "-D", 'part="%s"' % part, "-D", "for_print=false",
                    "-o", path, SCAD], check=True)
    return path


def imported(op, **kw):
    before = set(bpy.data.objects)
    op(**kw)
    new = [o for o in bpy.data.objects if o not in before]
    if len(new) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for o in new:
            o.select_set(True)
        bpy.context.view_layer.objects.active = new[0]
        bpy.ops.object.join()
        new = [bpy.context.view_layer.objects.active]
    return new[0]


def tree_of(obj):
    mw = obj.matrix_world
    verts = [mw @ v.co for v in obj.data.vertices]
    polys = [p.vertices[:] for p in obj.data.polygons]
    return BVHTree.FromPolygons(verts, polys), verts, polys


def box_mesh(name, boxes):
    verts, faces = [], []
    for (x0, x1, y0, y1, z0, z1) in boxes:
        b = len(verts)
        verts += [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                  (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        faces += [(b, b + 3, b + 2, b + 1), (b + 4, b + 5, b + 6, b + 7), (b, b + 1, b + 5, b + 4),
                  (b + 1, b + 2, b + 6, b + 5), (b + 2, b + 3, b + 7, b + 6), (b + 3, b, b + 4, b + 7)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def lid_base_contacts(base, lid, lift):
    """Face centres of the lid that overlap the base with the lid raised by lift."""
    lid.location = (0, 0, lift)
    bpy.context.view_layer.update()
    lt, lverts, lpolys = tree_of(lid)
    bt, _, _ = tree_of(base)
    pts = [sum((lverts[i] for i in lpolys[a]), Vector()) / len(lpolys[a]) for a, _ in lt.overlap(bt)]
    lid.location = (0, 0, 0)
    bpy.context.view_layer.update()
    return pts


def drip_escapes(lt, cav_x, cav_y, split, ceiling):
    """Points inside the lid with a straight path out: (a) straight up, (b) at
    45 degrees up through each wall. Anything falling vertically, or at 45
    degrees or steeper, could come in along that path."""
    up = Vector((0, 0, 1))
    vertical, slanted = [], []
    x = cav_x[0] + 1
    while x < cav_x[1] - 1:
        y = cav_y[0] + 1
        while y < cav_y[1] - 1:
            o = Vector((x, y, ceiling - 0.2))
            if lt.ray_cast(o, up)[0] is None:
                vertical.append(o)
            y += 2.0
        x += 2.0
    s = 2 ** -0.5
    walls = [(1, cav_y[0] + 0.05, Vector((0, -s, s)), cav_x),   # y- wall
             (1, cav_y[1] - 0.05, Vector((0, s, s)), cav_x),    # y+ wall
             (0, cav_x[0] + 0.05, Vector((-s, 0, s)), cav_y),   # x- wall
             (0, cav_x[1] - 0.05, Vector((s, 0, s)), cav_y)]    # x+ wall
    for axis, at, direction, span in walls:
        a = span[0] + 0.05
        while a < span[1] - 0.05:
            z = split + 0.2
            while z < ceiling - 0.2:
                o = Vector((a, at, z)) if axis == 1 else Vector((at, a, z))
                if lt.ray_cast(o, direction)[0] is None:
                    slanted.append(o)
                z += 0.5
            a += 0.5
    return vertical, slanted


def clusters(points, cell=3.0):
    """Group points into rough clusters; return bounding boxes."""
    groups = {}
    for p in points:
        groups.setdefault((round(p.x / cell), round(p.y / cell), round(p.z / cell)), []).append(p)
    boxes = []
    for pts in groups.values():
        lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
        hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
        for b in boxes:
            if all(lo[i] <= b[1][i] + cell and hi[i] >= b[0][i] - cell for i in range(3)):
                b[0] = Vector(map(min, b[0], lo))
                b[1] = Vector(map(max, b[1], hi))
                break
        else:
            boxes.append([lo, hi])
    return boxes


def fmt(v):
    return "(%.1f, %.1f, %.1f)" % tuple(v)


def main():
    conns, cav_x, cav_y, wall, snap = scad_values()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    tmp = tempfile.mkdtemp(prefix="uno_v03_fit_")
    try:
        with zipfile.ZipFile(BOARD_ZIP) as z:
            objname = [n for n in z.namelist() if n.endswith(".obj")][0]
            z.extractall(tmp)
        board = imported(bpy.ops.wm.obj_import, filepath=os.path.join(tmp, objname),
                         forward_axis="Y", up_axis="Z")
        board.name = "board"
        base = imported(bpy.ops.wm.stl_import, filepath=export_stl("base", tmp),
                        forward_axis="Y", up_axis="Z")
        base.name = "base"
        lid = imported(bpy.ops.wm.stl_import, filepath=export_stl("lid", tmp),
                       forward_axis="Y", up_axis="Z")
        lid.name = "lid"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    bt, bverts, bpolys = tree_of(board)
    lo = Vector((min(v.x for v in bverts), min(v.y for v in bverts), min(v.z for v in bverts)))
    hi = Vector((max(v.x for v in bverts), max(v.y for v in bverts), max(v.z for v in bverts)))
    print("board bounds", fmt(lo), fmt(hi))
    if not (abs(lo.x) < 0.5 and abs(hi.x - 190) < 0.5 and abs(hi.z - 30) < 1.0):
        print("FAIL: board model is not in the expected frame (axis import problem)")
        sys.exit(1)

    failures = []
    # The windows are closed, so the whole board (connectors included) must fit
    # inside the cavity outline to drop straight down into the base.
    print("board footprint x %.1f..%.1f, y %.1f..%.1f; cavity x %.1f..%.1f, y %.1f..%.1f"
          % (lo.x, hi.x, lo.y, hi.y, cav_x[0], cav_x[1], cav_y[0], cav_y[1]))
    if lo.x <= cav_x[0] or hi.x >= cav_x[1] or lo.y <= cav_y[0] or hi.y >= cav_y[1]:
        failures.append("board footprint does not fit inside the cavity, so it can't drop in")
    for part in (base, lid):
        ht, _, _ = tree_of(part)
        pairs = bt.overlap(ht)
        if pairs:
            pts = [sum((bverts[i] for i in bpolys[a]), Vector()) / len(bpolys[a]) for a, _ in pairs]
            for b in clusters(pts):
                failures.append("%s hits the board: %s .. %s" % (part.name, fmt(b[0]), fmt(b[1])))
        print("%-4s vs board: %d overlapping face pairs" % (part.name, len(pairs)))

    boxes, names = [], []
    for c in conns:
        name, side, x0, x1, z0, z1, pw, ph, _ = c
        if pw <= 0:
            continue
        xc, zc = (x0 + x1) / 2, (z0 + z1) / 2
        if side == "N":
            ys = (cav_y[1] - 0.5, cav_y[1] + wall + PLUG_REACH)
        else:
            ys = (cav_y[0] - wall - PLUG_REACH, cav_y[0] + 0.5)
        boxes.append((xc - pw / 2, xc + pw / 2, ys[0], ys[1], zc - ph / 2, zc + ph / 2))
        names.append(name)
    keep = box_mesh("plug_keepouts", boxes)
    kt, _, _ = tree_of(keep)
    for part in (base, lid):
        ht, _, _ = tree_of(part)
        hit = sorted({names[a // 6] for a, _ in kt.overlap(ht)})
        for n in hit:
            failures.append("%s blocks the %s plug" % (part.name, n))
        print("%-4s vs plug keep-outs: %s" % (part.name, ", ".join(hit) or "clear"))

    # Snap lid. Seated (raised 0.05 mm to avoid coplanar contact): the lid must
    # not touch the base anywhere, so every barb sits inside its pocket.
    # Lifted past the play: every barb must hit the top of its pocket, so each
    # tab actually holds the lid down.
    seated = lid_base_contacts(base, lid, 0.05)
    if seated:
        for b in clusters(seated):
            failures.append("seated lid overlaps the base: %s .. %s" % (fmt(b[0]), fmt(b[1])))
    print("lid vs base, seated: %d overlapping face pairs" % len(seated))
    lifted = lid_base_contacts(base, lid, snap["play"] + 0.15)
    caught = {("x0" if p.x < 95 else "x1", min(snap["y"], key=lambda s: abs(s - p.y)))
              for p in lifted if min(abs(s - p.y) for s in snap["y"]) <= snap["w"]}
    want = {(e, s) for e in ("x0", "x1") for s in snap["y"]}
    stray = [p for p in lifted if min(abs(s - p.y) for s in snap["y"]) > snap["w"]]
    print("lid lifted %.2f mm: tabs catching %d/%d" % (snap["play"] + 0.15, len(caught), len(want)))
    for e, s in sorted(want - caught):
        failures.append("snap tab at the %s end, y=%g, does not catch" % (e, s))
    if stray:
        failures.append("lifted lid hits the base away from the tabs (%d faces)" % len(stray))

    lt, _, _ = tree_of(lid)
    hit = lt.ray_cast(Vector(((cav_x[0] + cav_x[1]) / 2, (cav_y[0] + cav_y[1]) / 2, snap["split"] + 1)),
                      Vector((0, 0, 1)))
    if hit[0] is None:
        failures.append("no lid ceiling above the cavity centre")
    else:
        vertical, slanted = drip_escapes(lt, cav_x, cav_y, snap["split"], hit[0].z)
        print("drip check: %d straight-up and %d 45-degree paths out of the lid" % (len(vertical), len(slanted)))
        for b in clusters(vertical):
            failures.append("open straight up through the lid top: %s .. %s" % (fmt(b[0]), fmt(b[1])))
        for b in clusters(slanted):
            failures.append("open at 45 degrees through a lid wall: %s .. %s" % (fmt(b[0]), fmt(b[1])))

    up_gap = min((h[3] for v in bverts if v.z > 5
                  for h in [lt.ray_cast(v, Vector((0, 0, 1)))] if h[0] is not None), default=None)
    ft, _, _ = tree_of(base)
    down_gap = min((h[3] for v in bverts if v.z < -1.75
                    for h in [ft.ray_cast(v, Vector((0, 0, -1)))] if h[0] is not None), default=None)
    print("lid gap above parts: %.2f mm (min %.1f)" % (up_gap, MIN_LID_GAP))
    print("floor gap below leads: %.2f mm (min %.1f)" % (down_gap, MIN_FLOOR_GAP))
    if up_gap < MIN_LID_GAP:
        failures.append("lid only %.2f mm above the tallest part" % up_gap)
    if down_gap < MIN_FLOOR_GAP:
        failures.append("floor only %.2f mm below the lowest lead" % down_gap)

    render_previews(board, base, lid, keep)

    if failures:
        print("FIT CHECK FAILED")
        for f in failures:
            print("  - " + f)
        sys.exit(1)
    print("FIT CHECK PASSED")
    sys.exit(0)


def render_previews(board, base, lid, keep):
    keep.hide_render = True
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.shading.show_cavity = True
    scene.render.resolution_x, scene.render.resolution_y = 1600, 1000
    scene.render.film_transparent = False
    for mat in board.data.materials:
        node = mat.node_tree.nodes.get("Principled BSDF") if mat and mat.node_tree else None
        if node:
            mat.diffuse_color = node.inputs["Base Color"].default_value
    for obj, rgba in ((base, (0.80, 0.82, 0.86, 1)), (lid, (0.35, 0.55, 0.85, 1))):
        mat = bpy.data.materials.new(obj.name + "_mat")
        mat.diffuse_color = rgba
        obj.data.materials.clear()
        obj.data.materials.append(mat)

    target = bpy.data.objects.new("target", None)
    scene.collection.objects.link(target)
    target.location = (95, 55, 5)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    cam.data.lens = 45
    cam.data.clip_end = 5000
    track = cam.constraints.new("TRACK_TO")
    track.target = target
    scene.camera = cam

    os.makedirs(PREVIEWS, exist_ok=True)
    centre = (95, 55, 5)
    views = [
        ("logic_side.png", (95, -330, 230), (0, 0, 60), False, centre),    # USB, CAN, I2C, LEDs
        ("power_side.png", (95, 440, 230), (0, 0, 60), False, centre),     # XT60, XT30s, PH5s
        ("open_top.png", (95, -120, 420), (0, 0, 0), True, centre),        # board in the base
        ("closed.png", (-160, -260, 220), (0, 0, 0), False, centre),       # assembled
        ("snap_tabs.png", (-120, -40, 45), (0, 0, 12), False, (0, 55, 5)), # lid lifted off its tabs
    ]
    for fname, cam_loc, lid_off, hide_lid, look_at in views:
        target.location = look_at
        cam.location = cam_loc
        lid.location = lid_off
        lid.hide_render = hide_lid
        scene.render.filepath = os.path.join(PREVIEWS, fname)
        bpy.ops.render.render(write_still=True)
    lid.location = (0, 0, 0)
    lid.hide_render = False
    print("previews written to", PREVIEWS)


main()
