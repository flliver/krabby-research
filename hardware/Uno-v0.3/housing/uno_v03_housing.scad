// Krabby Uno v0.3 leg-board housing: printed base + lid.
//
// Frame: the board's Gerber origin, board top surface at z = 0. This is the
// frame of the board's 3D model (../3D_PCB-001 - Main Controller PCB_2026-11-05.zip),
// so check_fit.py can test the housing against the real board mesh.
// Board measurements are from the 2026-11-05 OBJ/Gerbers; the 2026-11-09
// project in ../pcb/ has the same part placement.
//
// Export:
//   openscad -D 'part="base"' -o base.stl uno_v03_housing.scad
//   openscad -D 'part="lid"'  -o lid.stl  uno_v03_housing.scad
// for_print=true (default) places each part for printing: base on its floor,
// lid upside down on its top. for_print=false leaves both in the board frame.

part = "base";      // "base" | "lid"
for_print = true;

$fn = 48;
eps = 0.01;

// ---------------- board (measured) ----------------
pcb_bottom = -1.7;                 // lowest board-substrate face in the OBJ
board_holes = [[3, 3], [187, 3], [3, 107], [187, 107]];   // M3, 3.2 mm
tallest = 30.0;                    // C5 bulk cap top above the board top

// Edge connectors and status LEDs, measured from the OBJ.
// [name, side, x0, x1, z0, z1, plug_w, plug_h, margin]
//   side "N" = y+ edge (power/motor), "S" = y- edge (logic/LEDs)
//   x0..x1, z0..z1: the receptacle's outline at the board edge
//   plug_w x plug_h: mating plug outline (datasheet estimate; 0 = no plug)
//   margin: clearance added on every side of the larger of the two outlines
// check_fit.py parses this list: keep it plain numbers and strings.
connectors = [
  ["XT60 power in",   "N",  16.5,  30.0,  1.2,  7.6, 16.5, 9.0, 1.5],
  ["XT30 motor 1",    "N",  63.9,  72.4,  0.9,  4.5, 10.5, 5.5, 1.5],
  ["PH5 sensor 1",    "N",  77.7,  89.6,  0.0,  4.7, 11.9, 4.7, 1.0],
  ["XT30 motor 2",    "N", 110.0, 118.5,  0.9,  4.5, 10.5, 5.5, 1.5],
  ["PH5 sensor 2",    "N", 123.8, 135.7,  0.0,  4.7, 11.9, 4.7, 1.0],
  ["XT30 motor 3",    "N", 156.1, 164.6,  0.9,  4.5, 10.5, 5.5, 1.5],
  ["PH5 sensor 3",    "N", 169.9, 181.8,  0.0,  4.7, 11.9, 4.7, 1.0],
  ["USB-C",           "S",  14.7,  23.6, -0.6,  3.2, 12.5, 7.0, 1.0],
  ["PH4 CAN A",       "S",  28.7,  38.6,  0.0,  4.7,  9.9, 4.7, 1.0],
  ["PH4 CAN B",       "S",  43.6,  53.5,  0.0,  4.7,  9.9, 4.7, 1.0],
  ["SH4 I2C",         "S",  58.5,  64.5,  0.0,  2.9,  6.0, 4.3, 1.5],
  ["LED stack 1",     "S", 122.7, 127.1,  0.0, 15.3,  0.0, 0.0, 0.8],
  ["LED stack 2",     "S", 137.2, 141.6,  0.0, 15.3,  0.0, 0.0, 0.8],
  ["LED stack 3",     "S", 151.6, 156.0,  0.0, 15.3,  0.0, 0.0, 0.8],
  ["LED stack 4",     "S", 166.1, 170.5,  0.0, 15.3,  0.0, 0.0, 0.8]
];

// ---------------- housing ----------------
wall = 2.4;
floor_t = 3;
cav_x = [-1, 191];                 // inner cavity; 1 mm around the board in x
cav_y = [-2.5, 112.5];             // clears the 2 mm connector overhang in y
standoff_h = 6;                    // floor top to board bottom
standoff_d = 8;
floor_top = pcb_bottom - standoff_h;
z0 = floor_top - floor_t;          // base underside
split = 20;                        // base/lid split, above the board top
lid_under = tallest + 2.5;         // 2.5 mm over the tallest part
lid_top_t = 2.4;
z_top = lid_under + lid_top_t;
rabbet_h = 3;                      // lid skirt overlaps the base rim by this
rabbet_t = 1.2;                    // base keeps the inner 1.2 mm of its wall there
fit = 0.2;

insert_d = 4.0;                    // M3 heat-set insert hole (board standoffs)
insert_depth = 6.5;

out_x = [cav_x[0] - wall, cav_x[1] + wall];
out_y = [cav_y[0] - wall, cav_y[1] + wall];

// Snap tabs: two hang from each short end of the lid, outside the base wall,
// and their barbs click into pockets in the base wall. check_fit.py parses
// snap_* values: keep them plain numbers.
snap_y = [25, 85];                 // tab centres on each short end
snap_w = 14;                       // tab width
snap_t = 1.6;                      // tab thickness
snap_gap = 0.2;                    // tab to base wall
snap_catch = 5;                    // z of the barb's flat catch face
snap_depth = 0.8;                  // barb reach into the pocket (= tab flex when closing)
snap_full = 1.0;                   // barb height at full depth
snap_ramp = 2.0;                   // lead-in ramp below the barb
snap_play = 0.2;                   // vertical play between catch face and pocket top
snap_pocket = 1.0;                 // pocket depth into the base wall
snap_root = 4;                     // root pad above the split, fused to the lid wall
snap_lip = 1.2;                    // outward fingernail lip at the tab bottom
snap_bot = snap_catch - snap_full - snap_ramp;

ear_y = [25, 85];                  // two ears on each short (x) end
ear_len = 13;
ear_w = 16;
ear_t = 5;
ear_hole = 4.6;                    // #8 wood screw clearance
ear_csk = 9.4;                     // 90-degree countersink diameter

vent_w = 2.5;
vent_pitch = 6;
vent_z = [25.4, 29.9];             // lid wall vents; tops meet the brim underside
brim = 5;                          // 45-degree brim round the lid top (z_top - brim = 29.9)

// ---------------- helpers ----------------
module box(x, y, z) {              // box from [x0,x1] x [y0,y1] x [z0,z1]
  translate([x[0], y[0], z[0]]) cube([x[1] - x[0], y[1] - y[0], z[1] - z[0]]);
}

// Place a 2D profile drawn in (u, z) on a short end: u is measured outward
// from that end's outer wall face, z is height. It spans y_c +- w/2.
module at_end(dir, y_c, w) {       // dir = -1 for the x0 end, +1 for the x1 end
  translate([dir < 0 ? out_x[0] : out_x[1], y_c + w / 2, 0])
    mirror([dir < 0 ? 1 : 0, 0, 0]) rotate([90, 0, 0]) linear_extrude(height = w) children();
}

// Tab profile: free tab outside the wall, inward barb (flat catch on top,
// lead-in ramp below), fingernail lip at the bottom, root pad fused to the lid wall.
module snap_tab_2d() {
  polygon([
    [snap_gap, split + eps],
    [snap_gap, snap_catch],
    [-snap_depth, snap_catch],
    [-snap_depth, snap_catch - snap_full],
    [snap_gap, snap_bot],
    [snap_gap + snap_t + snap_lip, snap_bot],
    [snap_gap + snap_t + snap_lip, snap_bot + 0.8],
    [snap_gap + snap_t, snap_bot + 0.8 + snap_lip],
    [snap_gap + snap_t, split + eps]]);
  // root pad, its top chamfered 45 degrees back to the wall face so the tab
  // grows out of the wall without supports when the lid prints top-down
  polygon([
    [-0.5, split],
    [snap_gap + snap_t, split],
    [snap_gap + snap_t, split + snap_root],
    [0, split + snap_root + snap_gap + snap_t],
    [-0.5, split + snap_root + snap_gap + snap_t]]);
}

// Pocket in the base wall that the barb clicks into.
module snap_pocket_2d() {
  translate([-snap_pocket, snap_bot - 0.3])
    square([snap_pocket + 1, snap_catch + snap_play - (snap_bot - 0.3)]);
}

// Window through the N or S wall for one connector row.
module window(c) {
  xc = (c[2] + c[3]) / 2;
  zc = (c[4] + c[5]) / 2;
  w = max(c[3] - c[2], c[6]) + 2 * c[8];
  h = max(c[5] - c[4], c[7]) + 2 * c[8];
  ys = c[1] == "N" ? [cav_y[1] - 1, out_y[1] + 1] : [out_y[0] - 1, cav_y[0] + 1];
  box([xc - w / 2, xc + w / 2], ys, [zc - h / 2, zc + h / 2]);
}

module ear(x_wall, dir, y) {       // dir = -1 for the x0 end, +1 for the x1 end
  hx = x_wall + dir * (ear_len - ear_w / 2);
  difference() {
    hull() {
      box(dir < 0 ? [x_wall - eps, x_wall + 1] : [x_wall - 1, x_wall + eps],
          [y - ear_w / 2, y + ear_w / 2], [z0, z0 + ear_t]);
      translate([hx, y, z0]) cylinder(d = ear_w, h = ear_t);
    }
    translate([hx, y, z0 - 1]) cylinder(d = ear_hole, h = ear_t + 2);
    translate([hx, y, z0 + ear_t - (ear_csk - ear_hole) / 2])
      cylinder(d1 = ear_hole, d2 = ear_csk, h = (ear_csk - ear_hole) / 2 + eps);
  }
}

// Vertical vent slots through both short (x) walls, z range zr.
// skip_tabs leaves solid wall around the snap-tab roots.
module short_wall_vents(zr, skip_tabs = false) {
  for (y = [12 : vent_pitch : 98])
    if (!skip_tabs || min([for (s = snap_y) abs(y + vent_w / 2 - s)]) > snap_w / 2 + 2) {
      box([out_x[0] - 1, cav_x[0] + 1], [y, y + vent_w], zr);
      box([cav_x[1] - 1, out_x[1] + 1], [y, y + vent_w], zr);
    }
}

// ---------------- parts ----------------
module base() {
  difference() {
    union() {
      difference() {
        box(out_x, out_y, [z0, split]);
        box(cav_x, cav_y, [floor_top, split + 1]);
        // rabbet: thin the top of the wall to its inner rabbet_t
        difference() {
          box([out_x[0] - 10, out_x[1] + 10], [out_y[0] - 10, out_y[1] + 10],
              [split - rabbet_h, split + 1]);
          box([cav_x[0] - rabbet_t, cav_x[1] + rabbet_t],
              [cav_y[0] - rabbet_t, cav_y[1] + rabbet_t], [split - rabbet_h - 1, split + 2]);
        }
      }
      for (h = board_holes)
        translate([h[0], h[1], floor_top - eps])
          cylinder(d = standoff_d, h = pcb_bottom - 0.05 - floor_top + eps);
      for (y = ear_y) {
        ear(out_x[0], -1, y);
        ear(out_x[1], 1, y);
      }
    }
    for (h = board_holes)
      translate([h[0], h[1], pcb_bottom - 0.05 - insert_depth]) cylinder(d = insert_d, h = insert_depth + 1);
    for (d = [-1, 1], y = snap_y) at_end(d, y, snap_w + 1) snap_pocket_2d();
    for (c = connectors) window(c);
    // airflow under the board, above the ears
    short_wall_vents([z0 + ear_t + 0.5, pcb_bottom - 0.5]);
  }
}

module lid() {
  difference() {
    union() {
      box(out_x, out_y, [split, z_top]);
      // skirt over the base's rabbet
      difference() {
        box(out_x, out_y, [split - rabbet_h, split + eps]);
        box([cav_x[0] - rabbet_t - fit, cav_x[1] + rabbet_t + fit],
            [cav_y[0] - rabbet_t - fit, cav_y[1] + rabbet_t + fit],
            [split - rabbet_h - 1, split + 1]);
      }
      for (d = [-1, 1], y = snap_y) at_end(d, y, snap_w) snap_tab_2d();
      // brim: 45-degree roof round the top edge; its flat underside shades the vents
      hull() {
        box(out_x, out_y, [z_top - eps, z_top]);
        box([out_x[0] - brim, out_x[1] + brim], [out_y[0] - brim, out_y[1] + brim],
            [z_top - brim, z_top - brim + eps]);
      }
    }
    box(cav_x, cav_y, [split - 1, lid_under]);
    // no top vents: the top stays solid against sprinkle and sawdust
    // wall vents on all four sides, under the brim
    short_wall_vents(vent_z, skip_tabs = true);
    for (x = [12 : vent_pitch : 176]) {
      box([x, x + vent_w], [out_y[0] - 1, cav_y[0] + 1], vent_z);
      box([x, x + vent_w], [cav_y[1] - 1, out_y[1] + 1], vent_z);
    }
  }
}

if (part == "base") {
  if (for_print) translate([0, 0, -z0]) base();
  else base();
} else if (part == "lid") {
  if (for_print) translate([0, 0, z_top]) rotate([180, 0, 0]) lid();
  else lid();
}
