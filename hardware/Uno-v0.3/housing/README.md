# Uno v0.3 leg-board housing

This is a printed base and lid for the v0.3 per-leg controller board (KRB-UNO-003, 190 × 110 mm). All six boards are identical, so print six sets.

![power side](previews/power_side.png)

## Files

| File | What it is |
|---|---|
| `uno_v03_housing.scad` | The parametric model. The board measurements, the connector list and every housing dimension are set at the top of the file. |
| `base.stl`, `lid.stl` | Print-ready parts, already placed for printing. |
| `base.3mf`, `lid.3mf` | Snapmaker J1 slicer projects for the two parts, with the settings below. After changing an STL, reload it in the project. |
| `check_fit.py` | Fit check against the board's real 3D model (see below). |
| `previews/` | Renders that `check_fit.py` writes. |

**Overall size:**
- Assembled: 197 × 120 × 46 mm. The lid's brim adds 5 mm all round at the top.
- Base: 223 × 120 × 31 mm including the ears.
- Lid: 207 × 130 mm, 33 mm tall as printed (with the tabs standing up).

The housing fits both the 2026-11-05 board files in this folder and the 2026-11-09 project in `../pcb/`. They have the same parts in the same places.

## What it does

**Board mounting**
- The board sits on four 6 mm standoffs, using its own four M3 corner holes.
- There are 2.7 mm of air under the lowest through-hole lead.

**Connector and LED windows**
- Every edge connector has a window in the base wall:
  - XT60 power
  - 3× XT30 motor
  - 3× JST-PH 5-pin sensor
  - USB-C
  - 2× JST-PH 4-pin CAN
  - JST-SH I2C
- The four stacked status LEDs show through slots.
- The base wall is solid around each window. So the board is lowered in from above, and the plugs go in from outside afterwards.

**Lid**
- The lid is a cover 2.5 mm above the tallest part (the bulk capacitor C5).
- The top is solid.
- A 5 mm brim runs round the top edge. It has a 45° roof and a flat underside.
- The vent slots run along all four lid walls, just under the brim.
- So anything falling vertically, or at 45° or steeper, has no straight path in. That covers a light sprinkle, sawdust and dust.
- It overlaps the base rim by 3 mm and snaps on with no tools:
  - Four tabs hang down outside the base's short end walls, two at each end.
  - Each tab has a barb that clicks into a pocket in the base wall.
  - The tabs flex 0.8 mm going on.
  - There is 0.2 mm of vertical play.
- **To open:** pull each tab's bottom lip outward with a fingernail and lift that end.
- With the lid on, nothing on the board can be reached. Take the lid off for:
  - the fuses
  - the node-ID switch
  - the BOOT button
  - the SWD header

**Mounting ears and vents**
- Two ears at each short end take #8 wood screws. They have countersinks.
- The base has no floor vents, since it is screwed down flat.
- Air comes in through slots in the base end walls, below the board. It leaves through the vents high on the lid walls.
- The small inlets are the bottleneck, so the solid top costs little airflow.

**Protection:**
- Covered: a short light sprinkle and debris falling from above.
- Not covered:
  - It is not rain-proof.
  - The base's connector windows and the under-board inlets stay open, so side splash at plug height, or a puddle, can still get in.

## Printing

- **Material:** PETG.
  - The lid prints top-down, so the snap tabs grow straight up off the bed and flex across their layer lines. PETG takes that well. ASA and PLA are more likely to crack a tab.
  - PLA is also out because the motor drivers warm the board and the robot works outdoors.
- **Settings:** the 3MF projects use Snapmaker's stock J1 profiles, "0.20 Standard" and "Snapmaker PETG @J1":
  - 0.2 mm layers, 15 % infill, no supports;
  - High Temp Plate, which gives 80 °C for the first layer and 75 °C after (on a textured PEI plate, no glue is needed);
  - the base uses 5 wall loops so the screw ears print almost solid; the lid keeps the stock 3.
- **Base:** print it floor-down, as exported. The tops of the windows are bridges, the widest about 20 mm.
- **Lid:** print it top-down, as exported. No supports are needed:
  - the brim prints as a 45° overhang;
  - each snap tab's root pad has a 45° chamfer, so the tab grows out of the wall;
  - the only flat overhangs left are the 2.5 mm vent tops, which print as bridges, and the barbs' 1 mm catch faces, which must stay flat to latch.
- **Bed size:** at least about 225 × 130 mm. A 220 mm bed is too small for the base.

## Hardware per housing (×6 for the robot)

| Qty | Part |
|---|---|
| 4 | M3 heat-set inserts for a 4.0 mm hole, up to 6 mm long, in the standoffs. |
| 4 | M3 × 6 screws, board to standoffs. |
| 4 | #8 countersunk wood screws, ears to the deck. The ears are 5 mm thick, so pick the length for your plywood. |

The lid needs no hardware.

## Assembly

1. Heat-set the 4 inserts.
2. Screw the base to the deck through the ears.
3. Lower the board onto the standoffs, connector edges first, and screw it down.
4. Plug in the cables through the windows. A bus-end board takes the CAN terminator plug in its unused CAN socket.
5. Press the lid down until all four tabs click.

## Changing the model and checking the fit

Regenerate the STLs:

```bash
openscad -D 'part="base"' -o base.stl uno_v03_housing.scad
openscad -D 'part="lid"' -o lid.stl uno_v03_housing.scad
```

Then run the fit check from the repo root. It needs `openscad` on the PATH and Blender 4 or newer.

```bash
blender -b --python hardware/Uno-v0.3/housing/check_fit.py
```

**What the check does:**
- Exports both parts in the board frame.
- Imports the board's real OBJ, from `../3D_PCB-001 - Main Controller PCB_2026-11-05.zip`.
- Fails, with the location of the problem, on any of:
  - the board not dropping straight into the cavity;
  - any housing triangle touching the board mesh;
  - any wall blocking a mating plug's keep-out (the plug outline from the connector list, 15 mm out past the wall);
  - the seated lid touching the base anywhere (a barb missing its pocket);
  - any of the four barbs failing to catch on its pocket when the lid is lifted just past its play;
  - any straight path out of the lid cavity, either straight up or at 45° through a wall vent (that is, a way in for falling debris);
  - the lid less than 2 mm above the parts;
  - the floor less than 1 mm below the leads.
- Rewrites `previews/`, including `snap_tabs.png`.

On 2026-12-13 the brimmed snap lid passed:
- 0 board overlaps;
- all plug keep-outs clear;
- the seated lid touches the base nowhere;
- 4/4 tabs catch;
- 0 drip paths (straight up or at 45°);
- lid gap 2.49 mm;
- floor gap 2.70 mm.

**Proof that the check can fail:** seven deliberately broken copies were each caught:
- brim cut to 2 mm (45° paths in through the vents);
- one hole in the top (straight-up path);
- lid 1 mm into the bulk cap;
- XT60 window smaller than the plug;
- end wall moved into the edge connectors;
- pockets shifted 3 mm off the tabs (seated-overlap check);
- barbs too short to reach the wall (latch check, 0/4 catch).

## Open points (check on the first print)

- **The snap feel is untested.** Clip the lid on and off a few times. It should survive a shake but release with a fingernail.
  - Too stiff, or a tab whitens: lower `snap_depth` or `snap_t`.
  - Too loose: raise `snap_depth`.
  - Re-run the check after any change.

- **Plug outlines are datasheet estimates,** not measured:

  | Plug | Outline (mm) |
  |---|---|
  | XT60 | 16.5 × 9 |
  | XT30 | 10.5 × 5.5 |
  | JST-PH | the header outline |
  | USB-C overmold | 12.5 × 7 |
  | JST-SH | 6 × 4.3 |

  Windows add 1.5 mm a side for the XT and SH plugs and 1.0 mm for the PH and USB-C plugs. Fat USB-C overmolds (over ~13 × 8 mm) won't fit.
- **The wall between the USB-C and CAN-A windows is 1.3 mm wide.** It prints, but it is the weakest spot.
- **The JST-SH I2C socket sits 0.7 mm back from the board edge.** That puts it about 5.5 mm behind the outer wall face, so the plug is reachable but fiddly.
