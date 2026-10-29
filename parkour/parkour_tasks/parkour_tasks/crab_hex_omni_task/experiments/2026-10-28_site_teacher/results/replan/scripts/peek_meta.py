import json, sys
from pathlib import Path
for p in sys.argv[1:]:
    rm = json.loads((Path(p) / "run_meta.json").read_text())
    print("==", p)
    for k in ("terrain_source", "env_overrides", "env_vars", "hold_dirs", "hold_faces", "hold_speeds", "travel_yaw_by_hold", "dt", "num_envs", "command_frame", "heading_control_stiffness"):
        print(" ", k, json.dumps(rm.get(k))[:900])
