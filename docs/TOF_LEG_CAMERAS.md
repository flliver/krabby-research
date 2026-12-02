# ToF leg cameras

How the three SEN0581 depth cameras (`belly_left_tof`, `belly_right_tof`, `rear_tof`) fit with the front ZED: simulation, Orin bring-up, teleop tiles, and fleet H.265 → S3 recordings. Use this as the **index**; each slice links to the detail doc and a concrete check.

## Camera set

The robot used to carry two MaixSense side cameras. Those are replaced by **three SEN0581 ToF depth cameras** (belly left, belly right, rear). Together with the front ZED, the active set is four cameras: `front_rgbd` plus the three ToF ids above. MaixSense side catalog entries and their simulated counterparts are gone; the MaixSense driver code remains in the repo for optional lab use.

| Slice | Detail docs | Validate with |
|-------|-------------|----------------|
| Depth-only HAL + Isaac sim | [SENSOR_INTERFACE.md](SENSOR_INTERFACE.md) | `make test-isaacsim` (ToF integ); [walk_tof_preview.py](../scripts/isaac/walk_tof_preview.py) |
| Orin hardware | [SEN0581_SETUP.md](SEN0581_SETUP.md), [JETSON_DEPLOYMENT.md](JETSON_DEPLOYMENT.md) | `sudo krabby install`; `python -m hal.tools.hal_dump` |
| Teleop depth tiles + latency | [TELEOP.md](TELEOP.md), [fleet/FIELD-TELEOP.md](../fleet/FIELD-TELEOP.md) | Fleet portal; g2g method in TELEOP |
| Record / offload / replay | [DATA_COLLECTOR.md](DATA_COLLECTOR.md), [CAMERA_RECORDINGS.md](CAMERA_RECORDINGS.md) | Drive ≥1 closed segment; S3 sync; `decode_h265` |

---

## 1. Simulation (Isaac)

Three rendered ToF prims publish **depth-only** `SensorObservation` channels into `rgbd_by_catalog_id` next to `front_rgbd`. Catalog and channel rules: [SENSOR_INTERFACE.md](SENSOR_INTERFACE.md) (depth-only modality + ToF rows).

**Checks:**

1. **Integration (headless):** under the Isaac test image / `make test-isaacsim`, run the ToF camera integ (`tests/integration/test_isaacsim_tof_cameras.py`). Local helper: `scripts/isaac/run_tof_integ_local.py`. Expect 100×100 depth with a known-distance object in band.
2. **Legs visible:** on an Isaac desktop:

   ```bash
   python scripts/isaac/walk_tof_preview.py --out /tmp/tof_preview_hex --steps 120 \
     --robot hex --usd assets/crab.usda \
     --task Isaac-Crab-Hex-Flat-Walk-Play-v0
   ```

   Confirm feet/legs appear in each **belly** depth preview PNG. Script docstring has Go2 / path notes. (`Isaac-CrabHex-Joystick-v0` does not match `crab.usda` joint names.)

---

## 2. Robot bring-up (Orin)

`sen0581` driver and catalog rows; per-Orin USB serial → role map via udev.

Follow [SEN0581_SETUP.md](SEN0581_SETUP.md) end to end:

1. Plug three SEN0581s (+ ZED); `sudo krabby install`.
2. Verify `/etc/krabby/sen0581.json` roles match mounts; `ls -l /dev/krabby-tof-*`.
3. Reboot; symlinks return without replugging.
4. `python -m hal.tools.hal_dump` — expect `front_rgbd` plus the three ToF ids (depth-only).

Fleet image / device mounts: [JETSON_DEPLOYMENT.md](JETSON_DEPLOYMENT.md).

---

## 3. Teleop depth tiles (sim and robot)

Bootstrap advertises front RGB + front depth preview + three ToF `*_gray16_depth` streams; viewer labels (e.g. belly left/right, rear); defaults check **front RGB + three ToF**.

Details: [TELEOP.md](TELEOP.md) (catalog / labels / g2g). Field path: [fleet/FIELD-TELEOP.md](../fleet/FIELD-TELEOP.md).

**Internet session:**

1. Put the **operator** on a network **independent** of the robot (e.g. laptop/Mac on a **phone cellular hotspot** — not the robot’s Wi‑Fi/LAN).
2. Open the fleet portal, teleop the thing (e.g. `orin1`), select **all five** streams.
3. Confirm tiles labeled, control responsive; QoS may drop fps rather than fail.
4. Warm ~10 s; record ~30 HUD **g2g** samples (~60 s) per [TELEOP.md § glass-to-glass](TELEOP.md). Targets: p95 &lt; 300 ms (1 stream), &lt; 500 ms (4 streams); five streams (front RGB + front depth + three ToF) are the full-stack baseline.

**If ICE stalls on public internet:** fleet coturn must load `/etc/krabby-fleet/turnserver.conf`. Deploy keeps the directory **`0755`** and conf **`root:turnserver` `0640`** so the `turnserver` user can read it (`push-fleet-apps.sh`). A private-only relay candidate usually means conf was not loaded — see [TELEOP.md](TELEOP.md) troubleshooting and [fleet/SETUP-FLEET.md](../fleet/SETUP-FLEET.md) (coturn).

---

## 4. Recording and S3 offload

H.265 camera encode in the collector; collector on the release locomotion image; certificate-based upload to **`KrabBags`**; local delete after verified put.

Operator / consumer path (enable flags, auth, download, decode, training): **[CAMERA_RECORDINGS.md](CAMERA_RECORDINGS.md)**. Encode rates, topics, NVENC→`x265enc` sticky fallback: [DATA_COLLECTOR.md](DATA_COLLECTOR.md).

**Short robot checklist:**

1. Release image includes `krabby-data-collection`; `locomotion.json`: `"data_collector": true`, `"bags_offload": true`.
2. Drive ≥ one closed segment (~5 min). Offload **pauses while the teleop edge WebSocket is connected** (closing the browser alone is not enough if locomotion still dials the edge).
3. Confirm objects under `s3://<KrabBags>/<thing>/<YYYY-MM-DD>/…`, then:

   ```bash
   python -m data_collection.tools.decode_h265 "$BAG" \
     --catalog-id belly_left_tof --channel depth --check-roundtrip
   ```

---

## Related layout

Package / folder map: [FOLDER_LAYOUT.md](FOLDER_LAYOUT.md). Publishing / `release-latest`: [PUBLISHING.md](PUBLISHING.md).
