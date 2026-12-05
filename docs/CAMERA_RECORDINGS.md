# Fleet camera recordings

This guide covers **fleet camera (and proprioception) recordings**: how segments are written on the robot, uploaded to S3, downloaded for offline use, **replayed** with the committed H.265 decode tool, and consumed for training or analysis.
*To prevent rosbags from uploading to S3, set both `data_collector` and `bags_offload` to `false` in `/etc/krabby/locomotion.json`.*

ToF leg-camera index (sim → Orin → teleop → this path): [TOF_LEG_CAMERAS.md](TOF_LEG_CAMERAS.md).

Operator / format detail lives elsewhere — this doc does not restate the full collector contract:

- [DATA_COLLECTOR.md](DATA_COLLECTOR.md) — topics, rates, H.265 encode, bag rotation
- [SENSOR_INTERFACE.md](SENSOR_INTERFACE.md) — catalog cameras and channels
- [SEN0581_SETUP.md](SEN0581_SETUP.md) — physical ToF cameras on Orin
- [JETSON_DEPLOYMENT.md](JETSON_DEPLOYMENT.md) — enabling collector / offload on a kit
- [PUBLISHING.md](PUBLISHING.md) — locomotion `release-latest` (must include `krabby-data-collection`)
- [fleet/ENROLL.md](../fleet/ENROLL.md) — device cert via on-device CSR (`krabby enroll`)
- [fleet/infra/control-plane.md](../fleet/infra/control-plane.md) — `KrabBags` CDK resources

> Bucket and thing names change per environment. Prefer `fleet/config/fleet.toml` `[bags] bucket` or CFN output `KrabBagsBucketName` over any hard-coded example here.

---

## 1. What is in a segment (summary)

Each **closed** segment is a **rosbag2 v9 / MCAP** directory (`metadata.yaml` + mcap), default **~5 minutes**. Default content:

- Cameras as H.265 `sensor_msgs/CompressedImage` on `/camera/{catalog_id}/{channel}_h265`:
  - `front_rgbd` — RGB + depth @ 10 Hz
  - `belly_left_tof`, `belly_right_tof`, `rear_tof` — depth-only @ 20 Hz
- Proprioception: `/joints/state`, `/joints/command`, `/imu`, `/base/twist`.

Depth is 8-bit quantized over the catalog meter range before HEVC; decode recovers float32 meters from `format`’s `range=` metadata.

Full topic map, YAML knobs, and rotation/quota rules: [DATA_COLLECTOR.md](DATA_COLLECTOR.md).

---

## 2. End-to-end data path

```text
HAL observations  →  in-process collector  →  /var/krabby/bags/krabby_<seq>_<YYYYMMDD_HHMMSS>/
                         ↓ (segment closes; active open segment is never uploaded)
                   krabby agent offloader
                         ↓ (device cert → IoT credential provider → temp AWS creds)
                   s3://<KrabBags>/<thing>/<YYYY-MM-DD>/<HHMMSS>_<seq>/
                         ↓ (HeadObject size verify)
                   local segment deleted
```

**Not** `KrabReportedImages` (small teleop/UI stills). Camera archives are **`KrabBags`** only.

**Retention:** after a successful upload the robot **deletes the local** segment; objects in **`KrabBags` stay**. The bucket uses an S3 lifecycle rule that moves objects to **Intelligent-Tiering** and has **no expiration** (unlike `KrabReportedImages`, which expires after 30 days). Stack teardown also **RETAIN**s the bucket so fleet driving data is not wiped with the ControlPlane stack.

---

## 3. Authentication (upload vs download)

Two different identities — do not mix them:

| Actor | Authenticates with | Needs |
|-------|--------------------|--------|
| Robot offloader | Device X.509 → IoT role alias → short-lived AWS creds | `bags_offload: true`, closed segment; pauses during portal teleop viewer session |
| Offline consumer (laptop / CI) | AWS SSO / IAM / OIDC profile (e.g. `AWS_PROFILE=krabby`) | `s3:ListBucket` + `s3:GetObject` on `KrabBags` |
| `krabby enroll` | `krabby-enroll` access key | Enroll APIs only — **not** bag upload/download |

- Robot certs stay on the Orin; never copy device private keys to laptops.
- ControlPlane does **not** auto-grant every account user bag read — an admin must attach list/get for researchers.
- Fleet portal (Cognito) login is unrelated to bag-bucket IAM.

Upload plumbing (role alias, `KrabBagsUploadRole`, bucket hardening): [control-plane.md](../fleet/infra/control-plane.md). Device enroll: [ENROLL.md](../fleet/ENROLL.md).

---

## 4. Robot prerequisites (operator)

Skip if segments already appear in S3. Short checklist; details in [JETSON_DEPLOYMENT.md](JETSON_DEPLOYMENT.md) and [PUBLISHING.md](PUBLISHING.md):

1. Release locomotion image includes pinned `krabby-data-collection` (`release/*` promotes `release-latest`; `main` alone does not).
2. `/etc/krabby/locomotion.json`: `"data_collector": true`, `"bags_offload": true`.
3. IoT config has `credential_endpoint`, `bags_bucket`, `bags_role_alias` (re-enroll or hand-edit).
4. Drive ≥ one closed segment (~5 min). Offload **pauses while a portal teleop viewer session is active** (browser signaling); it resumes after the viewer goes quiet (~10s without `hello`/`offer`/`ping`). Closing the teleop browser is enough — you do **not** need to stop locomotion just to drain S3.

Host bags dir: `/var/krabby/bags` → container `/data/krabby_bags`.

---

## 5. Find and download segments from S3

Use an AWS identity with **list/get** on `KrabBags` (§3) — typically a laptop SSO/IAM profile (e.g. `krabby`). The **robot device cert is for upload only**; it is not used for `aws s3 sync` on your laptop.

```bash
export AWS_PROFILE=krabby   # or your KrabBags-read profile
aws sts get-caller-identity
# if expired: aws sso login --profile krabby

# From fleet.toml [bags] bucket, or:
# aws cloudformation describe-stacks --stack-name ControlPlaneStack \
#   --query "Stacks[0].Outputs[?OutputKey=='KrabBagsBucketName'].OutputValue" --output text
BUCKET=controlplanestack-krabbags1adb796a-pwhkt6yzgph0
THING=<iot-thing-name>   # e.g. orin1
DATE=<YYYY-MM-DD>        # e.g. 2026-12-04

aws s3 ls "s3://${BUCKET}/${THING}/${DATE}/"

SEG=<HHMMSS>_<seq>       # e.g. 222648_000007
mkdir -p ~/krabby_bags/${THING}/${DATE}/${SEG}
aws s3 sync \
  "s3://${BUCKET}/${THING}/${DATE}/${SEG}/" \
  ~/krabby_bags/${THING}/${DATE}/${SEG}/

ls -la ~/krabby_bags/${THING}/${DATE}/${SEG}/
# must show metadata.yaml + *.mcap — empty dir means sync failed (usually credentials)
```

Key layout:

```text
s3://<bucket>/<thing-name>/<YYYY-MM-DD>/<HHMMSS>_<seq>/metadata.yaml
s3://<bucket>/<thing-name>/<YYYY-MM-DD>/<HHMMSS>_<seq>/…mcap…
```

After a successful offload, that segment is **removed** from `/var/krabby/bags` on the robot.

---

## 6. Replay (decode H.265 bags)

**What decode does:** on the robot, camera frames are stored **compressed as H.265** inside the bag. `python -m data_collection.tools.decode_h265` reads those compressed topics, runs an HEVC decoder, and writes **numeric frames** (`.npy`) you can plot or feed to ML. It is not training by itself — only decompression + depth dequantization.

| Input topic style | Output |
|-------------------|--------|
| ToF / front **depth** | float32 **meters**, HxW (ToF ≈ 100×100; range from `format`, e.g. `hevc; range=0.15,1.5`) |
| Front **RGB** | uint8 HxWx3 RGB |

### One-time env on the analysis machine

```bash
cd /path/to/krabby-research
python3 -m venv ~/.venv-bags && source ~/.venv-bags/bin/activate
pip install -U pip
pip install -e ./data_collection
pip install opencv-python-headless matplotlib
```

OpenCV is the preferred decoder. Without it, the tool falls back to GStreamer and needs system PyGObject (`gi`) — otherwise you see `No module named 'gi'`.

### Inspect the bag (optional)

```bash
BAG=~/krabby_bags/${THING}/${DATE}/${SEG}
ros2 bag info "$BAG"   # if ROS 2 is available
# ros2 bag play "$BAG"  # generic ROS tooling; H.265 topics stay compressed
```

For listing topics without a ROS distro, use `rosbags` `AnyReader` — see [DATA_COLLECTOR.md](DATA_COLLECTOR.md#playback).

### Decode with `decode_h265`

```bash
source ~/.venv-bags/bin/activate
BAG=~/krabby_bags/${THING}/${DATE}/${SEG}
ls -la "$BAG"   # confirm metadata.yaml exists before decode
```

**ToF depth** → `.npy` under `--out-dir` (e.g. `/tmp/belly_left_depth/belly_left_tof_depth_00000.npy`):

```bash
python -m data_collection.tools.decode_h265 "$BAG" \
  --catalog-id belly_left_tof --channel depth --out-dir /tmp/belly_left_depth

ls /tmp/belly_left_depth | head
```

**Front RGB** → `.npy` frames (`{catalog_id}_{channel}_{NNNNN}.npy`):

```bash
python -m data_collection.tools.decode_h265 "$BAG" \
  --catalog-id front_rgbd --channel rgb --out-dir /tmp/front_rgb
```

**Front depth** (optional):

```bash
python -m data_collection.tools.decode_h265 "$BAG" \
  --catalog-id front_rgbd --channel depth --out-dir /tmp/front_depth
```

**Quantization check** (synthetic only — **does not** open the bag or write frames):

```bash
python -m data_collection.tools.decode_h265 "$BAG" \
  --catalog-id belly_left_tof --channel depth --check-roundtrip
```

Success looks like `decoded N frame(s) range=(…)` and `wrote N .npy files under …`. HEVC warnings (`PPS id out of range`, missing POC refs) are common when decoding concatenated annex-B units; they are OK if files were written.

Raw `camera_encode: raw` bags use normal image topics; `decode_h265` is for the H.265 path only. Collector encode/rotation details: [DATA_COLLECTOR.md](DATA_COLLECTOR.md).

---

## 7. Analysis / training consumption

No in-tree Dataset class is required. Each closed segment is a short, time-aligned clip you can treat as one training sample (or split further):

| Modality | How to get arrays |
|----------|-------------------|
| Front RGB / depth | `decode_h265 … --catalog-id front_rgbd --channel rgb\|depth` |
| ToF depth (`belly_left_tof`, `belly_right_tof`, `rear_tof`) | `decode_h265 … --channel depth` → float32 meters `.npy` |
| Joints / IMU / twist | Read `/joints/*`, `/imu`, `/base/twist` with `rosbags` (or `ros2 bag`) |

Practical pattern:

1. Download segment dirs under `~/krabby_bags/<thing>/<date>/…` (§5).
2. Pre-decode cameras with `decode_h265` to `.npy` (§6), or stream with `rosbags` and decode in workers.
3. Load `.npy` for plots / stats / ML; align modalities by **message timestamps** (do not assume `hz × duration` frame counts).
4. Treat 8-bit depth quantization as part of the sensor model.

**Load + preview:**

```bash
source ~/.venv-bags/bin/activate
python - <<'PY'
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

frames = sorted(Path("/tmp/belly_left_depth").glob("*.npy"))
depth = np.load(frames[0])  # float32 meters, HxW (ToF ≈ 100×100)
print(frames[0].name, depth.shape, depth.dtype, float(depth.min()), float(depth.max()))

plt.imshow(depth, vmin=0.15, vmax=1.5)
plt.colorbar(label="meters")
plt.title(frames[0].name)
plt.savefig("/tmp/belly_left_depth_preview.png")  # headless-safe
print("wrote /tmp/belly_left_depth_preview.png")
PY
```

---

## 8. Common issues

| Symptom | Likely cause |
|---------|----------------|
| Nothing in S3 | Collector/offload flags off; segment still open; portal teleop viewer session holding offload; image missing `krabby-data-collection`; missing `credential_endpoint` / bags bucket in IoT config |
| `AssumeRoleWithCertificate` / credential fetch fails | Device policy missing `AssumeBagsUploadRole`; wrong role alias; cert not attached to thing/policy |
| `Unable to locate credentials` on `aws s3` | Set `AWS_PROFILE` (e.g. `krabby`) / `aws sso login`; robot cert ≠ laptop download identity |
| AccessDenied on `aws s3 ls/sync` | Your user/role lacks read on `KrabBags` (upload role ≠ download identity) |
| Empty local download dir / `Expected metadata file` | Sync never succeeded — fix AWS then re-`aws s3 sync`; do not decode an empty folder |
| `No module named 'yaml'` / import errors | Activate venv with `pip install -e ./data_collection` |
| `No module named 'gi'` | Install `opencv-python-headless` (preferred) or system PyGObject + GStreamer for the fallback path |
| Empty local `/var/krabby/bags` but no objects you can see | Offload may have succeeded under another account/prefix, or your principal cannot list the bucket |
| Can’t decode HEVC | Missing OpenCV/GStreamer decoder plugins |
| Depth looks stepped / coarse | Expected 8-bit quant over the configured meter range |
| NVENC / appsink errors in collector logs but bags keep growing | Sticky fallback to `x265enc` after NVENC open/encode failure — recordings are still valid (see [DATA_COLLECTOR.md](DATA_COLLECTOR.md)) |
