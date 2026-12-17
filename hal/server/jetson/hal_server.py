"""Jetson HAL server implementation.

"""

import logging
import time
from typing import Any, Optional

import numpy as np

from hal.server import HalServerBase, HalServerConfig
from hal.server.robot_definition import RobotDefinition
from hal.client.data_structures.hardware import (
    HardwareObservations,
    JointCommand,
    SensorObservation,
)
from hal.server.jetson.rgb_depth_camera import RgbDepthCamera
from hal.server.jetson.front_camera_factory import (
    FRONT_RGB_DEPTH_CAMERA_FACTORIES,
    create_front_rgb_depth_camera,
)
from firmware.krabby_mcu import DEFAULT_BAUD
from firmware.mcu_port import McuSerialTarget
from hal.server.jetson.krabby_mcusdk import KrabbyMCUSDK
from hal.server.jetson.sensor_backend_jetson import (
    JETSON_SENSOR_CATALOG,
    JETSON_SENSOR_CATALOG_BY_ID,
    JetsonSensorCatalogEntry,
    JetsonSensorInterface,
    assert_hal_rgbd_catalog_config,
    front_observation_camera_catalog_entry,
)
from hal.server.rgbd_recording_catalog import channels_for_catalog_row
from hal.server.sensor_interface import SensorInterface

from compute.parkour.model_definition import ObservationDimensions
from hal.server.jetson.depth_scan_features import (
    extract_depth_features_from_map,
    validate_depth_frame,
)
from hal.server.jetson.zed_camera import ZedCamera
from hal.server.jetson.zed_imu import ZedImuSample, apply_mount_to_imu_sample
from hal.server.jetson.zed_tracking import tracking_lin_vel_sensor_to_base

logger = logging.getLogger(__name__)


def _policy_scan_from_depth(
    depth_frame: np.ndarray, depth_feature_dim: int
) -> Optional[np.ndarray]:
    """Convert depth map (meters, H×W float32) to policy scan vector; None if unusable."""
    if depth_feature_dim <= 0:
        return None
    if not validate_depth_frame(depth_frame):
        return None
    try:
        feats = extract_depth_features_from_map(depth_frame, depth_feature_dim)
    except Exception as e:
        logger.warning("Depth scan feature extraction failed: %s", e)
        return None
    if len(feats) != depth_feature_dim:
        logger.error(
            "Depth scan length mismatch: %s != %s", len(feats), depth_feature_dim
        )
        return None
    return feats


def _expected_rgb_depth_shapes_for_entry(
    entry: JetsonSensorCatalogEntry,
) -> tuple[tuple[int, int, int], tuple[int, int]]:
    """Return ((H, W, 3), (H, W)) for RGB uint8 and depth float32."""
    rgb_w, rgb_h = entry.resolution
    depth_w, depth_h = entry.depth_resolution
    return (rgb_h, rgb_w, 3), (depth_h, depth_w)


def _primary_zed_imu_sample(
    front_camera: Optional[RgbDepthCamera],
    primary_entry: JetsonSensorCatalogEntry,
) -> Optional[ZedImuSample]:
    """Read IMU from primary ZED after its latest grab, expressed in robot base frame."""
    if not isinstance(front_camera, ZedCamera) or not front_camera.has_imu():
        return None
    raw = front_camera.get_imu_sample()
    if raw is None:
        return None
    mount = np.array(
        [
            primary_entry.pose.qx,
            primary_entry.pose.qy,
            primary_entry.pose.qz,
            primary_entry.pose.qw,
        ],
        dtype=np.float32,
    )
    return apply_mount_to_imu_sample(raw, mount)


class _BaseImuLog:
    """At most one log line per ``period_s`` with the base orientation the observation carries.

    It shows whether the primary ZED's IMU is feeding ``base_quat_w`` / ``base_ang_vel_b``
    (``source=zed``), is enabled but hasn't delivered its first sample yet (``source=waiting``,
    for at most ``waiting_s`` after the first tick that expected it: the sample is None until
    the camera's first grab), or the zero placeholders are (``source=placeholder``: no ZED IMU,
    no first sample within ``waiting_s``, or the IMU stopped delivering). A bench run reads the
    IMU from the HAL's journal this way: tilt the camera and the quaternion follows.
    """

    def __init__(self, period_s: float = 1.0, waiting_s: float = 5.0, clock=time.monotonic) -> None:
        self._period_s = period_s
        self._waiting_s = waiting_s
        self._clock = clock
        self._last: Optional[float] = None
        self._expected_since: Optional[float] = None
        self._had_sample = False

    def maybe_log(
        self,
        zed_imu: Optional[ZedImuSample],
        base_quat_w: np.ndarray,
        base_ang_vel_b: np.ndarray,
        imu_expected: bool = False,
    ) -> bool:
        now = self._clock()
        # Track every tick, logged or not, so the waiting window and first sample are exact.
        if zed_imu is not None:
            self._had_sample = True
        if imu_expected and self._expected_since is None:
            self._expected_since = now
        if self._last is not None and now - self._last < self._period_s:
            return False
        self._last = now
        q = [float(v) for v in np.asarray(base_quat_w).reshape(-1)[:4]]
        w = [float(v) for v in np.asarray(base_ang_vel_b).reshape(-1)[:3]]
        logger.info(
            "base IMU: source=%s quat_xyzw=(%+.4f, %+.4f, %+.4f, %+.4f) ang_vel_b=(%+.3f, %+.3f, %+.3f) rad/s",
            self._source(zed_imu, imu_expected, now),
            *q,
            *w,
        )
        return True

    def _source(self, zed_imu: Optional[ZedImuSample], imu_expected: bool, now: float) -> str:
        if zed_imu is not None:
            return "zed"
        if (
            imu_expected
            and not self._had_sample
            and self._expected_since is not None
            and now - self._expected_since < self._waiting_s
        ):
            return "waiting"
        return "placeholder"


def _primary_zed_tracking_lin_vel_b(
    front_camera: Optional[RgbDepthCamera],
    primary_entry: JetsonSensorCatalogEntry,
) -> Optional[np.ndarray]:
    """Linear velocity from primary ZED positional tracking, in robot base frame."""
    if not isinstance(front_camera, ZedCamera) or not front_camera.has_tracking():
        return None
    lin_vel_sensor = front_camera.get_tracking_lin_vel_sensor()
    if lin_vel_sensor is None:
        return None
    mount = np.array(
        [
            primary_entry.pose.qx,
            primary_entry.pose.qy,
            primary_entry.pose.qz,
            primary_entry.pose.qw,
        ],
        dtype=np.float32,
    )
    return tracking_lin_vel_sensor_to_base(lin_vel_sensor, mount)


def _run_log_off() -> Any:
    try:
        from firmware.stm.run_log import off

        return off()
    except Exception:  # noqa: BLE001 - the firmware package missing must not stop the HAL
        logger.warning("firmware.stm.run_log can't be imported; hal_server.run_log is None", exc_info=True)
        return None


class JetsonHalServer(HalServerBase):
    """HAL server for Jetson robot deployment.

    RGB-D devices are driven by ``JETSON_SENSOR_CATALOG``: the ``is_primary`` row always opens;
    additional ``rgbd`` rows open when ``hal_open_rgbd`` is True (ZED serial from
    ``zed_usb_serial``; MaixSense HTTP from ``maixsense_host`` / ``maixsense_port``).
    Legacy ``camera_*`` / ``side_*`` encode the **policy** scan slices; **metric depth
    for every opened stream** (including side / collision cameras) is in
    ``HardwareObservations.rgbd_by_catalog_id``.
    """

    def __init__(
        self,
        config: HalServerConfig,
        observation_dimensions: ObservationDimensions,
        action_dim: int,
        robot_definition: RobotDefinition,
        mcu_target: McuSerialTarget | None = None,
        mcu_baud: int = DEFAULT_BAUD,
        mcu_auto_connect: bool = True,
        stm: bool = False,
        stm_virtual: bool = False,
        stm_max_duty: float = 1.0,
        run_log: Any = None,
    ):
        """Initialize Jetson HAL server.

        Args:
            config: HAL server configuration
            observation_dimensions: Layout from model_definition.get_observation_dimensions(robot_definition).
                Use a definition with ``num_side_scan > 0`` only with a matching checkpoint and
                a matching side catalog row (see ``JETSON_SENSOR_CATALOG`` ``policy_scan_slot``).
            action_dim: Action dimension (model output joint count)
            robot_definition: Robot definition for joint names and order (adapter uses get_joint_names()).
            mcu_target: MCU serial endpoint. If None, uses :func:`firmware.mcu_port.default_target`.
            mcu_baud: Baud rate for MCU serial communication.
            mcu_auto_connect: If True, automatically connect to MCU on initialization.
            stm: If True, use STM CAN ``KrabbyStmMCUSDK`` instead of serial Mega SDK.
            stm_virtual: When ``stm`` is True, pass ``virtual=True`` to the CAN SDK (vcan sim).
            stm_max_duty: When ``stm`` is True, full command (±1) maps to ±this duty.
            run_log: The session's run log (``firmware.stm.run_log.RunLog``), or None when
                ``KRABBY_RUN_LOG_DIR`` isn't set. With ``stm`` it taps every CAN frame.
        """
        super().__init__(config)
        # Never None: with no run log configured, ``health()`` reads ``off`` (B4b shows it).
        self.run_log = run_log if run_log is not None else _run_log_off()
        self.observation_dimensions = observation_dimensions
        self.action_dim = action_dim
        self.robot_definition = robot_definition
        _obs_cam = front_observation_camera_catalog_entry()
        self.camera_resolution = _obs_cam.resolution
        self.camera_fps = _obs_cam.fps
        _driver = _obs_cam.camera_driver
        if not _driver:
            raise RuntimeError(
                "camera_driver is unset; set it on the JETSON_SENSOR_CATALOG is_primary row "
                "before constructing JetsonHalServer"
            )
        self._camera_driver = _driver
        self.front_camera: Optional[RgbDepthCamera] = None
        self.state_source = None  # IMU/encoders (placeholder, real implementation in future)
        self.actuator_sink = None  # Motors (placeholder, real implementation in future)
        self._last_joint_positions: Optional[dict[str, float]] = None  # from command.to_positions_dict()
        self._hal_rgbd_cameras: dict[str, RgbDepthCamera] = {}
        self._primary_catalog_id: str = front_observation_camera_catalog_entry().id
        self._base_imu_log = _BaseImuLog()
        self._side_catalog_id: Optional[str] = None
        self._primary_chunk_missing_warned: bool = False
        self._rgbd_no_frame_logged: dict[str, bool] = {}
        for row in JETSON_SENSOR_CATALOG:
            if row.policy_scan_slot == "side":
                self._side_catalog_id = row.id
                break
        self.side_camera: Optional[RgbDepthCamera] = None
        self._zed_imu_active: bool = False
        self._zed_tracking_active: bool = False

        # GStreamer multi-sensor interface (optional)
        self._sensor_interface: Optional[SensorInterface] = None

        # The bus owner (``firmware.stm.bus_owner``) when ``--control-core`` started one: it
        # then makes every SET_DUTY send, and main's loop only publishes observations.
        self.bus_owner: Any = None

        # Initialize MCU SDK when robot definition has MCU joints (serial Mega or STM CAN).
        self._mcusdk: Optional[KrabbyMCUSDK] = None
        self._stm = stm
        mcu_joints = self.robot_definition.get_mcu_joints()
        if mcu_joints:
            sdk_label = "KrabbyStmMCUSDK" if stm else "KrabbyMCUSDK"
            try:
                if stm:
                    from hal.server.jetson.krabby_stm_mcusdk import KrabbyStmMCUSDK

                    self._mcusdk = KrabbyStmMCUSDK(
                        mcu_joints=mcu_joints,
                        virtual=stm_virtual,
                        auto_connect=mcu_auto_connect,
                        max_duty=stm_max_duty,
                        # Only when configured, so with no run log the SDK is built as on main.
                        **({"run_log": run_log} if run_log is not None else {}),
                    )
                else:
                    self._mcusdk = KrabbyMCUSDK(
                        mcu_joints=mcu_joints,
                        target=mcu_target,
                        baud=mcu_baud,
                        auto_connect=mcu_auto_connect,
                    )
                logger.info("%s initialized for JetsonHalServer", sdk_label)
            except (ImportError, RuntimeError, ValueError) as e:
                logger.warning(
                    "%s not available: %s. "
                    "MCU commands will not be sent. Install firmware package and use a robot definition with mcu_joints.",
                    sdk_label,
                    e,
                )
            except Exception as e:
                logger.warning(
                    "Failed to initialize %s: %s. "
                    "MCU commands will not be sent. Check MCU connection and configuration.",
                    sdk_label,
                    e,
                    exc_info=True,
                )

    def get_sensor_interface(self) -> SensorInterface:
        """Return the GStreamer multi-sensor interface (list_sensors, get_gstreamer_handle, build_pipeline)."""
        if self._sensor_interface is None:
            self._sensor_interface = JetsonSensorInterface()
        return self._sensor_interface

    def initialize_cameras(self) -> None:
        """Initialize all HAL ``rgbd`` cameras selected by ``JETSON_SENSOR_CATALOG``.

        Opens every catalog row that qualifies (primary always attempted; others per
        ``hal_open_rgbd``). Rows that fail to open are skipped with warnings. The primary
        front camera is also skippable: if it does not open, the server continues with
        no RGB-D devices until hardware is available (observations omit primary vision).
        """
        assert_hal_rgbd_catalog_config()

        for cam in self._hal_rgbd_cameras.values():
            cam.close()
        self._hal_rgbd_cameras.clear()
        self._rgbd_no_frame_logged.clear()

        logger.info(
            "Initializing HAL RGB-D cameras from catalog (primary driver=%s)...",
            self._camera_driver,
        )

        # Desk rig only (P2 B2): KRABBY_RIG_CAMERA swaps the primary camera for a stand-in that
        # blocks like the ZED's grab(). Refused unless every CAN bus is virtual.
        from hal.server.jetson.rig_standin_camera import (
            RIG_CAMERA_ENV,
            RigStandinCamera,
            rig_camera_schedule_from_env,
        )

        rig_schedule = rig_camera_schedule_from_env()
        if rig_schedule is not None:
            all_virtual = getattr(self._mcusdk, "all_buses_virtual", None)
            if not callable(all_virtual) or not all_virtual():
                raise RuntimeError(
                    f"{RIG_CAMERA_ENV} is set but not every CAN bus is virtual: the stand-in "
                    "camera runs only on the desk rig (vcan or in-process virtual buses)"
                )
            logger.warning("%s set: primary camera is the desk rig's stand-in (%s)", RIG_CAMERA_ENV, rig_schedule)

        for entry in JETSON_SENSOR_CATALOG:
            if entry.type != "rgbd" or not entry.camera_driver:
                continue
            if not entry.is_primary and not entry.hal_open_rgbd:
                continue
            if entry.camera_driver not in FRONT_RGB_DEPTH_CAMERA_FACTORIES:
                logger.warning(
                    "Skipping HAL RGB-D catalog %s: driver %r not in FRONT_RGB_DEPTH_CAMERA_FACTORIES",
                    entry.id,
                    entry.camera_driver,
                )
                continue

            zed_serial: Optional[int] = None
            if entry.camera_driver == "zed":
                zed_serial = entry.zed_usb_serial

            res = entry.resolution
            fps = entry.fps

            if rig_schedule is not None and entry.is_primary:
                rgb_shape, depth_shape = _expected_rgb_depth_shapes_for_entry(entry)
                declared = channels_for_catalog_row(entry)
                self._hal_rgbd_cameras[entry.id] = RigStandinCamera(
                    rig_schedule,
                    rgb_shape if "rgb" in declared else None,
                    depth_shape if "depth" in declared else None,
                )
                continue

            cam = create_front_rgb_depth_camera(
                entry.camera_driver,
                resolution=res,
                fps=fps,
                depth_mode=entry.depth_mode,
                zed_serial_number=zed_serial,
                maixsense_host=entry.maixsense_host,
                maixsense_port=entry.maixsense_port,
                sen0581_device=entry.sen0581_device,
            )
            if cam is None or not cam.is_ready():
                if cam is not None:
                    cam.close()
                if entry.is_primary:
                    logger.warning(
                        "Primary HAL RGB-D %s failed to initialize or is not ready; "
                        "continuing without front camera (observations omit primary vision until fixed)",
                        entry.id,
                    )
                else:
                    logger.warning("HAL RGB-D %s failed to initialize; skipping", entry.id)
                continue

            self._hal_rgbd_cameras[entry.id] = cam
            logger.info(
                "HAL RGB-D catalog %s ready (driver=%s, %dx%d @ %d Hz)",
                entry.id,
                entry.camera_driver,
                res[0],
                res[1],
                fps,
            )

        self.front_camera = self._hal_rgbd_cameras.get(self._primary_catalog_id)
        self._zed_imu_active = (
            isinstance(self.front_camera, ZedCamera)
            and self.front_camera.has_imu()
        )
        if self._zed_imu_active:
            logger.info(
                "Primary ZED IMU will populate base_quat_w and base_ang_vel_b in observations"
            )
        self._zed_tracking_active = (
            isinstance(self.front_camera, ZedCamera)
            and self.front_camera.has_tracking()
        )
        if self._zed_tracking_active:
            logger.info(
                "Primary ZED positional tracking will populate base_lin_vel_b in observations"
            )
        if self.front_camera is None:
            logger.warning(
                "Primary catalog camera %r not opened (device missing, driver error, or catalog). "
                "HAL continues without front RGB-D; policy vision and teleop will be degraded until fixed.",
                self._primary_catalog_id,
            )

        self.side_camera = (
            self._hal_rgbd_cameras.get(self._side_catalog_id)
            if self._side_catalog_id
            else None
        )

        if self.observation_dimensions.num_side_scan > 0 and self.side_camera is None:
            logger.warning(
                "num_side_scan=%d but side HAL RGB-D not available "
                "(catalog hal_open_rgbd, driver init, or missing/incorrect camera configuration)",
                self.observation_dimensions.num_side_scan,
            )

    def initialize_sensors(self) -> None:
        """Initialize state sensors (IMU/encoders).

        Primary ZED (when present): IMU fills ``base_quat_w`` / ``base_ang_vel_b``;
        positional tracking fills ``base_lin_vel_b``. Joint velocities still need encoders.
        """
        if self._zed_imu_active or self._zed_tracking_active:
            parts = []
            if self._zed_imu_active:
                parts.append("IMU → base_quat_w, base_ang_vel_b")
            if self._zed_tracking_active:
                parts.append("positional tracking → base_lin_vel_b")
            logger.info("ZED sensors active: %s", "; ".join(parts))
            if not self._zed_tracking_active:
                logger.info("base_lin_vel_b remains zero (ZED tracking not enabled)")
            if not self._zed_imu_active:
                logger.info(
                    "base_quat_w / base_ang_vel_b remain placeholders (no ZED onboard IMU)"
                )
            logger.info("Joint velocities still require encoder drivers")
            return

        logger.warning(
            "⚠️  PLACEHOLDER MODE: No ZED IMU or tracking on primary camera. "
            "Using placeholder data (zeros) for base state. "
            "Joint velocities also require encoder drivers."
        )

    def initialize_actuators(self) -> None:
        """Initialize actuators (motors).

        This is a placeholder. Real implementation would:
        - Initialize motor controllers
        - Configure motor parameters
        - Enable motors
        """
        # Placeholder - actual implementation needs motor drivers
        logger.info("Actuator initialization (placeholder)")

    def _build_depth_features(self) -> Optional[np.ndarray]:
        """Build front policy scan vector from one RGB-D capture (same depth as observations)."""
        if self.front_camera is None:
            return None
        _rgb, depth_frame = self.front_camera.get_camera_frames()
        if depth_frame is None:
            return None
        nf = self.observation_dimensions.num_scan_front
        return _policy_scan_from_depth(np.asarray(depth_frame, dtype=np.float32), nf)

    def _build_state_vector(self) -> Optional[np.ndarray]:
        """Build state vector from sensors.

        **WARNING**: Currently uses placeholder data for base pose, velocities, and joint velocities.
        Real sensor data is required for production deployment.

        Format: base_pos(3), base_quat(4), base_lin_vel(3), base_ang_vel(3),
                joint_pos(ACTION_DIM), joint_vel(ACTION_DIM)
        
        Total length: 13 + 2*ACTION_DIM (13 base state + joint positions + joint velocities)

        Returns:
            State vector as float32 array

        TODO: When real sensors are implemented, extract:
        - Base pose from IMU/odometry (if state_source is available)
        - Base velocities from IMU
        - Joint positions from encoders
        - Joint velocities from encoder derivatives
        """
        # If we have real state source, use it
        if self.state_source is not None:
            # TODO: Implement real sensor data extraction from IMU/encoders
            # Real implementation would:
            # - Get base pose from IMU/odometry
            # - Get base velocities from IMU
            # - Get joint positions from encoders
            # - Get joint velocities from encoder derivatives
            # For now, fall through to placeholder
            logger.warning(
                "state_source is set but real sensor data extraction not implemented. "
                "Using placeholder data."
            )

        # Placeholder implementation: identity pose + echo joint positions
        # ⚠️ WARNING: This uses zeros for base pose, velocities, and joint velocities.
        # This will cause INCORRECT POLICY BEHAVIOR. Real sensors are required.
        
        # Base position: (0, 0, 0) - identity position (PLACEHOLDER - requires IMU/odometry)
        base_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        # Base quaternion: (0, 0, 0, 1) - identity quaternion (PLACEHOLDER - requires IMU)
        base_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        # Base velocities: (0, 0, 0) - zero velocities (PLACEHOLDER - requires IMU)
        base_lin_vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        base_ang_vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        # Joint positions: echo last commanded targets (best available data)
        # This is the only "real" data we have (from commands we sent)
        if self._last_joint_positions is not None:
            names = self.robot_definition.get_joint_names()
            joint_pos = np.array(
                [self._last_joint_positions.get(n, 0.0) for n in names],
                dtype=np.float32,
            )
        else:
            joint_pos = np.zeros(self.action_dim, dtype=np.float32)

        # Joint velocities: (0, 0, ...) - zero velocities (PLACEHOLDER - requires encoders)
        joint_vel = np.zeros(self.action_dim, dtype=np.float32)

        # Concatenate into state vector
        state_vector = np.concatenate([
            base_pos,
            base_quat,
            base_lin_vel,
            base_ang_vel,
            joint_pos,
            joint_vel,
        ]).astype(np.float32)

        return state_vector

    def set_observation(self) -> None:
        """Set observation from real sensors as hardware observations.
        
        Constructs HardwareObservations from raw sensor data.
        Extracts:
        - Joint positions from state vector (echoed from last command)
        - Depth maps from front camera (if available)
        - RGB images from front camera (if available)
        
        Base class will loop until observation is published or throw if client isn't consuming.
        
        For each opened HAL RGB-D catalog camera, frames are grabbed every tick. If the driver
        returns no RGB or no depth (``None``), that stream uses **zero** tensors at the catalog
        resolution and zero scan features when applicable—**camera temporarily unavailable**.
        If ``get_camera_frames()`` raises, or returned arrays do not match the catalog resolution,
        a **RuntimeError** is raised (fail fast). Primary **camera_rgb** / **camera_depth** are
        omitted only when the primary camera was never opened. WARNING: Zero placeholders are
        unsafe for real policy behavior until the camera recovers.
        """
        # Build state vector (required for publishing observations)
        state_vector = self._build_state_vector()
        if state_vector is None:
            raise RuntimeError(
                "Failed to build state vector. "
                "State vector is required for publishing observations to the inference client."
            )

        # Extract components from state vector
        # Format: base_pos(3), base_quat(4), base_lin_vel(3), base_ang_vel(3),
        #         joint_pos(ACTION_DIM), joint_vel(ACTION_DIM)
        # Total: 3 + 4 + 3 + 3 = 13 before joint positions
        base_pos = state_vector[0:3]
        base_quat = state_vector[3:7]  # (x, y, z, w) format
        base_lin_vel = state_vector[7:10]
        base_ang_vel = state_vector[10:13]
        joint_pos = state_vector[13:13+self.action_dim]
        joint_vel = state_vector[13+self.action_dim:13+2*self.action_dim]
        
        # Observation joint count from robot definition (e.g. 12 quad, 18 hex)
        obs_joint_count = self.robot_definition.get_total_joint_count()
        joint_positions = np.zeros(obs_joint_count, dtype=np.float32)
        num_joints = min(len(joint_pos), obs_joint_count)
        joint_positions[:num_joints] = joint_pos[:num_joints].astype(np.float32)
        
        joint_velocities = np.zeros(obs_joint_count, dtype=np.float32)
        num_joints_vel = min(len(joint_vel), obs_joint_count)
        joint_velocities[:num_joints_vel] = joint_vel[:num_joints_vel].astype(np.float32)
        
        base_ang_vel_b = base_ang_vel.astype(np.float32)
        base_lin_vel_b = base_lin_vel.astype(np.float32)
        base_quat_w = base_quat.astype(np.float32)

        primary_entry = JETSON_SENSOR_CATALOG_BY_ID[self._primary_catalog_id]
        zed_imu = _primary_zed_imu_sample(self.front_camera, primary_entry)
        if zed_imu is not None:
            base_quat_w = zed_imu.base_quat_w
            base_ang_vel_b = zed_imu.base_ang_vel_b
        self._base_imu_log.maybe_log(
            zed_imu,
            base_quat_w,
            base_ang_vel_b,
            imu_expected=isinstance(self.front_camera, ZedCamera) and self.front_camera.has_imu(),
        )

        zed_lin_vel = _primary_zed_tracking_lin_vel_b(self.front_camera, primary_entry)
        if zed_lin_vel is not None:
            base_lin_vel_b = zed_lin_vel

        # Contact forces (placeholder - 5 values, normalized to [-0.5, 0.5])
        contact_forces = np.zeros(5, dtype=np.float32)
        
        # Previous action (from last command or zeros if none)
        previous_action = np.zeros(obs_joint_count, dtype=np.float32)
        if self._last_joint_positions is not None:
            names = self.robot_definition.get_joint_names()
            num_prev = min(len(names), obs_joint_count)
            for i in range(num_prev):
                previous_action[i] = self._last_joint_positions.get(names[i], 0.0)

        # Catalog cameras: one grab per opened HAL camera. Emit only the channels
        # declared by the row modality (RGB-D → rgb+depth; depth-only → depth).
        # Missing declared channels become zero tensors at catalog resolution.
        # Shape mismatches and exceptions from get_camera_frames propagate.
        camera_width, camera_height = primary_entry.resolution
        primary_depth_width, primary_depth_height = primary_entry.depth_resolution
        expected_rgb_shape = (camera_height, camera_width, 3)
        expected_depth_shape = (primary_depth_height, primary_depth_width)
        nf_scan = self.observation_dimensions.num_scan_front
        ns_scan = self.observation_dimensions.num_side_scan

        rgbd_by_catalog_id: dict[str, SensorObservation] = {}
        for cid, cam in self._hal_rgbd_cameras.items():
            entry = JETSON_SENSOR_CATALOG_BY_ID.get(cid)
            if entry is None:
                logger.error(
                    "HAL RGB-D camera id %r not in JETSON_SENSOR_CATALOG_BY_ID; skipping",
                    cid,
                )
                continue

            declared = channels_for_catalog_row(entry)
            exp_rgb_shape, exp_depth_shape = _expected_rgb_depth_shapes_for_entry(entry)
            rgb_frame, depth_frame = cam.get_camera_frames()

            want_rgb = "rgb" in declared
            want_depth = "depth" in declared
            rgb_ok = (not want_rgb) or (rgb_frame is not None)
            depth_ok = (not want_depth) or (depth_frame is not None)
            placeholder = not (rgb_ok and depth_ok)

            channels: dict[str, np.ndarray] = {}
            if placeholder:
                if not self._rgbd_no_frame_logged.get(cid, False):
                    logger.error(
                        "HAL catalog %s: no frame from camera (want=%s rgb_ok=%s depth_ok=%s); "
                        "using zero tensors",
                        cid,
                        declared,
                        rgb_frame is not None,
                        depth_frame is not None,
                    )
                    self._rgbd_no_frame_logged[cid] = True
                if want_rgb:
                    channels["rgb"] = np.zeros(exp_rgb_shape, dtype=np.uint8)
                if want_depth:
                    channels["depth"] = np.zeros(exp_depth_shape, dtype=np.float32)
            else:
                self._rgbd_no_frame_logged[cid] = False
                if want_rgb:
                    rgb_u8 = np.asarray(rgb_frame, dtype=np.uint8)
                    if rgb_u8.shape != exp_rgb_shape:
                        raise RuntimeError(
                            f"HAL catalog {cid!r}: rgb shape {rgb_u8.shape} "
                            f"!= expected {exp_rgb_shape}"
                        )
                    channels["rgb"] = rgb_u8
                if want_depth:
                    depth_f = np.asarray(depth_frame, dtype=np.float32)
                    if depth_f.shape != exp_depth_shape:
                        raise RuntimeError(
                            f"HAL catalog {cid!r}: depth shape {depth_f.shape} "
                            f"!= expected {exp_depth_shape}"
                        )
                    channels["depth"] = depth_f

            depth_for_scan = channels.get("depth")
            scan_c: Optional[np.ndarray] = None
            if depth_for_scan is not None and not placeholder:
                if entry.is_primary and nf_scan > 0:
                    scan_c = _policy_scan_from_depth(depth_for_scan, nf_scan)
                elif entry.policy_scan_slot == "side" and ns_scan > 0:
                    scan_c = _policy_scan_from_depth(depth_for_scan, ns_scan)
            elif placeholder:
                if entry.is_primary and nf_scan > 0:
                    scan_c = np.zeros(nf_scan, dtype=np.float32)
                elif entry.policy_scan_slot == "side" and ns_scan > 0:
                    scan_c = np.zeros(ns_scan, dtype=np.float32)

            rgbd_by_catalog_id[cid] = SensorObservation(
                channels=channels,
                scan_features=(
                    np.asarray(scan_c, dtype=np.float32)
                    if scan_c is not None
                    else None
                ),
            )

        camera_rgb: Optional[np.ndarray] = None
        camera_depth: Optional[np.ndarray] = None
        scan_features: Optional[np.ndarray] = None
        chunk_p = rgbd_by_catalog_id.get(self._primary_catalog_id)
        if chunk_p is None:
            if not self._primary_chunk_missing_warned:
                logger.warning(
                    "Primary catalog %s: no HAL RGB-D chunk (camera not opened); "
                    "camera_rgb / camera_depth omitted",
                    self._primary_catalog_id,
                )
                self._primary_chunk_missing_warned = True
        else:
            self._primary_chunk_missing_warned = False
            primary_rgb = chunk_p.channels.get("rgb")
            primary_depth = chunk_p.channels.get("depth")
            if primary_rgb is None or primary_depth is None:
                raise RuntimeError(
                    f"Primary catalog {self._primary_catalog_id!r}: expected rgb and "
                    f"depth channels, got {sorted(chunk_p.channels)}"
                )
            if primary_rgb.shape != expected_rgb_shape:
                raise RuntimeError(
                    f"Primary catalog {self._primary_catalog_id!r}: rgb shape "
                    f"{primary_rgb.shape} != expected {expected_rgb_shape}"
                )
            if primary_depth.shape != expected_depth_shape:
                raise RuntimeError(
                    f"Primary catalog {self._primary_catalog_id!r}: depth shape "
                    f"{primary_depth.shape} != expected {expected_depth_shape}"
                )
            camera_rgb = primary_rgb
            camera_depth = primary_depth
            scan_features = chunk_p.scan_features
            if scan_features is not None:
                scan_features = np.asarray(scan_features, dtype=np.float32)

        side_scan_features: Optional[np.ndarray] = None
        if self._side_catalog_id:
            chunk_s = rgbd_by_catalog_id.get(self._side_catalog_id)
            if chunk_s is not None:
                side_scan_features = chunk_s.scan_features
                if side_scan_features is not None:
                    side_scan_features = np.asarray(
                        side_scan_features, dtype=np.float32
                    )

        hw_obs = HardwareObservations(
            joint_positions=joint_positions,
            camera_height=camera_height,
            camera_width=camera_width,
            timestamp_ns=time.time_ns(),
            base_ang_vel_b=base_ang_vel_b,
            base_lin_vel_b=base_lin_vel_b,
            base_quat_w=base_quat_w,
            joint_velocities=joint_velocities,
            contact_forces=contact_forces,
            previous_action=previous_action,
            camera_rgb=camera_rgb,
            camera_depth=camera_depth,
            scan_features=scan_features,
            side_scan_features=side_scan_features,
            side_camera_rgb=None,
            side_camera_depth=None,
            rgbd_by_catalog_id=rgbd_by_catalog_id if rgbd_by_catalog_id else None,
        )

        # Publish hardware observation via base-class publisher
        super().set_observation(hw_obs)

    def apply_command(self, command: JointCommand) -> None:
        """Apply joint command to actuators.
        
        **Synchronous method** that applies commands **immediately** (no queuing).
        Applies the provided command directly to the robot actuators via MCU SDK.
        Does not perform any background work to keep the robot moving - the main loop
        must call this method regularly at the target control rate (typically 100 Hz).
        
        The robot continues moving based on the last applied command until the next
        command is received. If this method is not called regularly, the robot will
        stop moving after the last command's effect completes.
        
        Args:
            command: JointCommand instance to apply
        
        Raises:
            RuntimeError: If command is invalid (empty or None)
        """
        if command is None:
            raise RuntimeError("Command cannot be None")

        # Use command's dict view for validation and state echo
        cmd_dict = command.to_positions_dict()
        if len(cmd_dict) == 0:
            raise RuntimeError("Received empty joint command")

        joint_names = self.robot_definition.get_joint_names()
        if len(cmd_dict) != len(joint_names):
            hint = ""
            if len(cmd_dict) == 18 and len(joint_names) == 12:
                hint = (
                    " Portal/teleop sends Krabby hex (18 joints); this server was built with a 12-joint "
                    'definition (--robot go2). Use --robot hex for crab hex teleop, or switch teleop mapper.'
                )
            elif len(cmd_dict) == 12 and len(joint_names) == 18:
                hint = (
                    " Received 12-DOF commands but HAL expects Krabby hex (18). "
                    "Use --robot go2 if your command source targets Unitree topology, "
                    "or fix the upstream command dimensions."
                )
            raise RuntimeError(
                f"Joint command length {len(cmd_dict)} does not match robot definition joint count "
                f"{len(joint_names)}.{hint}"
            )

        # Store command for state echo (echo joint state from last commanded targets).
        # This allows set_observation() to echo back the commanded positions as current state.
        # TODO: In _build_state_vector()/set_observation(), read joint positions from encoders
        # instead of _last_joint_positions; echoing command means observed state can lead actual
        # pose and policy never sees tracking error.
        self._last_joint_positions = cmd_dict

        # Apply command via MCU SDK if available (SDK uses command.to_positions_dict())
        if self._mcusdk is not None:
            try:
                self._mcusdk.apply_command(command)
            except Exception as e:
                logger.error(
                    f"Error applying command via MCU SDK: {e}. "
                    "Command logged but not sent to MCU.",
                    exc_info=True
                )
                raise e
        else:
            # MCU SDK not available - log command for debugging
            logger.debug(
                f"[JOINT COMMAND] MCU SDK not available. Command not sent. "
                f"timestamp={command.timestamp_ns}, joint_pos={list(cmd_dict.values())}"
            )

    def stop_actuators(self) -> None:
        """Send zero duty to every STM leg board (no-op without the STM CAN SDK).

        The serial Mega path takes positions, so it has no safe "zero" and is left alone.
        """
        if self._stm and self._mcusdk is not None:
            self._mcusdk.stop()

    def close(self) -> None:
        """Close camera, MCU connection, and all server resources."""
        # Close MCU SDK first
        if self._mcusdk is not None:
            self._mcusdk.close()
            self._mcusdk = None
        
        for cam in self._hal_rgbd_cameras.values():
            cam.close()
        self._hal_rgbd_cameras.clear()
        self.side_camera = None
        self.front_camera = None

        # Close server resources (sockets, context)
        super().close()

