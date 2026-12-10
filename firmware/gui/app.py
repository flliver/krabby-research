from __future__ import annotations

import math
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
import threading
import time
from typing import Dict, List, NamedTuple, Optional

from firmware.gui.jog_hold import JogHold
from firmware.gui.calibration_logic import (
    ARM_HOLD_ALL,
    ARM_JOG_ABORT,
    CALIBRATION_RUNNING_NOTE,
    NEUTRAL_DURING_CALIBRATION_NOTE,
    REASON_HIP,
    REASON_STARTUP,
    STARTUP_NOTE,
    CalibrationChoice,
    C_REFUSED_NOTE,
    apply_watchdog_notices,
    arming_reason,
    cal_log_class,
    calibrate_gate,
    choice_from_dialog,
    choice_summary,
    filter_cal_log,
    HOLD_WHILE_FRONT_SILENT_NOTE,
    front_silent,
    jog_gate,
    knee_guard_from_joints,
    neutral_gate,
    notice_clears_after_recheck,
    notice_text,
    refused_c_line,
    recheck_watchdog,
    run_live,
    version_summary,
    watchdog_summary,
)
from firmware.krabby_mcu import (
    CAL_DEFAULT_PWM,
    FRONT_SILENT_TEXT,
    HOST_CAL_DEFAULT_PWM,
    CAL_HIP_NUDGE_EDGES,
    CAL_HIP_STROKE_EDGES,
    CAL_HIP_SWEEP_EDGES,
    CAL_KNEE_NUDGE_EDGES,
    CAL_KNEE_PARK_EDGES,
    CAL_KNEE_SWITCH_PARK_EDGES,
    CAL_PWM_MAX,
    CAL_PWM_MIN,
    DEFAULT_BAUD,
    FULL_CALIBRATION_STATES,
    JOINT_GROUP_NAMES,
    KEEPALIVE_HEARTBEAT_MAX_AGE_S,
    KrabbyMCUSDK,
    LEG_NAMES,
    cal_line_state,
    cal_robot_finished,
    cal_status_line,
    cal_status_view,
    calibration_run_end,
    disable_console_quick_edit,
    curl_button,
    is_hip_or_knee,
    logger,
    query_watchdog_retrying,
)
from firmware.mcu_port import McuSerialTarget
from firmware.interfaces.joint_telemetry import JointTelemetry

JOG_PWM = 200  # jog magnitude sent while a Retract/Extend button is held
# Firmware convention (driveActuator): +PWM extends the rod, -PWM retracts it. The
# Retract button must therefore send -JOG_PWM and the Extend button +JOG_PWM.
RETRACT_DIRECTION = -1
EXTEND_DIRECTION = +1
TELEMETRY_REFRESH_MS = (
    100  # GUI poll period; decoupled from the firmware's telemetry tick
)
JOG_TICK_MS = 50  # the jog hold's own tick: 100 ms re-sends, 150 ms delayed zero
# Round 8, item 1: why Hold All failed when send_command_joints_hold returned False.
HOLD_NOT_WHOLE_REASON = "the H did not go out whole"
ROLE_STALE_S = 1.0  # a board counts as present if its telemetry arrived within this window

# Placeholder for a joint cell before its first telemetry arrives.
NO_VALUE_TEXT = "---"

# Fonts: (family, size[, style]).
FONT_STATUS = ("Segoe UI", 10)  # connection status line
FONT_TABLE_HEADER = ("Segoe UI", 9, "bold")
FONT_GROUP_LABEL = ("Segoe UI", 9, "italic")  # FRONT/LEFT/RIGHT dividers
FONT_JOINT_NAME = ("Consolas", 11, "bold")  # monospace so names align
GROUP_LABEL_COLOR = "#666"  # muted gray for the dividers

FONT_SENSOR_LABEL = FONT_JOINT_NAME  # Consolas 11 bold, col-0 entity label
FONT_SENSOR_HEADER = FONT_TABLE_HEADER  # Segoe 9 bold caption row
FONT_SENSOR_VALUE = ("Consolas", 10)  # monospace tabular numbers, anchor e
STATE_COLOR_OK = "#2e7d32"
STATE_COLOR_STALE = "#c0392b"
STATE_COLOR_PENDING = "#b26a00"  # amber: an encoder joint that needs homing or a stroke
STATE_COLOR_MUTED = "#808080"  # grey: no value to show
DASH = "—"  # em dash: no position or reading for this joint
NEUTRAL_NOTE_S = 10.0  # how long the Neutral result stays on the status line
# CALIBRATION_RUNNING_NOTE, NEUTRAL_DURING_CALIBRATION_NOTE and STARTUP_NOTE live in
# firmware.gui.calibration_logic with the gates that use them (imported above).
RECHECK_DURING_CALIBRATION_NOTE = (
    "Re-check watchdog: a calibration run is in progress - C WDOG is for a quiet robot; "
    "wait for the run to end, or press Hold All (which stops it and re-checks)"
)
VERSION_CONFIRM_TITLE = "Firmware version check"
VERSION_CONFIRM_ASK = "\n\nSend it anyway? (Only if you know what is on each board.)"
NOTICE_SHOWN_S = 30.0  # how long the newest ERR/WARN line stays on its label
CAL_LOG_COLORS = {"fail": STATE_COLOR_STALE, "warn": STATE_COLOR_PENDING, "done": STATE_COLOR_OK}
LEVEL_COLORS = {"ok": STATE_COLOR_OK, "warn": STATE_COLOR_PENDING, "bad": STATE_COLOR_STALE, "": ""}

# Calibrate dialog (Mega path). The curl directions quoted here come from
# firmware.krabby_mcu.curl_button(), which mirrors calibration_constants.h.
# The counts quoted here are CAL_KNEE_SWITCH_PARK_EDGES, CAL_KNEE_PARK_EDGES, CAL_HIP_SWEEP_EDGES,
# CAL_HIP_STROKE_EDGES, CAL_HIP_NUDGE_EDGES and CAL_KNEE_NUDGE_EDGES; the knee nudge is
# the shipped default (CAL_DEFAULT_OPTIONS). A curled knee springs out 5-9 counts after
# its nudge stops (measured on FLKL).
CALIBRATE_EXPLANATION = (
    "Calibration finds each hip's and knee's travel limits, moving ONE joint at a "
    "time at a slow, ramped speed. Yaw joints are never moved. Each joint's sensor "
    "(pot or encoder) is detected automatically.\n"
    "\n"
    "1. Curl: every leg on the whole robot is curled first, one leg at a time: knee, "
    "then hip, then the knee again (FRONT board, then LEFT, then RIGHT). The hip curls "
    "on Retract, the knee on Extend. The second knee curl is the proven one: it can "
    "move the knee's home deeper (a warning says so).\n"
    "2. Sweep: only after the whole robot is curled, each leg is swept in a table-safe "
    "order: knee curl, hip curl (home 0), knee curl again, knee uncurl to its switch (its "
    "travel from its home is checked against that knee's own nominal: a travel outside its "
    "quiet band stops the pass right there, before the park and the hip sweep, for you to "
    "inspect), knee park "
    f"{CAL_KNEE_SWITCH_PARK_EDGES} counts in from that switch ({CAL_KNEE_PARK_EDGES} out of "
    "its curl stop on the front-left leg), hip sweep to "
    f"{CAL_HIP_SWEEP_EDGES} hall counts with the knee held there, hip back to its curl "
    "switch (it must read within 10 counts of 0, else counts were lost), knee curl. "
    "The hip moves past 560 counts only with its knee parked. During a run a knee never moves while its hip is known to be out past 560 counts (the run then says to jog the hip to its curl end first); outside a run the firmware refuses a knee T and a knee's uncurl jog only for a leg whose hip a failed or aborted run left out, until that hip is jogged home. If the hip or the knee "
    "meets an obstacle, the hip retracts to its curl switch and the run fails, with no "
    "automatic retry.\n"
    "The hip's extend limit is never sought on a solid stand. It is derived "
    f"({CAL_HIP_STROKE_EDGES} hall counts, the front-left leg's stroke) and not "
    "switch-verified, and the hip is held 10 counts short of it. Every leg uses the "
    "front-left leg's values: check each leg before you trust a position near its ends. "
    "A board's limits are saved only when its sweep finishes with no problem.\n"
    "\n"
    "Before you start: jog every hip to its curl end (Retract until its switch stops it) "
    "and every knee to its curl end, before any run, Curl only included. After any reset "
    "or port reopen, do this again for any hip that may be out: a hip's position is "
    "unknown until it is homed. Watch each hip's HOME line: it must follow an end found "
    "by its limit switch.\n"
    "\n"
    "Flash all three boards together with the same firmware. The run will not "
    "start while a board has not reported its sensors yet: wait a few seconds "
    "after connecting.\n"
    "\n"
    "Tick \"Curl only\" to run just the curl pass on every board: nothing is swept or "
    "saved. Encoder joints must be homed with Curl only after every power-up before "
    "Neutral works. Neutral sends every hall hip to about 534 counts and every knee "
    "to mid-stroke: on a solid stand keep hip targets at or below 560 counts until the "
    "owner decides on a stand envelope.\n"
    "\n"
    "After a power-up most hips and knees rest fully curled. A hip or knee resting "
    "fully curled is nudged out a little and straight back so its sensor can be "
    f"checked (at most {CAL_HIP_NUDGE_EDGES} hall counts for a hip, "
    f"{CAL_KNEE_NUDGE_EDGES} for a knee). A curled knee springs a little further "
    "after its nudge stops, so it ends about 20 counts out before it curls back; "
    "that is expected. A joint that still shows no movement stops the run, and "
    "the run names it. If a knee stops with \"curled back only\", run Curl only "
    "again.\n"
    "\n"
    f"Use the default speed (PWM {HOST_CAL_DEFAULT_PWM}, the speed of every run on this "
    f"robot); the range is {CAL_PWM_MIN}-{CAL_PWM_MAX}, "
    f"but {CAL_PWM_MIN}-{CAL_DEFAULT_PWM - 1} is not validated on the robot. "
    "PWM 80 stalled mid-stroke with no current signature, so nothing below "
    f"{CAL_PWM_MIN} is accepted. A drive into a limit switch (every hip curl, every knee "
    "uncurl, the hip's extended end) ends only when the motor current is flat at its "
    "switch-open level; any stall without that signature stops the run as stuck "
    "mid-stroke. A knee curl ends at its compliant leg stop, on a speed collapse with a "
    "current rise, or on any stall: an obstacle on a knee curl looks the same, which "
    "the knee's second curl catches. A hip sweep treats any stall as an obstacle.\n"
    "\n"
    "After a hip stops as stuck mid-stroke, never rerun at 128: jog the hip to its "
    "curl end, or rerun at 150. A rerun is checked against the home that hip proved "
    "earlier; one that ends more than 40 counts short of it fails instead of homing "
    "there.\n"
    "\n"
    "Legs: the six boxes (FL, FR, RL, ML, RR, MR) choose which legs are calibrated. All "
    "are ticked each time this window opens. A leg left unticked never moves, and a "
    "sweep saves only the ticked legs' limits: the others keep the ones saved earlier. "
    "At least one box must be ticked.\n"
    "\n"
    "Watchdog: every board stops its motors when it hears nothing from the host for "
    "750 ms, a calibration run included. The GUI sends a keep-alive every 100 ms once "
    "every board has reported its watchdog (shown under the buttons). If a board trips, "
    "the run fails (ABORTED W) and the board stays stopped until Hold All (H) re-arms it. "
    "Hold All and the Re-check watchdog button query the watchdog again (three tries) and "
    "refresh the readout, which turns red after a trip. While a board reports the watchdog "
    "on and the keep-alive is not running, or a board is stopped, Calibrate, Neutral and "
    "every nonzero jog are refused with a note: press Hold All or Re-check watchdog.\n"
    "\n"
    "Calibrate and Neutral also ask you to confirm unless all three boards report the same "
    "version and -REV3 (shown under the buttons): a Rev 2 hex, a build older than fw3 or a "
    "mixed set is refused by default. Never send C unless the robot is on its stand.\n"
    "\n"
    "After a failed or aborted run, after Hold All, or after a jog that aborted a run, "
    "Neutral is refused until every hall hip reads 560 counts or less (a hip with no "
    "position is not home): the refusal names the hips and the joints the run's WARN "
    "lines say were left out. Jog each to its curl end. Every CAL line of the run, "
    "WARN and FAIL highlighted, stays in the log pane until the next run starts.\n"
    "\n"
    "Run the full calibration with the robot on its stand. Keep the legs clear of "
    "the ground and anything else. Hold All stops everything at once and saves "
    "nothing for the board in progress."
)
CAL_STATUS_COLORS = {"fail": STATE_COLOR_STALE, "done": STATE_COLOR_OK}


def joint_button_labels(joint_name: str) -> tuple[str, str]:
    """(retract_text, extend_text) for a joint row; the curl button gets a "(curl)" tag."""
    curl = curl_button(joint_name)
    retract = "\u25c0 Retract" + (" (curl)" if curl == "retract" else "")
    extend = "Extend" + (" (curl)" if curl == "extend" else "") + " \u25b6"
    return retract, extend


# Joint grid columns, left to right; JointRow grids its widgets in this order.
JOINT_GRID_HEADERS = (
    "Joint", "Retract", "Extend", "Sensor", "Pos", "Pot", "Cur", "PWM", "Hall"
)
# Sensor column text and colour per SENS state code (see krabby_mcu.SENSOR_STATE_CODES).
SENSOR_CELLS = {
    "P": ("POT", ""),
    "E": ("ENC", ""),
    "e": ("ENC unhomed", STATE_COLOR_PENDING),
    "s": ("ENC no stroke", STATE_COLOR_PENDING),
    "x": ("ENC home lost", STATE_COLOR_STALE),
    "?": ("?", STATE_COLOR_MUTED),
}
# States whose joint has an encoder: the pot pin carries hall B, so the Pot cell is blank.
ENCODER_STATES = ("E", "e", "s", "x")
# States that show a position when the telemetry has one (pot, or encoder ready for T).
POSITION_STATES = (None, "P", "E")
# States in which a hip or knee has no position yet, so Neutral and T skip it: an encoder
# not ready (e, s, x), or a sensor not yet detected (?: after a fresh flash, or with an
# ignored, corrupt or invalid calibration record).
NOT_READY_STATES = ("e", "s", "x", "?")


class JointCells(NamedTuple):
    """Text and colour of the Sensor, Pos and Pot cells of one joint row."""

    sensor: str
    sensor_colour: str
    pos: str
    pot: str
    pot_colour: str


def sensor_cell(state: Optional[str]) -> tuple[str, str]:
    """(text, colour) of the Sensor cell; blank when no SENS line has been seen."""
    if state is None:
        return "", ""
    return SENSOR_CELLS.get(state, ("?", STATE_COLOR_MUTED))


def joint_cells(state: Optional[str], jt: JointTelemetry) -> JointCells:
    """Sensor, Pos and Pot cells for a joint's SENS ``state`` (None: no SENS seen)."""
    sensor, sensor_colour = sensor_cell(state)
    shows_pos = state in POSITION_STATES and math.isfinite(jt.pos)
    pos = f"{jt.pos:.3f}" if shows_pos else DASH
    if state in ENCODER_STATES:
        return JointCells(sensor, sensor_colour, pos, DASH, STATE_COLOR_MUTED)
    return JointCells(sensor, sensor_colour, pos, str(jt.pot), "")


def calibration_advice(states: Dict[str, str], names: List[str]) -> str:
    """Which Calibrate run gives ``names`` a position: "full calibration" or "Curl only".

    Curl only is enough only when no named joint lacks a saved stroke or a sensor kind.
    """
    if any(states.get(n) in FULL_CALIBRATION_STATES for n in names):
        return "full calibration"
    return "Curl only"


def encoder_banner(states: Dict[str, str]) -> tuple[str, str]:
    """(text, colour) warning about hips and knees with no position yet; empty if none.

    Yaws are ignored: they are never calibrated or moved by Neutral.
    """
    names = [
        name
        for _, joint_names in JOINT_GROUP_NAMES
        for name in joint_names
        if is_hip_or_knee(name) and states.get(name) in NOT_READY_STATES
    ]
    if not names:
        return "", ""
    unknown = [n for n in names if states[n] == "?"]
    encoders = [n for n in names if states[n] != "?"]
    parts = []
    if unknown:
        parts.append(f"Sensor not yet detected: {', '.join(unknown)}")
    if encoders:
        parts.append(f"Encoder joints not ready: {', '.join(encoders)}")
    colour = (
        STATE_COLOR_STALE
        if any(states[n] == "x" for n in names)
        else STATE_COLOR_PENDING
    )
    return (
        f"{'. '.join(parts)}. Run Calibrate > {calibration_advice(states, names)}",
        colour,
    )


def neutral_note(
    sent: int, skipped: List[str], states: Optional[Dict[str, str]] = None
) -> str:
    """Status-line text after Neutral; empty when every hip and knee was sent.

    ``states`` are the SENS codes: when nothing was sent, the advice names the run
    that gives the skipped joints a position (as the banner does).
    """
    if sent == 0:
        action = calibration_advice(states or {}, skipped)
        return f"Neutral: no hip or knee has a position yet - run Calibrate ({action})"
    if skipped:
        return f"Neutral sent to {sent} joints; no position, skipped: {', '.join(skipped)}"
    return ""


class JointRow:
    """One row in the telemetry grid: name, jog buttons, live values."""

    def __init__(self, parent: tk.Widget, name: str, row: int, hold: JogHold):
        self.name = name
        self._hold = hold

        self.lbl_name = ttk.Label(parent, text=name, font=FONT_JOINT_NAME, width=6)
        self.lbl_name.grid(row=row, column=0, padx=4, pady=2, sticky="w")

        retract_text, extend_text = joint_button_labels(name)
        self.btn_retract = ttk.Button(parent, text=retract_text, width=16)
        self.btn_retract.grid(row=row, column=1, padx=2, pady=2)
        self._bind_jog(self.btn_retract, RETRACT_DIRECTION)

        self.btn_extend = ttk.Button(parent, text=extend_text, width=16)
        self.btn_extend.grid(row=row, column=2, padx=2, pady=2)
        self._bind_jog(self.btn_extend, EXTEND_DIRECTION)

        self.var_sensor = tk.StringVar(value="")
        self.var_pos = tk.StringVar(value=NO_VALUE_TEXT)
        self.var_pot = tk.StringVar(value=NO_VALUE_TEXT)
        self.var_cur = tk.StringVar(value=NO_VALUE_TEXT)
        self.var_pwm = tk.StringVar(value=NO_VALUE_TEXT)
        self.var_hall = tk.StringVar(value=NO_VALUE_TEXT)

        # Columns: 3 Sensor, 4 Pos, 5 Pot, 6 Cur, 7 PWM, 8 Hall. The Sensor and Pot
        # labels are kept so their colour can follow the sensor state.
        self.lbl_sensor = ttk.Label(parent, textvariable=self.var_sensor, width=14)
        self.lbl_sensor.grid(row=row, column=3, padx=4, sticky="w")
        ttk.Label(parent, textvariable=self.var_pos, width=6, anchor="e").grid(
            row=row, column=4, padx=4
        )
        self.lbl_pot = ttk.Label(parent, textvariable=self.var_pot, width=6, anchor="e")
        self.lbl_pot.grid(row=row, column=5, padx=4)
        ttk.Label(parent, textvariable=self.var_cur, width=6, anchor="e").grid(
            row=row, column=6, padx=4
        )
        ttk.Label(parent, textvariable=self.var_pwm, width=10, anchor="e").grid(
            row=row, column=7, padx=4
        )
        ttk.Label(parent, textvariable=self.var_hall, width=7, anchor="e").grid(
            row=row, column=8, padx=4
        )

    def _bind_jog(self, button, direction: int):
        # The logic (re-sends, stops, the repeated zero) is in JogHold; Tk only reports.
        button.bind(
            "<ButtonPress-1>",
            lambda e: self._hold.on_press(self.name, direction * JOG_PWM),
        )
        button.bind("<ButtonRelease-1>", lambda e: self._hold.on_release(self.name))
        button.bind("<Leave>", lambda e: self._hold.on_leave(self.name))

    def is_pressed(self) -> bool:
        """True while either jog button is pressed (ttk's own pressed state); False
        once the grab is lost."""
        try:
            return any(
                b.instate(["pressed"]) for b in (self.btn_retract, self.btn_extend)
            )
        except tk.TclError:
            return False

    def update_from_telemetry(
        self, jt: Optional[JointTelemetry], sensor_state: Optional[str] = None
    ):
        """Refresh the cells. ``sensor_state`` is the joint's SENS code, None when no
        SENS line has been seen (old firmware, Rev 2): Sensor is then blank."""
        if jt is None:
            if sensor_state is not None:
                text, colour = sensor_cell(sensor_state)
                self.var_sensor.set(text)
                self.lbl_sensor.configure(foreground=colour)
            return
        cells = joint_cells(sensor_state, jt)
        self.var_sensor.set(cells.sensor)
        self.lbl_sensor.configure(foreground=cells.sensor_colour)
        self.var_pos.set(cells.pos)
        self.var_pot.set(cells.pot)
        self.lbl_pot.configure(foreground=cells.pot_colour)
        self.var_cur.set(str(jt.current))
        self.var_pwm.set(f"L{jt.pwm[0]} R{jt.pwm[1]}")
        self.var_hall.set(str(jt.saf))


class ImuRow:
    """Global IMU readout in the joint-grid idiom (one per leader board, not per
    joint -> its own block, not a joint column). Caption row above, monospace
    anchor-east value cells below, matching the joint table's fonts/alignment."""

    COLS = [
        "",
        "roll°",
        "pitch°",
        "aX g",
        "aY",
        "aZ",
        "gX °/s",
        "gY",
        "gZ",
        "die°C",
        "state",
    ]

    @staticmethod
    def resolve_state(imu) -> tuple[str, str]:
        if imu is None:
            return "—", ""
        if not imu.valid:
            return "STALE", STATE_COLOR_STALE
        return "fresh", STATE_COLOR_OK

    def __init__(self, parent: tk.Widget):
        ttk.Label(parent, text="IMU", font=FONT_SENSOR_LABEL, width=6, anchor="w").grid(
            row=1, column=0, padx=4, pady=2, sticky="w"
        )
        for c, h in enumerate(self.COLS):
            if not h:
                continue
            ttk.Label(parent, text=h, font=FONT_SENSOR_HEADER, anchor="e").grid(
                row=0, column=c, padx=4, sticky="e"
            )
        self._vars = [tk.StringVar(value="—") for _ in self.COLS]
        for c in range(1, len(self.COLS)):
            ttk.Label(
                parent,
                textvariable=self._vars[c],
                font=FONT_SENSOR_VALUE,
                width=7,
                anchor="e",
            ).grid(row=1, column=c, padx=4)
        self._state_lbl = parent.grid_slaves(row=1, column=len(self.COLS) - 1)[0]

    def update(self, imu):
        if imu is None:
            for v in self._vars[1:]:
                v.set("—")
            self._state_lbl.configure(foreground="")
            return
        ag, gd = imu.accel_g, imu.gyro_dps
        fmt = [
            None,
            f"{imu.roll_from_accel_deg:+.1f}",
            f"{imu.pitch_from_accel_deg:+.1f}",
            f"{ag[0]:+.2f}",
            f"{ag[1]:+.2f}",
            f"{ag[2]:+.2f}",
            f"{gd[0]:+.1f}",
            f"{gd[1]:+.1f}",
            f"{gd[2]:+.1f}",
            f"{imu.temp_c:.1f}",
        ]
        for c in range(1, 10):
            self._vars[c].set(fmt[c])
        s, col = self.resolve_state(imu)
        self._vars[10].set(s)
        self._state_lbl.configure(foreground=col)



def _state_label(value) -> str:
    """Defined values show their name; an unknown byte shows the raw number so a
    newer firmware is visible rather than silently mapped onto something known."""
    return value.name if hasattr(value, "name") else str(value)


SENSOR_STALE_S = 1.0


class BattRow:
    """Display battery readings, divergence, measurement validity, and frame age.

    Retain samples between updates. Divergence includes assumed divergence when
    a battery cannot be read; successful reads may still need numeric checks.
    """

    COLS = ["", "pack V", "pack A", "pack W", "charge C", "battA", "battB",
            "region", "diverge", "pack", "mid", "freshness"]
    # Leave room for DIVERGED and the longer region labels.
    COL_WIDTHS = {"region": 8, "diverge": 9, "pack": 6, "mid": 6, "freshness": 9}
    # Status columns have independent colours.
    COLOURED = ("diverge", "pack", "mid", "freshness")

    @staticmethod
    def resolve_state(battery, age_seconds: Optional[float]) -> tuple[str, str]:
        """How old the latched sample is. Says nothing about its contents."""
        if battery is None:
            return "—", ""
        if age_seconds is not None and age_seconds > SENSOR_STALE_S:
            return "stale", STATE_COLOR_STALE
        return "fresh", STATE_COLOR_OK

    @staticmethod
    def resolve_monitor(valid: Optional[bool]) -> tuple[str, str]:
        """Display whether all reads in the monitor measurement succeeded."""
        if valid is None:
            return "—", ""
        return ("up", STATE_COLOR_OK) if valid else ("DOWN", STATE_COLOR_STALE)

    @staticmethod
    def resolve_divergence(battery) -> tuple[str, str]:
        """Keep assumed divergence visible even when a monitor is unavailable."""
        if battery is None:
            return "—", ""
        if battery.divergence:
            return "DIVERGED", STATE_COLOR_STALE
        if not battery.split_available:
            return "—", ""
        return "ok", STATE_COLOR_OK

    @staticmethod
    def latch_sample(previous_sample, previous_timestamp, sample, now):
        if sample is not None and sample is not previous_sample:
            return sample, now
        return previous_sample, previous_timestamp

    def __init__(self, parent: tk.Widget):
        self._sample = None
        self._sample_timestamp: Optional[float] = None
        ttk.Label(parent, text="BATT", font=FONT_SENSOR_LABEL, width=6, anchor="w").grid(
            row=3, column=0, padx=4, pady=2, sticky="w"
        )
        for c, h in enumerate(self.COLS):
            if not h:
                continue
            ttk.Label(parent, text=h, font=FONT_SENSOR_HEADER, anchor="e").grid(
                row=2, column=c, padx=4, sticky="e"
            )
        self._vars = [tk.StringVar(value="—") for _ in self.COLS]
        for c in range(1, len(self.COLS)):
            ttk.Label(
                parent,
                textvariable=self._vars[c],
                font=FONT_SENSOR_VALUE,
                width=self.COL_WIDTHS.get(self.COLS[c], 7),
                anchor="e",
            ).grid(row=3, column=c, padx=4)
        self._lbl = {name: parent.grid_slaves(row=3, column=self.COLS.index(name))[0]
                     for name in self.COLOURED}

    def update(self, battery, now: float):
        self._sample, self._sample_timestamp = BattRow.latch_sample(
            self._sample, self._sample_timestamp, battery, now
        )
        battery = self._sample
        age_seconds = (
            None if self._sample_timestamp is None else now - self._sample_timestamp
        )
        if battery is None:
            for v in self._vars[1:]:
                v.set("—")
            for lbl in self._lbl.values():
                lbl.configure(foreground="")
            return
        fmt = [
            None,
            f"{battery.pack_volts:.2f}",
            f"{battery.pack_current_amperes:+.2f}",
            f"{battery.pack_power_watts:.1f}",
            f"{battery.pack_charge_coulombs:.0f}",
            battery.format_battery_voltage(battery.battery_a_volts),
            battery.format_battery_voltage(battery.battery_b_volts),
            _state_label(battery.pack_region),
        ]
        for c, text in enumerate(fmt):
            if text is not None:
                self._vars[c].set(text)
        for name, (text, colour) in (
            ("diverge", self.resolve_divergence(battery)),
            ("pack", self.resolve_monitor(battery.pack_valid)),
            ("mid", self.resolve_monitor(battery.midpoint_valid)),
            ("freshness", self.resolve_state(battery, age_seconds)),
        ):
            self._vars[self.COLS.index(name)].set(text)
            self._lbl[name].configure(foreground=colour)


CAL_LABEL_PADDING_PX = 16  # the label's horizontal padding (8 each side)
CAL_LABEL_MIN_WRAP_PX = 200


def cal_label_wraplength(width: int) -> int:
    """Wrap width in pixels for the calibration status label at ``width`` pixels wide."""
    return max(CAL_LABEL_MIN_WRAP_PX, int(width) - CAL_LABEL_PADDING_PX)


def cal_status_text(line: Optional[str]) -> tuple[str, str]:
    """(label text, colour) for the latest CAL line; empty text when there is none."""
    if not line:
        return "", ""
    return f"Calibration: {line}", CAL_STATUS_COLORS.get(cal_line_state(line), "")


class CalibrateDialog(tk.Toplevel):
    """Modal Calibrate dialog: the sequence explained, a speed field, six leg boxes and a
    curl-only box.

    ``self.result`` is a CalibrationChoice after Start (passes "SEEK" when Curl only is
    ticked, else None; legs None when all six boxes are ticked, else the ticked legs),
    otherwise None. Curl only is unticked and every leg box ticked each time the dialog
    opens. Start with no leg ticked is refused with a message. The decisions live in
    firmware.gui.calibration_logic.
    """

    def __init__(self, parent: tk.Widget):
        super().__init__(parent)
        self.title("Calibrate")
        self.resizable(False, False)
        self.transient(parent)
        self.result: Optional[CalibrationChoice] = None

        body = ttk.Frame(self, padding=12)
        body.pack(fill="both", expand=True)
        # The explanation is long, so it scrolls in a box of fixed height: the speed field,
        # the Curl only box and Start must stay on screen on a small laptop display.
        text_box = ttk.Frame(body)
        text_box.pack(fill="both", expand=True)
        self._explanation = tk.Text(
            text_box,
            wrap="word",
            width=72,
            height=14,
            font="TkDefaultFont",
            relief="flat",
            padx=4,
            pady=4,
        )
        scroll = ttk.Scrollbar(text_box, orient="vertical", command=self._explanation.yview)
        self._explanation.configure(yscrollcommand=scroll.set)
        self._explanation.insert("1.0", CALIBRATE_EXPLANATION)
        self._explanation.configure(state="disabled")
        scroll.pack(side="right", fill="y")
        self._explanation.pack(side="left", fill="both", expand=True)

        speed_row = ttk.Frame(body)
        speed_row.pack(anchor="w", pady=(12, 0))
        ttk.Label(
            speed_row, text=f"Speed (PWM {CAL_PWM_MIN}-{CAL_PWM_MAX}, lower is slower):"
        ).pack(side="left")
        self._speed_var = tk.StringVar(value=str(HOST_CAL_DEFAULT_PWM))
        self._entry = ttk.Entry(speed_row, textvariable=self._speed_var, width=6)
        self._entry.pack(side="left", padx=(6, 0))

        # One box per leg, all ticked on every open: only ticked legs move or are saved.
        legs_row = ttk.Frame(body)
        legs_row.pack(anchor="w", pady=(8, 0))
        ttk.Label(legs_row, text="Legs:").pack(side="left")
        self._leg_vars: Dict[str, tk.BooleanVar] = {}
        for leg in LEG_NAMES:
            var = tk.BooleanVar(value=True)
            self._leg_vars[leg] = var
            ttk.Checkbutton(legs_row, text=leg, variable=var).pack(side="left", padx=(8, 0))

        self._curl_only_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            body,
            text="Curl only: curl every leg, then stop (no sweep, saves nothing)",
            variable=self._curl_only_var,
        ).pack(anchor="w", pady=(8, 0))

        self._error_var = tk.StringVar(value="")
        ttk.Label(body, textvariable=self._error_var, foreground=STATE_COLOR_STALE).pack(
            anchor="w", pady=(4, 0)
        )

        buttons = ttk.Frame(body)
        buttons.pack(anchor="e", pady=(8, 0))
        ttk.Button(buttons, text="Start calibration", command=self._on_start).pack(
            side="left", padx=4
        )
        ttk.Button(buttons, text="Cancel", command=self._on_cancel).pack(
            side="left", padx=4
        )

        self.bind("<Return>", lambda e: self._on_start())
        self.bind("<Escape>", lambda e: self._on_cancel())
        self.protocol("WM_DELETE_WINDOW", self._on_cancel)
        self._entry.focus_set()
        self._entry.selection_range(0, "end")
        self.grab_set()

    def _on_start(self):
        try:
            choice = choice_from_dialog(
                self._speed_var.get(),
                bool(self._curl_only_var.get()),
                {leg: bool(var.get()) for leg, var in self._leg_vars.items()},
            )
        except ValueError as exc:  # a bad speed, or NoLegsSelected (no leg ticked)
            self._error_var.set(str(exc))
            return
        self.result = choice
        self.destroy()

    def _on_cancel(self):
        self.result = None
        self.destroy()


def ask_calibration_settings(parent: tk.Widget) -> Optional[CalibrationChoice]:
    """Show the Calibrate dialog; return the speed and passes, or None if cancelled."""
    dialog = CalibrateDialog(parent)
    parent.wait_window(dialog)
    return dialog.result


def create_mcu_sdk(
    *,
    stm: bool = False,
    virtual: bool = False,
    target: McuSerialTarget | None = None,
    baud: int = DEFAULT_BAUD,
):
    if stm:
        from firmware.gui.stm_adapter import KrabbyStmGuiAdapter

        return KrabbyStmGuiAdapter(virtual=virtual)
    return KrabbyMCUSDK(target=target, baud=baud)


class KrabbyTestGUI(tk.Tk):
    # True from a sent C until its robot end line or a Hold All press. A class default,
    # because tk.Tk.__getattr__ would recurse on an unset attribute.
    _cal_awaiting_end = False
    _cal_sent_cal_count = 0  # cal_line_count / notice_line_count just before the last C
    _cal_sent_notice_count = 0
    # HOST-1: Neutral is refused while armed until every hall hip is home. Class
    # defaults (immutable values), for the same tk.Tk.__getattr__ reason.
    _hip_check_armed = False
    _hip_check_reason = ""
    # True while the connect-time watchdog and version queries run (V blocks FRONT):
    # no jog, Neutral or Calibrate meanwhile.
    _startup_busy = False
    # Every CAL line of the current run (cleared by the next C) and how many SDK CAL
    # lines were already taken into it.
    _cal_log_lines: tuple = ()
    _cal_log_seen = 0
    _cal_log_text = None  # the log pane's Text widget; None until _build_cal_log
    _notice_seen = 0
    _recheck_after_hold = False
    _notice_until = 0.0
    _wdog_status: Optional[dict] = None
    _ver_text = ""
    _ver_level = ""
    _ver_reply: Optional[str] = None  # the connect-time V reply (None: no reply)
    _ver_checked = False  # True once the connect-time check has finished
    _wdog_checking = False  # True while a re-check (Hold All, button) queries C WDOG

    def __init__(
        self,
        target: McuSerialTarget | None = None,
        baud: int = DEFAULT_BAUD,
        *,
        stm: bool = False,
        virtual: bool = False,
    ):
        super().__init__()
        # A QuickEdit selection in a Windows console would block every log write
        # (round 6, item 9). A no-op off win32 and without a console.
        disable_console_quick_edit()
        self.title("Krabby MCU Test")
        self.resizable(True, True)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._stm = stm
        self._mcu = create_mcu_sdk(
            stm=stm, virtual=virtual, target=target, baud=baud
        )
        self._joint_rows: Dict[str, JointRow] = {}
        self._connected = False
        self._jog_hold = JogHold(
            self._jog_joint,
            is_pressed=self._jog_pressed,
            hold_count=lambda: getattr(self._mcu, "hold_count", 0),
            frames_fresh=self._front_frames_fresh,
        )
        self._neutral_text = ""  # result of the last Neutral press, shown for a while
        self._neutral_until = 0.0
        self._cal_awaiting_end = False

        self.bind("<FocusOut>", self._on_focus_out)
        self._build_ui()
        self._connect()
        self.after(JOG_TICK_MS, self._jog_tick)

    def _jog_pressed(self, name: str) -> bool:
        jr = self._joint_rows.get(name)
        return jr is not None and jr.is_pressed()

    def _front_frames_fresh(self) -> bool:
        fresh = getattr(self._mcu, "front_frames_fresh", None)
        return True if not callable(fresh) else bool(fresh())

    def _on_focus_out(self, event):
        # <FocusOut> reaches the toplevel for every child too: only the window itself.
        if event.widget is self:
            self._jog_hold.on_focus_out()

    def _jog_tick(self):
        try:
            self._jog_hold.tick()
        finally:
            self.after(JOG_TICK_MS, self._jog_tick)

    def _build_ui(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")

        self._status_var = tk.StringVar(value="Connecting...")
        ttk.Label(top, textvariable=self._status_var, font=FONT_STATUS).pack(
            side="left"
        )
        self._role_var = tk.StringVar(value="Role: ---")
        ttk.Label(top, textvariable=self._role_var, font=FONT_STATUS).pack(
            side="left", padx=(16, 0)
        )

        btn_frame = ttk.Frame(top)
        btn_frame.pack(side="right")
        ttk.Button(btn_frame, text="Hold All", command=self._hold_all).pack(
            side="left", padx=4
        )
        if not self._stm:
            ttk.Button(
                btn_frame, text="Re-check watchdog", command=self._recheck_button
            ).pack(side="left", padx=4)
        if not self._stm:
            ttk.Button(btn_frame, text="Neutral (0.5)", command=self._neutral).pack(
                side="left", padx=4
            )
        ttk.Button(btn_frame, text="Calibrate", command=self._calibrate).pack(
            side="left", padx=4
        )

        # Latest calibration progress line (Mega path only; the STM adapter has none).
        self._cal_var = tk.StringVar(value="")
        if not self._stm:
            self._cal_label = ttk.Label(
                self, textvariable=self._cal_var, font=FONT_STATUS, padding=(8, 0)
            )
            self._cal_label.pack(fill="x")
            # Wrap to the window width so a long line (the 117-character "no SENS"
            # refusal, an echoed follower reason) is shown whole, never clipped.
            self._cal_label.bind("<Configure>", self._wrap_cal_label)
            # Encoder joints that still need homing (from the SENS lines).
            self._banner_var = tk.StringVar(value="")
            self._banner_label = ttk.Label(
                self, textvariable=self._banner_var, font=FONT_STATUS, padding=(8, 0)
            )
            self._banner_label.pack(fill="x")
            self._build_status_labels()
            self._build_cal_log()

        imu_frame = ttk.Frame(self, padding=(8, 0))
        imu_frame.pack(fill="x")
        self._imu_row = ImuRow(imu_frame)
        self._batt_row = BattRow(imu_frame)

        sep = ttk.Separator(self, orient="horizontal")
        sep.pack(fill="x", pady=4)

        canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        self._grid_frame = ttk.Frame(canvas, padding=8)

        self._grid_frame.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=self._grid_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        for c, h in enumerate(JOINT_GRID_HEADERS):
            ttk.Label(
                self._grid_frame, text=h, font=FONT_TABLE_HEADER, anchor="center"
            ).grid(row=0, column=c, padx=4, pady=(0, 4), sticky="ew")

        row = 1
        for group_name, joint_names in JOINT_GROUP_NAMES:
            ttk.Label(
                self._grid_frame,
                text=f"── {group_name} ──",
                font=FONT_GROUP_LABEL,
                foreground=GROUP_LABEL_COLOR,
            ).grid(
                row=row,
                column=0,
                columnspan=len(JOINT_GRID_HEADERS),
                sticky="w",
                pady=(6, 2),
            )
            row += 1
            for jname in joint_names:
                jr = JointRow(self._grid_frame, jname, row, self._jog_hold)
                self._joint_rows[jname] = jr
                row += 1

    def _build_status_labels(self):
        """Watchdog, version and newest ERR/WARN readouts (Mega path)."""
        self._wdog_var = tk.StringVar(value="")
        self._wdog_label = ttk.Label(
            self, textvariable=self._wdog_var, font=FONT_STATUS, padding=(8, 0)
        )
        self._wdog_label.pack(fill="x")
        self._ver_var = tk.StringVar(value="")
        self._ver_label = ttk.Label(
            self, textvariable=self._ver_var, font=FONT_STATUS, padding=(8, 0)
        )
        self._ver_label.pack(fill="x")
        self._notice_var = tk.StringVar(value="")
        self._notice_label = ttk.Label(
            self, textvariable=self._notice_var, font=FONT_STATUS, padding=(8, 0)
        )
        self._notice_label.pack(fill="x")
        for label in (self._wdog_label, self._ver_label, self._notice_label):
            label.bind("<Configure>", self._wrap_status_label)

    def _wrap_status_label(self, event):
        event.widget.configure(wraplength=cal_label_wraplength(event.width))

    def _build_cal_log(self):
        """Scrolling log of every CAL line of the current run (HOST-2)."""
        frame = ttk.Frame(self, padding=(8, 0))
        frame.pack(fill="x")
        ttk.Label(frame, text="CAL log (every line of the current run)", font=FONT_TABLE_HEADER).pack(
            anchor="w"
        )
        box = ttk.Frame(frame)
        box.pack(fill="x")
        self._cal_log_text = tk.Text(
            box, height=7, wrap="word", font=FONT_SENSOR_VALUE, relief="flat", state="disabled"
        )
        scroll = ttk.Scrollbar(box, orient="vertical", command=self._cal_log_text.yview)
        self._cal_log_text.configure(yscrollcommand=scroll.set)
        for name, colour in CAL_LOG_COLORS.items():
            self._cal_log_text.tag_configure(name, foreground=colour)
        scroll.pack(side="right", fill="y")
        self._cal_log_text.pack(side="left", fill="x", expand=True)

    def _connect(self):
        def _do():
            ok = self._mcu.connect()
            self.after(0, self._on_connected, ok)

        threading.Thread(target=_do, daemon=True).start()

    def _on_connected(self, ok: bool):
        if ok:
            self._connected = True
            self._status_var.set(f"Connected: {self._mcu.target}")
            self._poll_telemetry()
            if not self._stm:
                self._start_watchdog_session()
        else:
            self._status_var.set("Connection failed")
            messagebox.showerror(
                "Connection Error", f"Could not connect to {self._mcu.target}"
            )

    def _start_watchdog_session(self):
        """Once after connecting: query the watchdog, read V, start the keep-alive.

        Runs on a worker thread (the queries wait up to a second and V blocks FRONT up
        to 0.6 s), with no joint live: jog, Neutral and Calibrate wait for it.
        """
        mcu = self._mcu
        self._startup_busy = True

        def _do():
            status: dict = {}
            reply = None
            try:
                # Three tries: one lost WDOG line must not leave the keep-alive off.
                status = query_watchdog_retrying(mcu.query_watchdog)
                reply = mcu.read_version()
                if mcu.watchdog_ready():
                    # Gated on _poll_telemetry's heartbeat: a hung GUI lets the
                    # watchdogs stop the motors.
                    mcu.start_keepalive(heartbeat_max_age_s=KEEPALIVE_HEARTBEAT_MAX_AGE_S)
            except Exception:
                logger.exception("Watchdog / version check failed")
            self.after(0, self._on_watchdog_session, status, reply)

        threading.Thread(target=_do, daemon=True).start()

    def _on_watchdog_session(self, status, reply):
        self._wdog_status = status if isinstance(status, dict) else {}
        self._ver_reply = reply if isinstance(reply, str) else None
        self._ver_checked = True
        self._ver_text, self._ver_level = version_summary(reply)
        self._startup_busy = False
        self._ver_var.set(self._ver_text)
        self._ver_label.configure(foreground=LEVEL_COLORS.get(self._ver_level, ""))
        self._update_wdog_label()

    def _keepalive_running(self) -> bool:
        running = getattr(self._mcu, "keepalive_running", False)
        return running if isinstance(running, bool) else False

    def _update_wdog_label(self):
        if self._wdog_status is None:
            return  # the connect-time check has not finished
        text, level = watchdog_summary(self._wdog_status, self._keepalive_running())
        self._wdog_var.set(text)
        self._wdog_label.configure(foreground=LEVEL_COLORS.get(level, ""))

    def _update_notice(self):
        """Show the newest ERR/WARN line (watchdog trip, hip-limit and hip-left-out
        refusals, clamp reports) for NOTICE_SHOWN_S seconds."""
        count = getattr(self._mcu, "notice_line_count", None)
        recent = getattr(self._mcu, "recent_notice_lines", None)
        if not isinstance(count, int) or not callable(recent):
            return
        now = time.time()
        if count != self._notice_seen:
            fresh = max(count - self._notice_seen, 1)
            self._notice_seen = count
            lines = recent(fresh)
            if lines:
                if self._wdog_status:
                    # A trip or a latched refusal: the readout must not stay green.
                    self._wdog_status = apply_watchdog_notices(self._wdog_status, lines)
                    self._update_wdog_label()
                text, level = notice_text(lines[-1], self._cal_awaiting_end)
                self._notice_var.set(text)
                self._notice_label.configure(foreground=LEVEL_COLORS.get(level, ""))
                self._notice_until = now + NOTICE_SHOWN_S
        elif self._notice_until and now > self._notice_until:
            self._notice_until = 0.0
            self._notice_var.set("")

    # --- CAL log (HOST-2) --------------------------------------------------------
    def _append_cal_log(self, line: str):
        self._cal_log_lines = self._cal_log_lines + (line,)
        text = self._cal_log_text
        if text is None:
            return
        tag = cal_log_class(line)
        text.configure(state="normal")
        text.insert("end", line + "\n", (tag,) if tag else ())
        text.configure(state="disabled")
        text.see("end")

    def _reset_cal_log(self, first_line: str = ""):
        """Empty the log for a new run (only the next C does this)."""
        self._cal_log_lines = ()
        text = self._cal_log_text
        if text is not None:
            text.configure(state="normal")
            text.delete("1.0", "end")
            text.configure(state="disabled")
        if first_line:
            self._append_cal_log(first_line)

    def _update_cal_log(self):
        """Take the CAL lines that arrived since the last tick into the log, and arm the
        Neutral interlock on a robot FAIL or ABORTED line."""
        recent = getattr(self._mcu, "recent_cal_lines", None)
        count = getattr(self._mcu, "cal_line_count", None)
        if not callable(recent) or not isinstance(count, int):
            return
        new = count - self._cal_log_seen
        if new <= 0:
            return
        self._cal_log_seen = count
        for line in filter_cal_log(recent(new)):
            self._append_cal_log(line)
            reason = arming_reason(line)
            if reason:
                self._arm_hip_check(reason)

    def _arm_hip_check(self, reason: str):
        self._hip_check_armed = True
        self._hip_check_reason = reason

    def _poll_telemetry(self):
        if not self._connected:
            return
        heartbeat = getattr(self._mcu, "keepalive_heartbeat", None)
        if callable(heartbeat):
            heartbeat()  # the keep-alive feeds only while this loop runs
        states = self._sensor_states()
        for name, jr in self._joint_rows.items():
            jt = self._mcu.joints.get(name)
            jr.update_from_telemetry(jt, states.get(name))

        now = time.time()
        self._imu_row.update(self._mcu.imu)
        self._batt_row.update(self._mcu.battery, now)

        if self._stm:
            self._role_var.set("Role: STM CAN (6 legs)")
        else:
            now = time.time()
            fresh = {
                role
                for role, ts in self._mcu.role_last_seen.items()
                if now - ts < ROLE_STALE_S
            }
            leader = next((r for r in ("FRONT", "UNKWN") if r in fresh), "---")
            self._role_var.set(
                f"Role: {leader}  left={'LEFT' in fresh}  right={'RIGHT' in fresh}"
            )

        if not self._stm:
            self._update_cal_status()
            self._update_banner(states)
            self._update_cal_log()
            self._calibration_in_progress()  # settles the run state, arms on a FAIL
            self._update_notice()
            self._update_wdog_label()

        note = self._neutral_text if time.time() < self._neutral_until else ""
        suffix = f" | {note}" if note else ""
        if self._mcu.last_error:
            self._status_var.set(f"Error: {self._mcu.last_error}")
        elif front_silent(self._mcu):
            # Round 6, item 3: the keep-alive, the re-checks and the jog re-sends wait.
            self._status_var.set(f"{FRONT_SILENT_TEXT}{suffix}")
        elif self._mcu.last_feedback_ts:
            age = time.time() - self._mcu.last_feedback_ts
            if age < 1.0:
                self._status_var.set(f"Connected: {self._mcu.target}{suffix}")
            else:
                self._status_var.set(
                    f"Connected: {self._mcu.target} (stale {age:.0f}s){suffix}"
                )

        self.after(TELEMETRY_REFRESH_MS, self._poll_telemetry)

    def _sensor_states(self) -> Dict[str, str]:
        """SENS codes by joint name; empty for firmware or adapters without them."""
        getter = getattr(self._mcu, "sensor_states", None)
        states = getter() if callable(getter) else None
        return states if isinstance(states, dict) else {}

    def _update_banner(self, states: Dict[str, str]):
        text, colour = encoder_banner(states)
        self._banner_var.set(text)
        self._banner_label.configure(foreground=colour)

    def _wrap_cal_label(self, event):
        self._cal_label.configure(wraplength=cal_label_wraplength(event.width))

    def _update_cal_status(self):
        # The run's robot end line stays shown even if a follower line follows it.
        recent = getattr(self._mcu, "recent_cal_lines", None)
        if callable(recent):
            # Round 7, item 11: an ERROR during a live run shows as a damaged line, in the
            # running colour (cal_status_view); cal_status_line itself is unchanged.
            line, state = cal_status_view(recent())
            text = f"Calibration: {line}" if line else ""
            colour = CAL_STATUS_COLORS.get(state, "") if line else ""
        else:
            text, colour = cal_status_text(getattr(self._mcu, "latest_cal_line", None))
        self._cal_var.set(text)
        self._cal_label.configure(foreground=colour)

    def _jog_joint(self, name: str, pwm: int, hold_epoch: Optional[int] = None) -> Optional[bool]:
        """Send one J line: True when it was sent, False when a gate refused it, None when
        the SDK dropped it for its ``hold_epoch`` (round 7, item 5: an H was written since
        the hold began; not a refusal, so no J 0 follows, and the next tick ends the hold
        on the moved hold_count)."""
        if not self._connected:
            return False
        gate = jog_gate(
            pwm,
            startup_busy=self._startup_busy,
            status=self._wdog_status,
            keepalive_running=self._keepalive_running(),
        )
        if not gate.allowed:
            if gate.reason != REASON_STARTUP:
                self._show_note(gate.message)
            return False
        if pwm != 0:
            # Round 6, item 8: no knee uncurl while its leg's hip reads past 560.
            note = knee_guard_from_joints(
                name, getattr(self._mcu, "joints", {}), pwm, states=self._sensor_states()
            )
            if note:
                self._show_note(note)
                return False
        if pwm != 0 and self._calibration_in_progress():
            # A jog line aborts the run on the firmware and may leave a hip out.
            self._arm_hip_check(ARM_JOG_ABORT)
        if hold_epoch is not None and hasattr(self._mcu, "hold_count"):
            # The SDK checks the epoch and writes under one lock (round 7, item 5). An SDK
            # without hold_count (the STM adapter) gets the plain call.
            wrote = self._mcu.send_command_jog(name, pwm, hold_epoch=hold_epoch)
            return None if wrote is False else True
        self._mcu.send_command_jog(name, pwm)
        return True

    def _hold_all(self):
        if not self._connected:
            self._jog_hold.end_for_hold()
            return
        if self._connected:
            silent = front_silent(self._mcu)
            try:
                # Never refused, FRONT silent or not. JogHold.hold_all ends every hold and
                # writes the H; if the write raises or comes back short, the held joint's
                # J<name> 0 is owed and goes out on the next fresh tick (round 7, item 1;
                # round 8, item 1).
                whole = self._jog_hold.hold_all(self._mcu.send_command_joints_hold)
            except Exception as exc:
                logger.error("Hold (H) failed: %s", exc)
                self._show_note(f"Hold (H) failed: {exc}. Press Hold All again.")
                return
            if whole is False:
                # Round 8, item 1: a short write (no exception) is a failed H too. Only
                # False: the STM adapter's H returns None.
                logger.error("Hold (H) failed: %s", HOLD_NOT_WHOLE_REASON)
                self._show_note(f"Hold (H) failed: {HOLD_NOT_WHOLE_REASON}. Press Hold All again.")
                return
            self._cal_awaiting_end = False  # H aborts any calibration run
            # H keeps every home but may leave a hip out: no Neutral until they are home.
            self._arm_hip_check(ARM_HOLD_ALL)
            if silent:
                self._show_note(HOLD_WHILE_FRONT_SILENT_NOTE)
            # H re-arms a tripped board: ask again so the readout (and the motion gate)
            # follows. Only once the connect-time check has finished.
            if not self._stm and self._wdog_status is not None:
                self._recheck_after_hold = True
                self._start_recheck()

    def _start_recheck(self):
        """Query C WDOG again (three tries) on a worker thread, start the keep-alive if it
        is not running and every board reports on, and refresh the readout."""
        if self._startup_busy or self._wdog_checking:
            return
        if front_silent(self._mcu):
            # Round 6, item 3: no C WDOG while FRONT is silent (it would restart a reset
            # FRONT's bootloader wait, and nothing could answer).
            self._recheck_after_hold = False
            self._show_note(FRONT_SILENT_TEXT)
            return
        mcu = self._mcu
        self._wdog_checking = True

        def _do():
            status: dict = {}
            try:
                status = recheck_watchdog(mcu)
            except Exception:
                logger.exception("Watchdog re-check failed")
            self.after(0, self._on_recheck, status)

        threading.Thread(target=_do, daemon=True).start()

    def _on_recheck(self, status):
        self._wdog_status = status if isinstance(status, dict) else {}
        self._wdog_checking = False
        self._update_wdog_label()
        if self._recheck_after_hold and notice_clears_after_recheck(self._wdog_status):
            # Round 6, item 10: Hold All's re-check found no board stopped, so the last
            # ERR/WARN line (a trip, a refusal) is history.
            self._notice_until = 0.0
            self._notice_var.set("")
        self._recheck_after_hold = False

    def _recheck_button(self):
        """The Re-check watchdog button: C WDOG again, keep-alive started if it was not."""
        if not self._connected or self._stm:
            return
        if self._startup_busy:
            self._show_note(STARTUP_NOTE)
            return
        if self._calibration_in_progress():
            self._show_note(RECHECK_DURING_CALIBRATION_NOTE)
            return
        self._start_recheck()

    def _calibration_in_progress(self) -> bool:
        """True while a calibration run is live (round 6, item 2: run_live): a C sent from
        this window with no end line and no Hold All, or any run the SDK saw start (an
        unrequested one included) with no end, H, connect or close since."""
        return run_live(self._own_run_in_progress(), self._mcu)

    def _own_run_in_progress(self) -> bool:
        """True while a C sent from this window has no end line and no Hold All. The end
        comes from calibration_run_end (round 6, item 7): an ERROR after the run's START is
        a damaged line, not its end."""
        if not self._cal_awaiting_end:
            return False
        if refused_c_line(self._mcu, self._cal_sent_cal_count, self._cal_sent_notice_count):
            # ERR C refused (line cut short): nothing started and nothing moved, so there
            # is no end line to wait for and no hip to check. Show it and stop waiting.
            self._cal_awaiting_end = False
            self._show_note(C_REFUSED_NOTE)
            return False
        recent = getattr(self._mcu, "recent_cal_lines", None)
        lines = recent() if callable(recent) else []
        if isinstance(lines, (list, tuple)):
            end = calibration_run_end(lines)
            if end is not None:
                self._cal_awaiting_end = False
                reason = arming_reason(end)
                if reason:
                    self._arm_hip_check(reason)
                return False
        return True

    def _show_note(self, text: str):
        """Put ``text`` on the status line for NEUTRAL_NOTE_S seconds."""
        self._neutral_text = text
        self._neutral_until = time.time() + NEUTRAL_NOTE_S
        if text:
            self._status_var.set(text)

    def _confirm_version_override(self, message: str) -> bool:
        """B4: the explicit override of a version refusal (a confirm dialog)."""
        return bool(
            messagebox.askyesno(
                VERSION_CONFIRM_TITLE,
                message + VERSION_CONFIRM_ASK,
                icon="warning",
                default="no",
                parent=self,
            )
        )

    def _neutral_gate(self, version_override: bool = False):
        """The whole refusal decision of Neutral (see firmware.gui.calibration_logic)."""
        # First: it settles the run state and arms the HOST-1 check on a FAIL / ABORTED
        # line, which the armed= argument below must see.
        calibrating = self._calibration_in_progress()
        return neutral_gate(
            self._mcu,
            armed=self._hip_check_armed,
            arm_reason=self._hip_check_reason,
            startup_busy=self._startup_busy,
            checking=self._wdog_checking,
            calibrating=calibrating,
            status=self._wdog_status,
            keepalive_running=self._keepalive_running(),
            ver_reply=self._ver_reply,
            ver_checked=self._ver_checked,
            version_override=version_override,
            logged_lines=self._cal_log_lines,
        )

    def _neutral(self):
        """Send 0.5 to every hip and knee that has a position; yaws are never sent.

        Every refusal is decided by ``neutral_gate``: the connect-time check, a
        calibration run sent from this window still in progress (its targets would move
        joints the run is driving or has parked), a watchdog that would stop the motors
        (keep-alive not running, or a board stopped: press Hold All), HOST-1 after a
        failed or aborted run, Hold All or a jog that aborted a run (until every hall hip
        is known home: telemetry pos finite and at most 560/1069; Hold All does not lift
        it, the message names the hips to jog to their curl ends), and a version set that
        is not all the same ``-REV3`` (a confirm dialog can override that one).
        """
        if not self._connected:
            return
        gate = self._neutral_gate()
        if not gate.allowed and gate.overridable:
            if self._confirm_version_override(gate.message):
                gate = self._neutral_gate(version_override=True)
        if not gate.allowed:
            self._show_note(gate.message)
            if gate.reason == REASON_HIP:
                self._append_cal_log("[GUI] " + gate.message)
            return
        self._hip_check_armed = False  # every hall hip is home: the check is satisfied
        cmds, skipped = self._mcu.neutral_targets(0.5)
        if cmds:
            self._mcu.send_command_joints(cmds)
        self._show_note(neutral_note(len(cmds), skipped, self._sensor_states()))

    def _calibrate_gate(self, version_override: bool = False):
        calibrating = self._calibration_in_progress()
        return calibrate_gate(
            startup_busy=self._startup_busy,
            checking=self._wdog_checking,
            calibrating=calibrating,
            status=self._wdog_status,
            keepalive_running=self._keepalive_running(),
            ver_reply=self._ver_reply,
            ver_checked=self._ver_checked,
            version_override=version_override,
        )

    def _calibrate(self):
        if not self._connected:
            return
        if self._stm:
            joint_name = simpledialog.askstring(
                "Calibrate",
                "Joint name (e.g. FLHL for hip pitch, FLKL for knee):",
                parent=self,
            )
            if not joint_name:
                return
            joint_name = joint_name.strip().upper()
            if joint_name not in self._joint_rows:
                messagebox.showerror(
                    "Calibrate",
                    f"Unknown joint {joint_name!r}. Use names like FLHY, FLHL, FLKL.",
                    parent=self,
                )
                return
            try:
                self._mcu.send_calibration_for_joint(joint_name)
            except ValueError as exc:
                messagebox.showerror("Calibrate", str(exc), parent=self)
                return
            messagebox.showinfo(
                "Calibrate",
                f"Sent calibrate for {joint_name} (stall on joints 2-3 only).",
                parent=self,
            )
            return
        # The dialog is modal and would block Hold All, so a run in progress, a stopped or
        # unfed watchdog and a version set that is not all -REV3 refuse before it opens.
        gate = self._calibrate_gate()
        if not gate.allowed and gate.overridable:
            if self._confirm_version_override(gate.message):
                gate = self._calibrate_gate(version_override=True)
        if not gate.allowed:
            self._show_note(gate.message)
            return
        choice = ask_calibration_settings(self)
        if choice is None:
            return
        seen = getattr(self._mcu, "cal_line_count", 0)
        notice_seen = getattr(self._mcu, "notice_line_count", 0)
        try:
            if choice.legs is None:
                sent = self._mcu.send_command_calibrate(choice.pwm, choice.passes)
            else:
                sent = self._mcu.send_command_calibrate(
                    choice.pwm, choice.passes, legs=choice.legs
                )
        except ValueError as exc:
            messagebox.showerror("Calibrate", str(exc), parent=self)
            return
        self._cal_awaiting_end = sent is not None
        self._cal_sent_cal_count = seen if isinstance(seen, int) else 0
        self._cal_sent_notice_count = notice_seen if isinstance(notice_seen, int) else 0
        if sent is not None:
            # Only a sent C clears the log. Lines counted from before the write are this run's.
            self._cal_log_seen = seen if isinstance(seen, int) else 0
            self._reset_cal_log(f"[GUI] {choice_summary(choice)}")

    def _on_close(self):
        self._connected = False
        self._jog_hold.end_for_hold()
        try:
            whole = self._mcu.send_command_joints_hold()
        except Exception:
            whole = False
        if whole is False:
            # Round 7, item 1 (a raise) and round 8, item 1 (a short write): once more (the
            # SDK prefixes ~\n after its 150 ms pause). close() then stops the keep-alive,
            # and the boards' watchdogs stop the joint.
            try:
                self._mcu.send_command_joints_hold()
            except Exception:
                pass
        self._mcu.close()
        self.destroy()
