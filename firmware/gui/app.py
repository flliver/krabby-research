from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
import threading
import time
from typing import Dict, Optional

from firmware.krabby_mcu import DEFAULT_BAUD, KrabbyMCUSDK, JOINT_GROUP_NAMES
from firmware.mcu_port import McuSerialTarget
from firmware.interfaces.joint_telemetry import JointTelemetry
from firmware.gui.battery_plot import BatteryPlotWindow, BatteryTelemetryRecorder

JOG_PWM = 200  # jog magnitude sent while a Retract/Extend button is held
TELEMETRY_REFRESH_MS = (
    100  # GUI poll period; decoupled from the firmware's telemetry tick
)
KEEPALIVE_MS = 20  # STM: resend SET_DUTY at 50 Hz (the board stops motors 250 ms after the last)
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


class JointRow:
    """One row in the telemetry grid: name, jog buttons, live values."""

    def __init__(self, parent: tk.Widget, name: str, row: int, jog_cb):
        self.name = name
        self._jog_cb = jog_cb
        self._active_dir = 0

        self.lbl_name = ttk.Label(parent, text=name, font=FONT_JOINT_NAME, width=6)
        self.lbl_name.grid(row=row, column=0, padx=4, pady=2, sticky="w")

        self.btn_retract = ttk.Button(parent, text="\u25c0 Retract", width=10)
        self.btn_retract.grid(row=row, column=1, padx=2, pady=2)
        self.btn_retract.bind("<ButtonPress-1>", lambda e: self._start_jog(1))
        self.btn_retract.bind("<ButtonRelease-1>", lambda e: self._stop_jog())
        self.btn_retract.bind("<Leave>", lambda e: self._leave())

        self.btn_extend = ttk.Button(parent, text="Extend \u25b6", width=10)
        self.btn_extend.grid(row=row, column=2, padx=2, pady=2)
        self.btn_extend.bind("<ButtonPress-1>", lambda e: self._start_jog(-1))
        self.btn_extend.bind("<ButtonRelease-1>", lambda e: self._stop_jog())
        self.btn_extend.bind("<Leave>", lambda e: self._leave())

        self.var_pot = tk.StringVar(value=NO_VALUE_TEXT)
        self.var_cur = tk.StringVar(value=NO_VALUE_TEXT)
        self.var_pwm = tk.StringVar(value=NO_VALUE_TEXT)
        self.var_hall = tk.StringVar(value=NO_VALUE_TEXT)

        ttk.Label(parent, textvariable=self.var_pot, width=6, anchor="e").grid(
            row=row, column=3, padx=4
        )
        ttk.Label(parent, textvariable=self.var_cur, width=6, anchor="e").grid(
            row=row, column=4, padx=4
        )
        ttk.Label(parent, textvariable=self.var_pwm, width=10, anchor="e").grid(
            row=row, column=5, padx=4
        )
        ttk.Label(parent, textvariable=self.var_hall, width=6, anchor="e").grid(
            row=row, column=6, padx=4
        )

    def _start_jog(self, direction: int):
        self._active_dir = direction
        self._jog_cb(self.name, direction * JOG_PWM)

    def _leave(self):
        """Pointer left a button: if it was held, stop (the release may never reach us)."""
        if self._active_dir:
            self._stop_jog()

    def _stop_jog(self):
        self._active_dir = 0
        self._jog_cb(self.name, 0)

    def update_from_telemetry(self, jt: Optional[JointTelemetry]):
        if jt is None:
            return
        self.var_pot.set(str(jt.pot))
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
            "region", "safety state", "diverge", "pack", "mid", "freshness"]
    # Numeric columns fit in 7; the word columns do not. "DIVERGED" is 8, and a
    # clipped fault label is worse than none.
    COL_WIDTHS = {
        "region": 14,
        "safety state": 20,
        "diverge": 9,
        "pack": 6,
        "mid": 6,
        "freshness": 9,
    }
    # Columns whose colour carries meaning, so their labels are kept by name
    # rather than by an offset from the end of COLS.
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
            _state_label(battery.power_safety_state),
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
    def __init__(
        self,
        target: McuSerialTarget | None = None,
        baud: int = DEFAULT_BAUD,
        *,
        stm: bool = False,
        virtual: bool = False,
    ):
        super().__init__()
        self.title("Krabby MCU Test")
        self.resizable(True, True)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._stm = stm
        self._mcu = create_mcu_sdk(
            stm=stm, virtual=virtual, target=target, baud=baud
        )
        self._battery_recorder = BatteryTelemetryRecorder()
        self._joint_rows: Dict[str, JointRow] = {}
        self._connected = False

        self._build_ui()
        if self._stm:
            # The STM stream keeps a held jog alive, so a lost release must not leave it
            # running: stop all jogs on focus loss and on any button release in the window.
            self.bind("<FocusOut>", self._on_focus_out)
            self.bind_all("<ButtonRelease>", lambda e: self._stop_all_jogs())
        self._connect()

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
            ttk.Button(btn_frame, text="Neutral (0.5)", command=self._neutral).pack(
                side="left", padx=4
            )
        ttk.Button(btn_frame, text="Calibrate", command=self._calibrate).pack(
            side="left", padx=4
        )
        ttk.Button(
            btn_frame, text="Battery Plot", command=self._open_battery_plot
        ).pack(side="left", padx=4)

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

        headers = ["Joint", "Retract", "Extend", "Pot", "Cur", "PWM", "Hall"]
        for c, h in enumerate(headers):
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
            ).grid(row=row, column=0, columnspan=7, sticky="w", pady=(6, 2))
            row += 1
            for jname in joint_names:
                jr = JointRow(self._grid_frame, jname, row, self._jog_joint)
                self._joint_rows[jname] = jr
                row += 1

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
            if self._stm:
                self._keepalive_tick()
        else:
            self._status_var.set("Connection failed")
            messagebox.showerror(
                "Connection Error", f"Could not connect to {self._mcu.target}"
            )

    def _keepalive_tick(self):
        """STM: keep the SET_DUTY stream alive so a held jog keeps driving until release."""
        if not self._connected:
            return
        self._mcu.keepalive()
        self.after(KEEPALIVE_MS, self._keepalive_tick)

    def _poll_telemetry(self):
        if not self._connected:
            return
        for name, jr in self._joint_rows.items():
            jt = self._mcu.joints.get(name)
            jr.update_from_telemetry(jt)

        now = time.time()
        self._battery_recorder.observe(
            self._mcu.battery, self._mcu.last_power_message, now
        )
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

        if self._stm and self._mcu.calibrating:
            self._status_var.set("Calibrating (all duties held at zero, jogs disabled)...")
        elif self._mcu.last_error:
            self._status_var.set(f"Error: {self._mcu.last_error}")
        elif self._mcu.last_feedback_ts:
            age = time.time() - self._mcu.last_feedback_ts
            if age < 1.0:
                self._status_var.set(f"Connected: {self._mcu.target}")
            else:
                self._status_var.set(
                    f"Connected: {self._mcu.target} (stale {age:.0f}s)"
                )

        self.after(TELEMETRY_REFRESH_MS, self._poll_telemetry)

    def _jog_joint(self, name: str, pwm: int):
        if not self._connected:
            return
        self._mcu.send_command_jog(name, pwm)

    def _on_focus_out(self, event):
        if event.widget is self:  # the window itself, not a child changing focus
            self._stop_all_jogs()

    def _stop_all_jogs(self):
        if self._connected and self._stm:
            self._mcu.stop_all_jogs()

    def _hold_all(self):
        if self._connected:
            self._mcu.send_command_joints_hold()

    def _neutral(self):
        if not self._connected:
            return
        cmds = {}
        for _, names in JOINT_GROUP_NAMES:
            for n in names:
                cmds[n] = 0.5
        self._mcu.send_command_joints(cmds)

    def _calibrate(self):
        if not self._connected:
            return
        if self._stm:
            joint_name = simpledialog.askstring(
                "Calibrate",
                "Joint name (e.g. FLHL for hip pitch, FLKL for knee, FLHY for hip yaw):",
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
            if self._mcu.is_yaw_joint(joint_name) and not messagebox.askyesno(
                "Calibrate yaw",
                f"{joint_name} is a hip yaw joint. Calibration drives it to both of its stops "
                "(stall detection). Make sure the yaw sweep is clear. Continue?",
                parent=self,
            ):
                return
            if self._mcu.calibrating:
                messagebox.showerror(
                    "Calibrate", "A calibration is already running.", parent=self
                )
                return
            try:
                self._mcu.start_calibration(
                    joint_name,
                    lambda outcome, error, name=joint_name: self._on_calibration_done_thread(
                        name, outcome, error
                    ),
                )
            except (ValueError, RuntimeError) as exc:
                messagebox.showerror("Calibrate", str(exc), parent=self)
            return
        if messagebox.askyesno(
            "Calibrate", "This will move ALL limbs to find limits. Continue?"
        ):
            self._mcu.send_command_calibrate()

    def _on_calibration_done_thread(self, joint_name, outcome, error):
        """Worker thread: hand the result to the Tk thread."""
        try:
            self.after(0, self._show_calibration_result, joint_name, outcome, error)
        except (RuntimeError, tk.TclError):
            pass  # window already closed

    def _show_calibration_result(self, joint_name, outcome, error):
        from firmware.gui.stm_adapter import describe_calibration

        if not self._connected:
            return
        self._status_var.set(f"Connected: {self._mcu.target}")
        if error is not None:
            messagebox.showerror(
                "Calibrate", f"{joint_name}: calibration failed: {error}", parent=self
            )
            return
        text = describe_calibration(joint_name, outcome)
        if outcome.state == "report" and outcome.report is not None and outcome.report.ok:
            messagebox.showinfo("Calibrate", text, parent=self)
        else:
            messagebox.showwarning("Calibrate", text, parent=self)

    def _open_battery_plot(self):
        BatteryPlotWindow(self, self._battery_recorder)

    def _on_close(self):
        self._connected = False
        try:
            self._mcu.send_command_joints_hold()
        except Exception:
            pass
        self._mcu.close()
        self.destroy()
