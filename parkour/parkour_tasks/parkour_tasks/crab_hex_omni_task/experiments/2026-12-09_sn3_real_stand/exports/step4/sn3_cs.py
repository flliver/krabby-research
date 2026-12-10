"""REQ sn3: the SHARED current-sense function (IO-MAP row 83-88). Stdlib only; the laptop runner imports this
file unchanged, and the sim feeds its synthetic IS frames through the same class (SIM-MATCH row 20).

Per joint j, on every telemetry frame of j's board (``update``):

1. **Driven frame**: ``en == 1`` and ``|pwm| >= DRIVEN_PWM`` (60), ``pwm`` = the firmware's signed ``pwmR - pwmL``.
   A stretch is a run of driven frames with the same pwm sign. Any other frame (EN 0, ``|pwm| < 60`` -- the ramp's
   first ~0.12 s, a stop, the small-error band -- or a sign flip) ENDS the stretch: the filter and the clock reset.
   A sign flip starts a new stretch on that same frame.
2. **Clock**: ``t_d = t - t_start``, ``t_start`` = the time of the stretch's first driven frame (so the T write, the
   start delay and the ramp to 60 are not counted). ``t`` is the frame's receive time on the robot, the sim's frame
   time in the sim (seconds, any origin).
3. **Filter**: ``IS_f`` and ``P`` = the means of IS and |pwm| over the last K driven frames of the stretch (fewer at its
   start). K = 6; 8 on the LEFT/RIGHT knees (RLKL, MLKL, RRKL, MRKL: their two-level channels). FRONT knees use 6.
4. **Direction**: ``out`` when ``pwm * OUT_PWM_SIGN[type] > 0`` (hip: + extends = out; knee: + retracts = in).
5. **Level law**: ``B(P) = B0 * (P / P0) ** ALPHA[type]``, (B0, P0) = the joint's seed for that direction.
6. ``u = (IS_f - B(P)) / B(P)``; ``c = clip(0.1 + G * u, 0, 1.5)``; ``g = clip((t_d - 0.10) / 0.30, 0, 1)``.
7. ``joint_value = g * c`` while driven, 0 when not (fw3 holds with the motor off: IS reads 0).
8. Per leg: ``E[83 + leg] = max(joint_value(hip), joint_value(knee)) - 0.5`` (-0.5 when both are stopped). Held
   between frames like every channel; fed in the current step and all 10 history frames.

Seeds: ``set_seed(joint, direction, B0, P0)``. Defaults: OUT = CS-FEED section 3's single-joint air1 column at P0 100
(IO-MAP row 83-88); IN = the step-10 C SEEK 150 strokes at P0 150 (P3 m7.out). The robot's step U replaces each OUT
seed with :func:`seed_from_stretch` over that joint's uncurl (gate-1 frames, at least :data:`SEED_MIN_FRAMES`),
otherwise the default stays.

No FRONT factor on either side (IO-MAP row 83-88): FRONT's group drop stays in the raw IS on the robot and in the sim's
IS generator.
"""
from __future__ import annotations

import math
from collections import deque

SCHEMA = "sn3-cs-v0"

JOINTS = ("FLHL", "FLKL", "FRHL", "FRKL", "MLHL", "MLKL", "MRHL", "MRKL", "RLHL", "RLKL", "RRHL", "RRKL")
#: legs in the network's order (E 83 + i): FL, FR, ML, MR, RL, RR
LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
BOARD = {"FL": "FRONT", "FR": "FRONT", "ML": "LEFT", "RL": "LEFT", "MR": "RIGHT", "RR": "RIGHT"}

DRIVEN_PWM = 60.0
K_DEFAULT = 6
K_LR_KNEE = 8
#: + pwm (pwmR, extend) moves a hip OUT and a knee IN (bundle README 5.5)
OUT_PWM_SIGN = {"HL": +1.0, "KL": -1.0}

#: Nick 2026-12-10 (sn3 step 4 fit, per joint class): IS ~ PWM^alpha from the L 110 air IN moves vs the C SEEK 150 strokes
#: (P3 m7.out, reproduced): hips median ratio 1.13 -> 0.35, knees 1.25 -> 0.60
ALPHA = {"HL": 0.35, "KL": 0.60}
G = 1.5                      # Nick 2026-12-10 (IO-MAP row 83-88, ASSUMED there)
C_OFFSET = 0.1
C_MAX = 1.5
GATE_T0 = 0.10
GATE_RAMP = 0.30
SEED_MIN_FRAMES = 20         # gate-1 frames a step-U uncurl needs to replace the default OUT seed

#: default seeds (B0, P0)
SEED_OUT_DEFAULT = {j: (b, 100.0) for j, b in {
    "FLHL": 10.0, "FLKL": 9.0, "FRHL": 14.0, "FRKL": 8.0, "RLHL": 8.0, "RLKL": 9.0,
    "MLHL": 10.0, "MLKL": 6.0, "RRHL": 10.0, "RRKL": 8.0, "MRHL": 9.0, "MRKL": 7.0}.items()}
SEED_IN_DEFAULT = {j: (b, 150.0) for j, b in {
    "FLHL": 12.4, "FLKL": 11.2, "FRHL": 17.1, "FRKL": 11.5, "RLHL": 9.4, "RLKL": 11.4,
    "MLHL": 11.9, "MLKL": 6.6, "RRHL": 13.1, "RRKL": 7.4, "MRHL": 12.6, "MRKL": 10.1}.items()}


def joint_type(joint: str) -> str:
    return joint[2:]


def k_frames(joint: str) -> int:
    return K_LR_KNEE if (joint_type(joint) == "KL" and BOARD[joint[:2]] != "FRONT") else K_DEFAULT


def level(b0: float, p0: float, p: float, alpha: float) -> float:
    return b0 * (max(p, 1e-6) / p0) ** alpha


def gate(t_d: float) -> float:
    return min(1.0, max(0.0, (t_d - GATE_T0) / GATE_RAMP))


def seed_from_stretch(t, is_, pwm, en, joint: str, min_frames: int = SEED_MIN_FRAMES):
    """(B0, P0) from one uncurl's frames (lists, one entry per frame of that joint): the mean IS and the mean |pwm| over
    its gate-1 frames (driven, t_d >= 0.40 s, same stretch as the first driven frame). None if fewer than
    ``min_frames`` gate-1 frames (keep the default). The stretch must move the joint OUT (pwm sign = OUT_PWM_SIGN of
    its type), else ValueError; en and pwm are coerced as :meth:`CurrentSense.update` does."""
    if joint not in JOINTS:
        raise ValueError(f"unknown joint {joint!r}")
    out_sign = OUT_PWM_SIGN[joint_type(joint)]
    t0 = None
    sgn = 0.0
    sel_is, sel_p = [], []
    for ti, ii, pi, ei in zip(t, is_, pwm, en):
        pi, ei = float(pi), int(ei)
        drv = ei == 1 and abs(pi) >= DRIVEN_PWM
        if not drv:
            if t0 is not None:
                break
            continue
        s = math.copysign(1.0, pi)
        if t0 is None:
            if s != out_sign:
                raise ValueError(f"{joint}: the stretch moves IN (pwm sign {s:+.0f}); seeds come from an OUT uncurl")
            t0, sgn = ti, s
        elif s != sgn:
            break
        if gate(ti - t0) >= 1.0:
            sel_is.append(float(ii))
            sel_p.append(abs(float(pi)))
    if len(sel_is) < min_frames:
        return None
    return sum(sel_is) / len(sel_is), sum(sel_p) / len(sel_p)


class _JointState:
    __slots__ = ("joint", "k", "sign", "t0", "buf_is", "buf_p", "value", "u", "c", "g")

    def __init__(self, joint: str):
        self.joint = joint
        self.k = k_frames(joint)
        self.buf_is = deque(maxlen=self.k)
        self.buf_p = deque(maxlen=self.k)
        self.reset()

    def reset(self):
        self.sign = 0.0
        self.t0 = None
        self.buf_is.clear()
        self.buf_p.clear()
        self.value = 0.0
        self.u = float("nan")
        self.c = 0.0
        self.g = 0.0


class CurrentSense:
    """The shared function's state for one robot (12 joints). Adapter: ``reset()``, ``update(joint, t, is_, pwm, en)``
    on every board frame, ``joint_value(joint)``, ``leg_values(legs=LEGS)``, ``set_seed(joint, direction, B, P0)``."""

    def __init__(self, *, alpha=None, g=G, seeds_out=None, seeds_in=None):
        self.alpha = dict(ALPHA if alpha is None else alpha)
        self.G = float(g)
        self.seeds = {"out": dict(SEED_OUT_DEFAULT), "in": dict(SEED_IN_DEFAULT)}
        if seeds_out:
            self.seeds["out"].update(seeds_out)
        if seeds_in:
            self.seeds["in"].update(seeds_in)
        self.st = {j: _JointState(j) for j in JOINTS}

    # ------------------------------------------------------------------ adapter
    def reset(self):
        for s in self.st.values():
            s.reset()

    def set_seed(self, joint: str, direction: str, B: float, P0: float):
        if joint not in self.st:
            raise ValueError(f"unknown joint {joint!r}")
        if direction not in ("out", "in"):
            raise ValueError(f"direction {direction!r}")
        if not (B > 0 and P0 > 0):
            raise ValueError(f"seed must be positive: {B}, {P0}")
        self.seeds[direction][joint] = (float(B), float(P0))

    def update(self, joint: str, t: float, is_: float, pwm: float, en: int) -> float:
        s = self.st[joint]
        drv = (int(en) == 1) and abs(float(pwm)) >= DRIVEN_PWM
        if not drv:
            s.reset()
            return 0.0
        sgn = math.copysign(1.0, float(pwm))
        if s.t0 is None or sgn != s.sign:
            s.reset()
            s.t0 = float(t)
            s.sign = sgn
        s.buf_is.append(float(is_))
        s.buf_p.append(abs(float(pwm)))
        is_f = sum(s.buf_is) / len(s.buf_is)
        p = sum(s.buf_p) / len(s.buf_p)
        jt = joint_type(joint)
        direction = "out" if sgn * OUT_PWM_SIGN[jt] > 0 else "in"
        b0, p0 = self.seeds[direction][joint]
        b = level(b0, p0, p, self.alpha[jt])
        s.u = (is_f - b) / b
        s.c = min(C_MAX, max(0.0, C_OFFSET + self.G * s.u))
        s.g = gate(float(t) - s.t0)
        s.value = s.g * s.c
        return s.value

    def joint_value(self, joint: str) -> float:
        return self.st[joint].value

    def leg_values(self, legs=LEGS):
        return [max(self.st[leg + "HL"].value, self.st[leg + "KL"].value) - 0.5 for leg in legs]

    # ------------------------------------------------------------------ record
    def constants(self) -> dict:
        return {"schema": SCHEMA, "alpha": dict(self.alpha), "G": self.G, "c_offset": C_OFFSET, "c_max": C_MAX,
                "gate_t0_s": GATE_T0, "gate_ramp_s": GATE_RAMP, "driven_pwm": DRIVEN_PWM,
                "k": {j: k_frames(j) for j in JOINTS}, "seed_min_frames": SEED_MIN_FRAMES,
                "seeds_out": {j: list(v) for j, v in self.seeds["out"].items()},
                "seeds_in": {j: list(v) for j, v in self.seeds["in"].items()}}
