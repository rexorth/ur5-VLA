"""Find the table with the closed gripper: lower the pointing-down tool at 5 mm/s until the F/T
sensor feels 2 N, and report where the flange was. The table's height is known (a plane fit), so
the flange height at contact gives the closed fingertips' length past the flange, which
`ur5vla locate-printer --tip-m` uses in place of the CAD number (printer_pose.TIP_M).

The sensor is NOT tared: it holds its zero from the calibration pose, and the door policy's stored
tare depends on it. The descent keeps the tool's orientation, so the tool's weight is the same in
every reading; the force is how far a reading is from the mean of the first 0.5 s, with the arm
still.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .control.safety import SafetyLayer, describe
from .robot import Arm, ArmError, FTSensor
from .robot import ik
from .robot.kinematics import fk

SPEED_M_S = 0.005           # 5 mm/s: under 0.05 mm per 8 ms tick
THRESHOLD_N = 2.0           # the 2026-11-12 tcp_offset_m measurement stopped at 1.9 N
PAST_GUESS_M = 0.015        # the descent ends this far below where the guessed fingertip meets the table
MAX_TILT_DEG = 3.0          # the tool must point straight down
TABLE_Z_M = -0.014          # wrist-camera plane fit (cube.table_z_m in configs/policy/scripted_cube.yaml)
BASELINE_S = 0.5            # the arm still, before the descent
ONSET_N = 0.3               # the zero-force fit uses the samples from here up to the threshold
RETRACT_SPEED_RAD_S = 0.2
RETRACT_ACCEL_RAD_S2 = 0.5
IK_POS_TOL_M = 2e-5         # a step is 0.04 mm: the default 0.5 mm would never move
IK_ROT_TOL_RAD = math.radians(0.05)
START_ABOVE_MIN_M = 0.005   # the guessed fingertip must start this far above the table ...
START_ABOVE_MAX_M = 0.050   # ... and no further: the descent takes 10 s


@dataclass(frozen=True)
class Sample:
    t_s: float
    flange_z_m: float       # fk(measured q)
    force_n: float          # |F - F_baseline|, force xyz


@dataclass(frozen=True)
class Probe:
    outcome: str            # 'contact' | 'no_contact' | 'stopped'
    detail: str             # why it stopped, for 'stopped'; how the retract went if it did not
    start_q: np.ndarray
    samples: tuple[Sample, ...]
    retracted: bool         # the arm is back at start_q


@dataclass(frozen=True)
class Contact:
    flange_z_at_threshold_m: float
    flange_z_at_zero_force_m: float | None      # linear fit of force against z over the onset, at 0 N
    stiffness_n_per_mm: float | None


def tilt_deg(q: np.ndarray) -> float:
    """How far the tool axis is from straight down."""
    return math.degrees(math.acos(float(np.clip(-fk(q)[2, 2], -1.0, 1.0))))


def tip_length_m(flange_z_m: float, table_z_m: float, q: np.ndarray) -> float:
    """The fingertips' length past the flange, along the tool axis, when the tips touch the table."""
    return (flange_z_m - table_z_m) / float(-fk(q)[2, 2])


def contact_height(samples, threshold_n: float = THRESHOLD_N) -> Contact | None:
    """Where the flange was when the force crossed the threshold, and where a line through the
    onset says it crossed zero. None if the force never reached the threshold."""
    samples = list(samples)
    hit = next((i for i, s in enumerate(samples) if s.force_n >= threshold_n), None)
    if hit is None:
        return None
    s1 = samples[hit]
    if hit > 0 and s1.force_n > samples[hit - 1].force_n:
        s0 = samples[hit - 1]
        frac = (threshold_n - s0.force_n) / (s1.force_n - s0.force_n)
        z_threshold = s0.flange_z_m + frac * (s1.flange_z_m - s0.flange_z_m)
    else:
        z_threshold = s1.flange_z_m
    onset = [s for s in samples[:hit + 1] if s.force_n >= ONSET_N]
    if len(onset) < 3 or len({s.flange_z_m for s in onset}) < 2:
        return Contact(z_threshold, None, None)
    z = np.array([s.flange_z_m for s in onset])
    f = np.array([s.force_n for s in onset])
    slope, offset = np.polyfit(z, f, 1)         # N per m: negative, the force rises as z falls
    if slope >= 0:
        return Contact(z_threshold, None, None)
    z_zero = float(-offset / slope)
    if z_zero < z_threshold:                    # the fit puts first contact below the threshold
        return Contact(z_threshold, None, float(-slope / 1000.0))
    return Contact(z_threshold, z_zero, float(-slope / 1000.0))


def probe_down(arm: Arm, ft: FTSensor, safety: SafetyLayer, *, max_travel_m: float) -> Probe:
    """Lower the tool straight down from where it is until the force reaches THRESHOLD_N, then stop
    and go back to the start. Never tares the sensor. servo_stop runs on every way out after the
    first servo_j. Nothing moves if the tool is not pointing straight down."""
    period = safety.period_s
    state = arm.read_state()
    start_q = state.q.copy()
    tilt = tilt_deg(start_q)
    if tilt > MAX_TILT_DEG:
        return Probe('stopped', f'the tool is {tilt:.1f} deg from pointing straight down '
                                f'(limit {MAX_TILT_DEG:.0f} deg)', start_q, (), True)
    T = fk(start_q)
    R, p0 = T[:3, :3], T[:3, 3]
    samples: list[Sample] = []
    outcome, detail = 'stopped', ''
    servoing = False
    try:
        ft.wrench()             # a reading averages everything since the last one: the gripper closing, too
        baseline = []
        for _ in range(max(1, round(BASELINE_S / period))):
            token = arm.init_period()
            w = ft.wrench()
            if w is None or (fault := ft.fault()) is not None:
                return Probe('stopped', f'F/T sensor: {fault if w is not None else "no reading"}',
                             start_q, (), True)
            baseline.append(w[:3])
            arm.wait_period(token)
        f0 = np.mean(baseline, axis=0)
        q_prev = start_q
        n = 0
        while True:
            token = arm.init_period()
            n += 1
            t = n * period
            depth = min(SPEED_M_S * t, max_travel_m)
            q = ik.solve(p0 - np.array([0.0, 0.0, depth]), R, q_prev, np.zeros(3), safety.q_min, safety.q_max,
                         pos_tol_m=IK_POS_TOL_M, rot_tol_rad=IK_ROT_TOL_RAD)
            if q is None:
                detail = f'no joint solution {depth * 1000:.1f} mm below the start'
                break
            v = safety.check_command(q, q_prev, state.q)
            if v is not None:
                detail = describe(v)
                break
            servoing = True
            arm.servo_j(q)
            q_prev = q
            state = arm.read_state()
            w = ft.wrench()
            if w is None or (fault := ft.fault()) is not None:
                detail = f'F/T sensor: {fault if w is not None else "no reading"}'
                break
            state.ft = w
            v = safety.check_state(state)
            if v is not None:
                detail = describe(v)
                break
            force = float(np.linalg.norm(w[:3] - f0))
            samples.append(Sample(t, float(fk(state.q)[2, 3]), force))
            if force >= THRESHOLD_N:
                outcome = 'contact'
                break
            if depth >= max_travel_m:
                outcome = 'no_contact'
                break
            arm.wait_period(token)
    except ArmError as exc:
        detail = str(exc)
    finally:
        if servoing:
            arm.servo_stop()
    retracted = False
    if servoing:
        try:
            if safety.robot_condition(arm.read_state()) is None:
                arm.move_j(start_q, RETRACT_SPEED_RAD_S, RETRACT_ACCEL_RAD_S2)
                retracted = True
            else:
                detail = (detail + '; ' if detail else '') + 'the robot is stopped: not retracted'
        except ArmError as exc:
            detail = (detail + '; ' if detail else '') + f'retract failed: {exc}'
    else:
        retracted = True
    return Probe(outcome, detail, start_q, tuple(samples), retracted)
