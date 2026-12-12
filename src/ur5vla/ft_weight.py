"""`ur5vla ft-weight`: check and refit the tool-weight model that compensates the F/T sensor.

The model (robot/ft_sensor.py ToolWeight) says that, relative to the pose where the sensor was zeroed
(the tare pose), the tool's weight shows in the reading as

    offset(q) = [ m d(q),  c x m d(q) ],      d(q) = g(q) - g(q_tare)

with m the mass, c its centre from the sensor's torque origin, and g(q) gravity (m/s^2) in the
flange's axes. This module fits m and c from readings taken at many still poses, and nothing else:
it does not interpolate a table, so it holds at any orientation, which the door policy needs
(wrist 2 from 50 to past 180 deg).

The sensor's zero is not exact: it has drifted since the tare, and the tare itself carries the sensor's
noise. A constant 6-vector b stands for that, so the readings are modelled as

    r_i = [ m d_i + b_f,  p x d_i + b_t ]     with p = m c

which is linear in (m, b_f) for the force and in (p, b_t) for the torque. The two halves share no
unknowns, so each is one small least-squares problem, and c = p / m after. (Solving for m and c
directly would be bilinear.) b is fitted so that it does not bias m and c; it is not part of the
config's model, so what the policy sees after pasting the fit still carries b.

No hardware here: the arm and sensor are driven by cli.cmd_ft_weight; this file is the pose list,
the fit, the report and the record.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .robot.ft_sensor import ToolWeight

DIR = 'ft_weight'               # under logging.root: one record per measurement session
MIN_POSES = 6                   # below this the conditioning is not worth computing
# Column-normalised condition number of the force / torque design matrices. A well-spread set of
# poses gives a few units; past REFUSE_COND the design is (nearly) singular, so some direction of
# the parameters is determined by noise alone.
WARN_COND = 15.0
REFUSE_COND = 100.0
# What the door policy's training noise covers (docs/door-policy.md): bias per force axis (N) and
# torque axis (N·m). A leftover within it is acceptable.
TOLERANCE = np.array([1.5] * 3 + [0.08] * 3)
STALE_TARE_S = 4 * 3600.0       # a zero older than this has probably drifted; the fit absorbs it
MIN_TILT = 3.0                  # m/s^2: the least change of gravity in the flange's axes worth fitting
MOVED_DEG = 0.2                 # more motion than this during a reading and it is not a still pose


class FitError(Exception):
    """The readings cannot give a tool-weight model (too few poses, too little variety, a mass
    that is not positive). The message says what to change."""


def default_poses(tare_q_deg) -> list[list[float]]:
    """Joint degrees of the poses to read at: the tare pose's base, shoulder and elbow, with the three
    wrists swept over the orientations the door policy reaches. Wrist 2 runs from 50 to 230 deg (past
    the 180 where the gripper points along the forearm's plane level, to pointing up); wrist 1 and
    wrist 3 vary widely, since gravity in the flange's axes needs the tool tilted in more than one
    direction. The first pose has the gripper level (wrist 2 at 180); the tare pose itself
    (w1 -90, w2 90, w3 0) is in the list, where the reading should be the sensor's drift alone.
    Grouped by wrist 2 so the moves between them are short."""
    base = [float(v) for v in tare_q_deg[:3]]
    wrists = [
        (-90, 180, 0), (-90, 180, 90), (-90, 180, -90), (-45, 180, 0), (-135, 180, 0),
        (-90, 225, 0), (-90, 225, 90), (-45, 215, -90), (-135, 215, 0),
        (-90, 135, 0), (-90, 135, 90), (-90, 135, -90),
        (-45, 90, 0), (-45, 90, 90), (-135, 90, 0), (-135, 90, -90), (-90, 90, 0),
        (-90, 50, 0), (-90, 50, 90), (-90, 50, -90), (-45, 60, 0), (-135, 60, 0),
    ]
    return [base + [float(v) for v in w] for w in wrists]


def gravity_deltas(q_deg: np.ndarray, tare_q_deg) -> np.ndarray:
    """(n, 3) d_i = g(q_i) - g(q_tare), m/s^2, in the flange's axes."""
    g_tare = ToolWeight.gravity(np.deg2rad(np.asarray(tare_q_deg, dtype=float)))
    return np.array([ToolWeight.gravity(np.deg2rad(q)) - g_tare for q in np.atleast_2d(q_deg)])


def model(q_deg: np.ndarray, tare_q_deg, mass_kg: float, com_m, bias=None) -> np.ndarray:
    """(n, 6) what the readings should be for this mass and centre (and constant offset)."""
    f = mass_kg * gravity_deltas(q_deg, tare_q_deg)
    out = np.hstack([f, np.cross(np.asarray(com_m, dtype=float), f)])
    return out if bias is None else out + np.asarray(bias, dtype=float)


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _design(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The force rows (3n x 4: m, b_f) and torque rows (3n x 6: p, b_t) of the linear model."""
    n = len(d)
    force, torque = np.zeros((3 * n, 4)), np.zeros((3 * n, 6))
    for i, di in enumerate(d):
        rows = slice(3 * i, 3 * i + 3)
        force[rows, 0] = di
        force[rows, 1:] = np.eye(3)
        torque[rows, :3] = -_skew(di)           # p x d = -[d]x p
        torque[rows, 3:] = np.eye(3)
    return force, torque


def _cond(a: np.ndarray) -> float:
    """Condition number with the columns scaled to unit length, so it measures the poses' variety and
    not the units of the unknowns."""
    return float(np.linalg.cond(a / np.linalg.norm(a, axis=0)))


@dataclass(frozen=True)
class Fit:
    mass_kg: float
    com_m: np.ndarray               # (3,)
    bias: np.ndarray                # (6,) constant offset: the zero's drift since the tare
    cond_force: float
    cond_torque: float

    def warnings(self, n: int) -> list[str]:
        out = []
        if n < 10:
            out.append(f'only {n} poses: more give a steadier fit')
        for name, cond in (('force', self.cond_force), ('torque', self.cond_torque)):
            if cond > WARN_COND:
                out.append(f'the {name} part is poorly conditioned (cond {cond:.0f}, want under '
                           f'{WARN_COND:.0f}): the poses tilt the tool in too few directions, so its '
                           f'result is less certain. Add poses with wrist 1 and wrist 3 turned further')
        return out


def fit(q_deg, wrench, tare_q_deg) -> Fit:
    """Least-squares tool mass, centre of mass and constant offset from readings (n, 6) at joints
    q_deg (n, 6), the sensor zeroed at tare_q_deg. Raises FitError when they cannot determine them."""
    q_deg, wrench = np.atleast_2d(np.asarray(q_deg, float)), np.atleast_2d(np.asarray(wrench, float))
    if len(q_deg) != len(wrench) or q_deg.shape[1] != 6 or wrench.shape[1] != 6:
        raise FitError('q and readings must be (n, 6) arrays of the same length')
    if len(q_deg) < MIN_POSES:
        raise FitError(f'{len(q_deg)} pose(s): at least {MIN_POSES} are needed')
    d = gravity_deltas(q_deg, tare_q_deg)
    if np.ptp(d, axis=0).max() < MIN_TILT:
        raise FitError(f'the poses hardly tilt the tool (gravity in the flange\'s axes changes by under '
                       f'{MIN_TILT} m/s^2): vary wrist 1 and wrist 2; turning about gravity changes nothing')
    force, torque = _design(d)
    cond_f, cond_t = _cond(force), _cond(torque)
    worst = max(cond_f, cond_t)
    if not np.isfinite(worst) or worst > REFUSE_COND:
        raise FitError(f'the poses do not tilt the tool enough to tell the mass and centre apart '
                       f'(condition number {worst:.3g}, limit {REFUSE_COND:.0f}). Gravity in the '
                       f'flange\'s axes must change in at least two directions: vary wrist 1 and wrist 2, '
                       f'not only wrist 3 (turning about gravity changes nothing)')
    f = wrench[:, :3].reshape(-1)
    t = wrench[:, 3:].reshape(-1)
    (m, *b_f), *_ = np.linalg.lstsq(force, f, rcond=None)
    (*p, b_t0, b_t1, b_t2), *_ = np.linalg.lstsq(torque, t, rcond=None)
    if not m > 0.05:
        raise FitError(f'the fitted mass is {m:.3f} kg: nothing readable hangs from the sensor, or it '
                       f'reads zero (a dry run), or the readings are not from still poses')
    return Fit(float(m), np.array(p) / m, np.array([*b_f, b_t0, b_t1, b_t2]), cond_f, cond_t)


def leftover(q_deg, wrench, tare_q_deg, mass_kg: float, com_m, bias=None) -> np.ndarray:
    """(n, 6) reading less the model: what is left for contact to explain."""
    return np.asarray(wrench, float) - model(q_deg, tare_q_deg, mass_kg, com_m, bias)


def stats(res: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per axis RMS and largest magnitude of (n, 6) leftovers."""
    return np.sqrt((res ** 2).mean(axis=0)), np.abs(res).max(axis=0)


AXES = ('Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz')


def _row(label: str, res: np.ndarray) -> str:
    rms, mx = stats(res)
    return f'  {label:<26}' + ''.join(f'{v:7.2f}' for v in rms[:3]) + ''.join(f'{v:7.3f}' for v in rms[3:]) + \
        '   |' + ''.join(f'{v:6.2f}' for v in mx[:3]) + ''.join(f'{v:7.3f}' for v in mx[3:])


def report(q_deg, wrench, tare_q_deg, result: Fit, current: tuple[float, list[float]] | None) -> str:
    """The text for the operator: the fit, the leftovers per pose and per axis for the config's
    current model and for the refit, and the lines to paste."""
    q_deg, wrench = np.atleast_2d(q_deg), np.atleast_2d(wrench)
    new = leftover(q_deg, wrench, tare_q_deg, result.mass_kg, result.com_m)           # as pasted
    fitted = leftover(q_deg, wrench, tare_q_deg, result.mass_kg, result.com_m, result.bias)
    old = None if current is None else leftover(q_deg, wrench, tare_q_deg, *current)
    lines = [f'{len(q_deg)} poses, sensor zeroed at {np.round(tare_q_deg, 1).tolist()} deg', '',
             'leftover after taking the model off the reading (N, N·m); refit = as pasted:',
             '  pose  joints (deg)' + ' ' * 31 + '|F| now  |T| now  |F| refit  |T| refit']
    for i, q in enumerate(q_deg):
        o = ('   n/a     n/a  ' if old is None else
             f'{np.linalg.norm(old[i, :3]):7.2f} {np.linalg.norm(old[i, 3:]):8.3f}  ')
        lines.append(f'  {i + 1:>3}  {np.round(q, 0).astype(int).tolist()!s:<44}{o}'
                     f'{np.linalg.norm(new[i, :3]):8.2f} {np.linalg.norm(new[i, 3:]):9.3f}')
    lines += ['', '                              RMS' + ' ' * 36 + 'max',
              '                             ' + ''.join(f'{a:>7}' for a in AXES) + '   |'
              + ''.join(f'{a:>6}' for a in AXES)]
    if old is not None:
        lines.append(_row('current config', old))
    lines += [_row('refit (as pasted)', new), _row('refit, offset taken out', fitted), '']
    lines.append(f'fitted offset b (the sensor\'s drift since its zero): F {np.round(result.bias[:3], 2).tolist()} N, '
                 f'T {np.round(result.bias[3:], 3).tolist()} N·m')
    lines.append(f'conditioning: force {result.cond_force:.1f}, torque {result.cond_torque:.1f} '
                 f'(want under {WARN_COND:.0f})')
    rms_new, _ = stats(new)
    rms_fit, _ = stats(fitted)
    warns = result.warnings(len(q_deg))
    if np.any(rms_fit > TOLERANCE):
        warns.append('the fit leaves more than the policy tolerance (1.5 N, 0.08 N·m per axis) even with '
                     'the offset taken out: inertia, a cable pulling on the sensor, or the arm moving '
                     'while it was read. Redo the readings with the arm still and nothing touching it')
    elif np.any(rms_new > TOLERANCE):
        warns.append('the offset b is bigger than the policy tolerance (1.5 N, 0.08 N·m per axis): the '
                     'sensor has drifted since its zero. Zero it again (`ur5vla prepare`) before running')
    lines += [f'WARNING: {w}' for w in warns]
    lines += ['', 'to use it, paste under ft_sensor: in the config (this command never writes it):',
              f'tool_mass_kg: {result.mass_kg:.3f}',
              f'tool_com_m: [{result.com_m[0]:.4f}, {result.com_m[1]:.4f}, {result.com_m[2]:.4f}]']
    return '\n'.join(lines)


def tare_note(record: dict | None, tare_q_deg, now: float) -> str | None:
    """Say so when the sensor's zero is not a recent one at the calibration pose. `record`: the
    ft_tare.json that the sensor still holds (cli._kept_tare), or None. The fit's offset absorbs the
    drift, but the reader should know the readings are relative to a zero that may be old."""
    if record is None:
        return ('no tare record that this sensor still holds: the zero was not set by `ur5vla prepare` '
                'at the calibration pose (or the sensor was power-cycled since). The fit assumes the '
                'sensor was zeroed at the calibration pose; its offset term absorbs drift, but run '
                '`ur5vla prepare` first for a clean measurement')
    if record.get('q_deg') != list(tare_q_deg):
        return f"the sensor's zero was set at {record.get('q_deg')}, not at the calibration pose {list(tare_q_deg)}"
    age = now - float(record.get('time', 0.0))
    if age > STALE_TARE_S:
        return (f'the sensor was zeroed {age / 3600:.1f} h ago: it has likely drifted since; the fit\'s '
                f'offset absorbs that, but `ur5vla prepare` zeroes it fresh')
    return None


def save(root: Path, q_deg, wrench, tare_q_deg, tare_time: float | None, sensor: str,
         current: tuple[float, list[float]] | None) -> Path:
    """Write the readings under root/ft_weight/ so a refit can be recomputed offline (--record)."""
    path = root / DIR / f'{time.strftime("%Y%m%d-%H%M%S")}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        'time': time.time(), 'sensor': sensor, 'tare_q_deg': list(map(float, tare_q_deg)),
        'tare_time': tare_time, 'q_deg': np.asarray(q_deg).tolist(), 'wrench': np.asarray(wrench).tolist(),
        'config_model': None if current is None else {'mass_kg': current[0], 'com_m': list(current[1])},
    }, indent=1))
    return path


def load(path) -> dict:
    try:
        data = json.loads(Path(path).read_text())
        data['q_deg'], data['wrench'] = np.array(data['q_deg'], float), np.array(data['wrench'], float)
        np.asarray(data['tare_q_deg'], dtype=float)
    except (OSError, ValueError, KeyError) as exc:
        raise FitError(f'{path}: not a readable ft-weight record ({exc})') from exc
    return data
