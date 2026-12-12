"""The printer frame is the runtime's (door_policy_runtime.PrinterPose): origin bottom-front centre ON
THE TABLE, +x out of the front, +y along the front towards the handle (right, looking at the door),
+z up; yaw is the direction of +x in the UR base frame.

Every touch is made with the closed fingertips and the wrist camera on top. The fingers close along
flange x and the camera sits on flange -y, so the fingertips' top face is at flange y = -GRIP_HALF_M
and their bottom face at +GRIP_HALF_M. Pointed down at the door, the fingertips touch it with their
top edge, whatever the angle: the corners and the handle's front are touched that way, because a
level tool at the bottom corners puts the F/T sensor's mount 2 mm from the table.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .robot.kinematics import fk

TIP_M = 0.262                          # flange to the closed fingertips' end: CAD 255 mm + 7 mm soft grip
GRIP_HALF_M = 0.0275 / 2               # the closed soft grips are 27.5 mm from top face to bottom face
TOP, MIDDLE, BOTTOM = -GRIP_HALF_M, 0.0, GRIP_HALF_M
HANDLE_R = 0.014                       # printer_door.py HANDLE_R
HANDLE_HALF_H = 0.025                  # half of printer_door.py HANDLE_H (0.050)
MAX_DOOR_RESIDUAL_MM = 10.0
MAX_TILT_DEG = 5.0
POINTED_DOWN = (-60.0, -10.0)
LEVEL = (-MAX_TILT_DEG, MAX_TILT_DEG)
DOOR_LABELS = ('door_top_hinge', 'door_top_handle', 'door_bottom_handle', 'door_bottom_hinge')


@dataclass(frozen=True)
class Touch:
    label: str
    target: str
    how: str
    local: tuple[float, float, float]
    side_m: float
    axes: str
    pitch_deg: tuple[float, float]


def touch_model(rt) -> tuple[Touch, ...]:
    x_glass_front = rt.GLASS_PROUD + rt.GLASS[0]
    y_edge = rt.GLASS[1] / 2
    z_bottom, z_top = rt.GLASS_Z0, rt.GLASS_Z0 + rt.GLASS[2]
    hx, hy, hz = (float(v) for v in rt.HANDLE_LOCAL)

    def corner(label, edge, way, side, y, z):
        return Touch(label, f'the {edge} corner of the door glass on the {side} side',
                     f'the fingertips\' top edge on the glass, slid {way} until it is just at the glass\'s {edge} '
                     f'edge, with its middle on the glass\'s {side.split()[0]}-side edge',
                     (x_glass_front, y, z), TOP, 'xyz', POINTED_DOWN)
    return (
        corner('door_top_hinge', 'top', 'up', 'hinge (left)', -y_edge, z_top),
        corner('door_top_handle', 'top', 'up', 'handle (right)', y_edge, z_top),
        corner('door_bottom_handle', 'bottom', 'down', 'handle (right)', y_edge, z_bottom),
        corner('door_bottom_hinge', 'bottom', 'down', 'hinge (left)', -y_edge, z_bottom),
        Touch('handle_front', 'the front of the cyan handle',
              'the fingertips\' top edge against it, halfway up the handle, with its middle on the handle\'s '
              'middle', (hx + HANDLE_R, hy, hz), TOP, 'xy', POINTED_DOWN),
        Touch('handle_top', 'the top end of the cyan handle',
              'the underside of the fingertips flat on it, the tool level',
              (hx, hy, hz + HANDLE_HALF_H), BOTTOM, 'z', LEVEL),
    )


def spot_points(qs: list[np.ndarray], side_m: float, tip_m: float) -> np.ndarray:
    spot = np.array([0.0, side_m, tip_m, 1.0])
    return np.array([(fk(q) @ spot)[:3] for q in qs]).reshape(-1, 3)


def tool_angles(q: np.ndarray) -> tuple[float, float, float]:
    """(pitch, roll, heading) in degrees: pitch is the fingertips' direction above level, roll the
    camera side's turn from straight up about the tool axis, heading the tool axis's direction in
    the base xy plane."""
    T = fk(q)
    axis, camera_side = T[:3, 2], -T[:3, 1]
    up = np.array([0.0, 0.0, 1.0]) - axis[2] * axis
    up /= np.linalg.norm(up)
    roll = math.atan2(float(np.cross(up, camera_side) @ axis), float(up @ camera_side))
    return (math.degrees(math.asin(float(np.clip(axis[2], -1, 1)))), math.degrees(roll),
            math.degrees(math.atan2(axis[1], axis[0])))


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


@dataclass(frozen=True)
class PrinterFit:
    x: float
    y: float
    z: float
    yaw: float
    residual_mm: dict[str, float]
    handle_offset_printer_mm: np.ndarray
    origin_xy_from_handle: tuple[float, float]

    @property
    def yaw_deg(self) -> float:
        return math.degrees(self.yaw) % 360.0

    def turn_deg(self, heading_deg: float) -> float:
        """How far a tool heading is from pointing straight into the door."""
        return wrap_deg(heading_deg - self.yaw_deg - 180.0)


def _rot(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def _rigid_2d(model_xy: np.ndarray, measured_xy: np.ndarray) -> tuple[float, np.ndarray]:
    mc, pc = model_xy - model_xy.mean(axis=0), measured_xy - measured_xy.mean(axis=0)
    yaw = math.atan2(float((mc[:, 0] * pc[:, 1] - mc[:, 1] * pc[:, 0]).sum()), float((mc * pc).sum()))
    return yaw, measured_xy.mean(axis=0) - _rot(yaw) @ model_xy.mean(axis=0)


def fit(points_by_label: dict[str, np.ndarray], touches: tuple[Touch, ...]) -> PrinterFit:
    measured = {t.label: np.asarray(points_by_label[t.label], dtype=float).reshape(-1, 3).mean(axis=0)
                for t in touches}
    model = {t.label: np.asarray(t.local, dtype=float) for t in touches}
    m = np.array([model[k] for k in DOOR_LABELS])
    p = np.array([measured[k] for k in DOOR_LABELS])
    yaw, xy = _rigid_2d(m[:, :2], p[:, :2])
    R = _rot(yaw)
    z = float((p[:, 2] - m[:, 2]).mean())
    miss = {k: np.r_[R.T @ (measured[k][:2] - xy), measured[k][2] - z] - model[k] for k in model}
    residual = {t.label: float(np.linalg.norm(miss[t.label][['xyz'.index(a) for a in t.axes]])) * 1000
                for t in touches}
    offset = np.r_[miss['handle_front'][:2], miss['handle_top'][2]]
    anchored = measured['handle_front'][:2] - R @ model['handle_front'][:2]
    return PrinterFit(float(xy[0]), float(xy[1]), z, yaw, residual, offset * 1000,
                      (float(anchored[0]), float(anchored[1])))


def angle_problems(touches_q: list[tuple[str, np.ndarray]], touches: tuple[Touch, ...],
                   result: PrinterFit) -> list[str]:
    """The touches not held the way the fit assumes, so a different part of the fingertips touched."""
    by = {t.label: t for t in touches}
    out = []
    for label, q in touches_q:
        pitch, roll, heading = tool_angles(q)
        lo, hi = by[label].pitch_deg
        if not lo <= pitch <= hi:
            out.append(f'{label}: pitch {pitch:+.0f} deg, outside {lo:.0f} to {hi:.0f}')
        if abs(roll) > MAX_TILT_DEG:
            out.append(f'{label}: roll {roll:+.0f} deg, so the camera was not on top')
        if 'x' in by[label].axes and abs(result.turn_deg(heading)) > MAX_TILT_DEG:
            out.append(f'{label}: turned {result.turn_deg(heading):+.0f} deg from square to the door')
    return out


def locate(touches_q: list[tuple[str, np.ndarray]], touches: tuple[Touch, ...], tip_m: float) -> PrinterFit:
    by_label: dict[str, list[np.ndarray]] = {}
    for label, q in touches_q:
        by_label.setdefault(label, []).append(q)
    return fit({t.label: spot_points(by_label[t.label], t.side_m, tip_m) for t in touches}, touches)


def printer_line(x: float, y: float, yaw_deg: float) -> str:
    return f'printer: {{x: {x:.4f}, y: {y:.4f}, yaw_deg: {yaw_deg:.2f}}}'


def save_record(directory: Path, touches_q: list[tuple[str, np.ndarray]], tip: dict,
                touches: tuple[Touch, ...], result: PrinterFit) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{time.strftime("%Y%m%d-%H%M%S")}.json'
    doc = {
        'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'tip': tip,
        'touches': [{'label': label, 'q_rad': [float(v) for v in q]} for label, q in touches_q],
        'model': {t.label: {'local': list(t.local), 'side_m': t.side_m, 'axes': t.axes,
                            'pitch_deg': list(t.pitch_deg)} for t in touches},
        'fit': {'x': result.x, 'y': result.y, 'z': result.z, 'yaw_deg': result.yaw_deg,
                'residual_mm': result.residual_mm, 'handle_offset_printer_mm': result.handle_offset_printer_mm.tolist()},
    }
    path.write_text(json.dumps(doc, indent=2) + '\n')
    return path


def load_record(path: Path) -> tuple[list[tuple[str, np.ndarray]], dict]:
    doc = json.loads(Path(path).read_text())
    touches_q = [(t['label'], np.asarray(t['q_rad'], dtype=float)) for t in doc['touches']]
    if not touches_q or any(len(q) != 6 for _, q in touches_q):
        raise ValueError(f'{path}: no touches with six q_rad values')
    return touches_q, doc['tip']
