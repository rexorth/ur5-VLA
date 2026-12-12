"""Find the printer's pose from AprilTags stuck on its case, instead of touching it every session.

`printer_pose` measures the printer frame by touch (origin on the table under the middle of the
front, +x out of the front, +y toward the handle, yaw = the direction of +x in base). That takes
minutes and the arm in freedrive. A tag fixed to the printer's case moves with the printer, so
once the tag's pose IN THE PRINTER FRAME is known, any later view of it gives the printer frame:

    register (once, printer pose known):   T_printer_tag = inv(T_base_printer) @ T_base_tag
    locate   (each run):                   T_base_printer = T_base_tag @ inv(T_printer_tag)

with T_base_tag = fk(q) @ T_flange_cam @ T_cam_tag, the wrist camera's hand-eye chain
(perception/handeye.py).

WHERE THE TAGS GO IS NOT ASSUMED. Each tag id is registered on its own, with its own full 6-DOF
T_printer_tag, so tags may sit on different faces of the case, at any angle, and need no measured
spacing between them. The cost is that a tag is a small planar target: its out-of-plane rotation
is poorly conditioned from one view (the planar-pose ambiguity tags.py describes). What helps is
more tags, a larger tag, closer, and views from different angles (`--views`); locate averages every
tag in every frame of every view.

TAG SIZE is the black square's edge, as in tags.py. A wrong size scales the camera-to-tag distance
and shifts the printer by that same fraction of the stand-off: it looks like a plausible pose.
Register and locate must use the same size, so the registration stores it and locate reads it.

TWO CHECKS that a located pose is real. The printer stands on the table, so its frame should be
level (tilt ~ 0) and at the table's height; a tag solved with a flipped rotation (the planar
ambiguity) or a tag that was bumped or peeled off and stuck back shows up as tilt or a z offset
long before it shows as a wrong x or y. And the spread of the estimates across frames and tags is
the repeatability, in millimetres.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .perception.handeye import HandEye, invert, transform
from .perception.tags import TAG_SIZE_M, TagError, TagLayout, detect, solve_pose
from .types import CameraIntrinsics

REGISTRATION_FILE = 'printer_tag/registration.json'     # under logging.root, never under configs/
MAX_TILT_DEG = 2.0              # a printer frame tilted more than this is a bad detection or a bumped tag
MAX_Z_OFFSET_MM = 10.0          # ... and so is one this far off the table height it was registered at
MAX_SPREAD_MM = 5.0             # RMS spread of the estimates across frames/tags worse than this: poor fit
MAX_SPREAD_DEG = 1.5            # the same for yaw
MAX_REPROJ_PX = 2.0


@dataclass(frozen=True)
class Observation:
    """One tag seen in one frame: where the arm was and where the camera saw the tag."""
    q: np.ndarray               # (6,) joints, rad, read with the frame
    tag_id: int
    T_cam_tag: np.ndarray       # (4, 4) tag in the camera frame
    reproj_px: float


def observe(rgb: np.ndarray, q: np.ndarray, intr: CameraIntrinsics, tag_size_m: float = TAG_SIZE_M,
            tag_ids: set[int] | None = None) -> list[Observation]:
    """Every tag (of `tag_ids`, or all of them) in one frame, each solved alone as its own target."""
    out = []
    for tag_id, corners in detect(rgb).items():
        if tag_ids is not None and tag_id not in tag_ids:
            continue
        pose = solve_pose({tag_id: corners}, TagLayout({tag_id: (0.0, 0.0)}, tag_size_m), intr,
                          max_reproj_px=MAX_REPROJ_PX)
        if pose is not None:
            out.append(Observation(np.asarray(q, dtype=float), tag_id, transform(pose.R, pose.t), pose.reproj_px))
    return out


def T_base_tag(obs: Observation, handeye: HandEye) -> np.ndarray:
    return handeye.base_from_camera(obs.q) @ obs.T_cam_tag


def pose_matrix(x: float, y: float, z: float, yaw: float) -> np.ndarray:
    """T_base_printer from the printer's origin and yaw [rad]: level, since the printer stands on the table."""
    c, s = math.cos(yaw), math.sin(yaw)
    return transform(np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), [x, y, z])


def mean_rotation(Rs: list[np.ndarray]) -> np.ndarray:
    """The rotation closest (chordal L2) to all of Rs: SVD of their sum, with det fixed to +1."""
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    return U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt


def mean_transform(Ts: list[np.ndarray]) -> np.ndarray:
    return transform(mean_rotation([T[:3, :3] for T in Ts]), np.mean([T[:3, 3] for T in Ts], axis=0))


def _angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip((np.trace(Ra.T @ Rb) - 1.0) / 2.0, -1.0, 1.0))))


def yaw_of(T: np.ndarray) -> float:
    """The direction of the frame's +x in the base xy plane, rad."""
    return math.atan2(T[1, 0], T[0, 0])


def tilt_deg(T: np.ndarray) -> float:
    """How far the frame's +z is from the base's +z."""
    return math.degrees(math.acos(float(np.clip(T[2, 2], -1.0, 1.0))))


@dataclass(frozen=True)
class Registration:
    """Where each tag is in the printer frame, plus what the registration was made from."""
    T_printer_tag: dict[int, np.ndarray]
    tag_size_m: float
    table_z_m: float                    # the printer frame's z in base at registration
    printer: tuple[float, float, float]     # x, y, yaw_deg the registration assumed
    spread_mm: float                    # RMS spread of the views' estimates of T_printer_tag, translation
    spread_deg: float                   # ... and rotation
    frames: int
    registered_at: str = ''

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            'registered_at': self.registered_at or time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'tag_size_m': self.tag_size_m,
            'table_z_m': self.table_z_m,
            'printer': {'x': self.printer[0], 'y': self.printer[1], 'yaw_deg': self.printer[2]},
            'views': {'frames': self.frames, 'spread_mm': round(self.spread_mm, 3),
                      'spread_deg': round(self.spread_deg, 4)},
            'T_printer_tag': {str(i): T.tolist() for i, T in sorted(self.T_printer_tag.items())},
        }
        path.write_text(json.dumps(doc, indent=2) + '\n')
        return path

    @classmethod
    def load(cls, path: str | Path) -> Registration:
        try:
            doc = json.loads(Path(path).read_text())
            tags = {int(i): np.asarray(T, dtype=float) for i, T in doc['T_printer_tag'].items()}
            if not tags or any(T.shape != (4, 4) for T in tags.values()):
                raise ValueError('no 4x4 tag transforms')
            p = doc['printer']
            return cls(tags, float(doc['tag_size_m']), float(doc['table_z_m']),
                       (float(p['x']), float(p['y']), float(p['yaw_deg'])),
                       float(doc['views']['spread_mm']), float(doc['views']['spread_deg']),
                       int(doc['views']['frames']), str(doc.get('registered_at', '')))
        except (OSError, KeyError, ValueError, TypeError) as exc:
            raise TagError(f'{path}: not a usable tag registration ({exc}); '
                           f'make one with: ur5vla tag-printer register') from exc


def register(observations: list[Observation], handeye: HandEye, T_base_printer: np.ndarray,
             tag_size_m: float) -> Registration:
    """T_printer_tag for every tag seen, from the printer's known pose. Needs the printer to be
    where T_base_printer says, and not to move while the views are taken."""
    if not observations:
        raise TagError('no tag seen in any frame, so nothing to register')
    T_pb = invert(T_base_printer)
    by_tag: dict[int, list[np.ndarray]] = {}
    for obs in observations:
        by_tag.setdefault(obs.tag_id, []).append(T_pb @ T_base_tag(obs, handeye))
    result = {i: mean_transform(Ts) for i, Ts in by_tag.items()}
    d_mm = [np.linalg.norm(T[:3, 3] - result[i][:3, 3]) * 1000 for i, Ts in by_tag.items() for T in Ts]
    d_deg = [_angle_deg(T[:3, :3], result[i][:3, :3]) for i, Ts in by_tag.items() for T in Ts]
    p = T_base_printer
    return Registration(result, tag_size_m, float(p[2, 3]),
                        (float(p[0, 3]), float(p[1, 3]), math.degrees(yaw_of(p)) % 360.0),
                        float(np.sqrt(np.mean(np.square(d_mm)))), float(np.sqrt(np.mean(np.square(d_deg)))),
                        len(observations))


@dataclass(frozen=True)
class Located:
    x: float
    y: float
    z: float
    yaw_deg: float
    tilt_deg: float
    z_offset_mm: float                  # z minus the table height at registration
    spread_mm: float                    # RMS spread of x, y across the estimates
    spread_deg: float                   # RMS spread of yaw
    tags: tuple[int, ...]
    estimates: int
    problems: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.problems


def locate(observations: list[Observation], handeye: HandEye, reg: Registration) -> Located:
    """The printer frame in base from every registered tag seen: one estimate per observation,
    averaged. `problems` names every check that failed; an empty list is a pose worth using."""
    usable = [o for o in observations if o.tag_id in reg.T_printer_tag]
    if not usable:
        raise TagError('no registered tag in view (registered: '
                       f'{sorted(reg.T_printer_tag)}); is the arm at the pose it registered from?')
    Ts = [T_base_tag(o, handeye) @ invert(reg.T_printer_tag[o.tag_id]) for o in usable]
    T = mean_transform(Ts)
    yaws = np.array([yaw_of(t) for t in Ts])
    yaw = yaw_of(T)
    dyaw = np.degrees((yaws - yaw + math.pi) % (2 * math.pi) - math.pi)
    d_mm = np.linalg.norm(np.array([t[:2, 3] for t in Ts]) - T[:2, 3], axis=1) * 1000
    spread_mm, spread_deg = float(np.sqrt(np.mean(d_mm ** 2))), float(np.sqrt(np.mean(dyaw ** 2)))
    tilt, z_off = tilt_deg(T), float(T[2, 3] - reg.table_z_m) * 1000
    problems = []
    if tilt > MAX_TILT_DEG:
        problems.append(f'the printer frame is tilted {tilt:.1f} deg (over {MAX_TILT_DEG:.0f}): a bad '
                        f'detection, a wrong tag size or hand-eye, or a tag that moved on the case')
    if abs(z_off) > MAX_Z_OFFSET_MM:
        problems.append(f'the printer frame is {z_off:+.0f} mm off the table height it was registered '
                        f'at (over {MAX_Z_OFFSET_MM:.0f} mm): same causes')
    if spread_mm > MAX_SPREAD_MM or spread_deg > MAX_SPREAD_DEG:
        problems.append(f'the estimates disagree: {spread_mm:.1f} mm and {spread_deg:.2f} deg RMS '
                        f'(limits {MAX_SPREAD_MM:.0f} mm, {MAX_SPREAD_DEG:.1f} deg): too few or too small '
                        f'tags, or the arm moved while capturing')
    return Located(float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), math.degrees(yaw) % 360.0, tilt, z_off,
                   spread_mm, spread_deg, tuple(sorted({o.tag_id for o in usable})), len(usable), tuple(problems))
