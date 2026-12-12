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
spacing between them.

WHY LOCATE FITS ONLY x, y AND YAW. A tag is a small planar target: seen nearly face-on, its rotation
out of its own plane barely moves its corners (the planar-pose ambiguity tags.py describes), so one
frame's solve can be a degree or two off. Inverting the chain above multiplies that rotation error
by the tag's distance from the printer origin: with the tag 0.5 m out, 1.8 deg of tag rotation put
the printer ~2 cm off. But the printer stands level on the table, so its pose has three unknowns, not
six. Locate fits only those, (x, y, yaw) at the table height it was registered at, by moving a level
printer until its registered tags' corners land on the corners detected, over every tag, frame and
view. Most of the tag's poorly seen rotation is then not a free parameter. What is left is limited by
how well the corners are found and by geometry: yaw is pinned mostly by the tag's rotation in its own
plane, which grows weaker as the camera's line of sight to a standing tag levels off, and a yaw error
still moves x and y by the tag's distance from the origin along the table.

REGISTRATION fits each tag's 6-DOF pose the same way, over every frame and view at once. From one
face-on view it inherits the same ambiguity: the error then cancels when locate looks from the same
arm pose (it sees the same picture), but not from other poses or after large moves, which is why
`--views 2-3` from different angles is the way to register.

TAG SIZE is the black square's edge, as in tags.py. A wrong size scales the camera-to-tag distance
and shifts the printer by that same fraction of the stand-off: it looks like a plausible pose.
Register and locate must use the same size, so the registration stores it and locate reads it.

CHECKS that a located pose is real:
- the corner fit: a level printer at the table height must explain the corners seen (RMS, px);
- the free estimate, each sighting's own 6-DOF solve carried to the printer and averaged: the
  printer stands on the table, so its frame should be level; a tag that was bumped or peeled off and
  stuck back shows up there as tilt;
- the tags' height: a level printer on the table holds each tag at the height it was registered at,
  and a tag's own solve gives its position (unlike its rotation) to a millimetre or so;
- the spread of independent sightings (each tag from each view, fitted alone). Frames of one view
  repeat that view's error, so their agreement says nothing about accuracy; with one tag from one
  view there is nothing independent to compare, and the output says so.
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
from .robot.ik import rotvec_to_rot
from .types import CameraIntrinsics

REGISTRATION_FILE = 'printer_tag/registration.json'     # under logging.root, never under configs/
MAX_TILT_DEG = 2.0              # a printer frame tilted more than this is a bad detection or a bumped tag
MAX_Z_OFFSET_MM = 10.0          # tags this far off the height they were registered at: printer or tag moved
MAX_SPREAD_MM = 5.0             # RMS spread of independent sightings worse than this: they disagree
MAX_SPREAD_DEG = 1.5            # the same for yaw
MAX_REPROJ_PX = 2.0             # one tag's own solve in one frame worse than this is not a detection
MAX_FIT_PX = 1.0                # corners missing a fitted pose by more than this, RMS: it does not explain them
FACE_ON_DEG = 20.0              # a tag seen within this of square on, from one view: its tilt is poorly determined


@dataclass(frozen=True)
class Observation:
    """One tag seen in one frame: where the arm was and where the camera saw the tag."""
    q: np.ndarray               # (6,) joints, rad, read with the frame
    tag_id: int
    corners: np.ndarray         # (4, 2) detected corners, px, aruco order: what the fits match
    intr: CameraIntrinsics      # the camera that saw them
    T_cam_tag: np.ndarray       # (4, 4) the tag's own 6-DOF solve in this frame
    reproj_px: float            # ... and its RMS corner error
    view: int = 0               # which arm pose (--views) the frame was taken from


def observe(rgb: np.ndarray, q: np.ndarray, intr: CameraIntrinsics, tag_size_m: float = TAG_SIZE_M,
            tag_ids: set[int] | None = None, view: int = 0) -> list[Observation]:
    """Every tag (of `tag_ids`, or all of them) in one frame, each solved alone as its own target."""
    out = []
    for tag_id, corners in detect(rgb).items():
        if tag_ids is not None and tag_id not in tag_ids:
            continue
        pose = solve_pose({tag_id: corners}, TagLayout({tag_id: (0.0, 0.0)}, tag_size_m), intr,
                          max_reproj_px=MAX_REPROJ_PX)
        if pose is not None:
            out.append(Observation(np.asarray(q, dtype=float), tag_id, corners, intr,
                                   transform(pose.R, pose.t), pose.reproj_px, view))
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


def yaw_of(T: np.ndarray) -> float:
    """The direction of the frame's +x in the base xy plane, rad."""
    return math.atan2(T[1, 0], T[0, 0])


def tilt_deg(T: np.ndarray) -> float:
    """How far the frame's +z is from the base's +z."""
    return math.degrees(math.acos(float(np.clip(T[2, 2], -1.0, 1.0))))


def view_angle_deg(T_cam_tag: np.ndarray) -> float:
    """The angle between the tag's normal and the camera's line of sight to it: 0 is square on."""
    t = T_cam_tag[:3, 3]
    return math.degrees(math.acos(float(np.clip(-T_cam_tag[:3, 2] @ t / np.linalg.norm(t), -1.0, 1.0))))


# ---- fitting poses to the detected corners ----

def _project(T_cam_tag: np.ndarray, size_m: float, intr: CameraIntrinsics) -> np.ndarray:
    """Where a tag of this size at T_cam_tag puts its 4 corners in the image, px, aruco order."""
    import cv2
    rvec, _ = cv2.Rodrigues(T_cam_tag[:3, :3])
    px, _ = cv2.projectPoints(TagLayout({0: (0.0, 0.0)}, size_m).corners_3d(0), rvec, T_cam_tag[:3, 3],
                              intr.matrix, intr.dist)
    return px.reshape(4, 2)


def _corner_errors(observations: list[Observation], T_cam_tags: list[np.ndarray], size_m: float) -> np.ndarray:
    """Predicted minus detected corners, px, all observations in one flat vector."""
    return np.concatenate([(_project(T, size_m, o.intr) - o.corners).ravel()
                           for o, T in zip(observations, T_cam_tags, strict=True)])


def _rms_px(errors: np.ndarray) -> float:
    """RMS corner error, px, as solve_pose reports it."""
    return float(np.sqrt(np.mean(np.sum(errors.reshape(-1, 2) ** 2, axis=1))))


def _least_squares(residuals, p0) -> tuple[np.ndarray, np.ndarray]:
    """Levenberg-Marquardt: the params minimising sum(residuals(p)^2), from p0, with a central-difference
    Jacobian (3 or 6 params, so that is cheap). Returns the params and the residuals there."""
    p = np.asarray(p0, dtype=float)
    r = residuals(p)
    damping, h = 1e-3, 1e-7     # h: 0.1 um and 0.1 urad, far below anything a pixel can show
    for _ in range(100):
        J = np.column_stack([(residuals(p + d) - residuals(p - d)) / (2 * h) for d in np.eye(p.size) * h])
        A, g = J.T @ J, J.T @ r
        while True:
            step = np.linalg.solve(A + damping * np.diag(np.diag(A) + 1e-12), -g)
            r_new = residuals(p + step)
            if r_new @ r_new < r @ r:
                break
            damping *= 10.0
            if damping > 1e8:
                return p, r                 # no step lowers the error: this is the minimum
        p, r, damping = p + step, r_new, max(damping / 10.0, 1e-9)
        if np.max(np.abs(step)) < 1e-10:
            break
    return p, r


@dataclass(frozen=True)
class RegisteredTag:
    """One tag's pose in the printer frame, and how well the frames it came from pin it."""
    T_printer_tag: np.ndarray       # (4, 4)
    reproj_px: float                # RMS corner error of the fit over every frame and view
    views: int
    frames: int
    view_angle_deg: float           # the most oblique it was seen (0 = square on, see view_angle_deg)

    @property
    def face_on_one_view(self) -> bool:
        """Seen from one view, nearly square on: its tilt in the printer frame is poorly determined, so
        locate is right from that same arm pose for small moves, and can be several mm off elsewhere."""
        return self.views == 1 and self.view_angle_deg < FACE_ON_DEG


@dataclass(frozen=True)
class Registration:
    """Where each tag is in the printer frame, plus what the registration was made from."""
    tags: dict[int, RegisteredTag]
    tag_size_m: float
    table_z_m: float                    # the printer frame's z in base at registration
    printer: tuple[float, float, float]     # x, y, yaw_deg the registration assumed
    registered_at: str = ''

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            'registered_at': self.registered_at or time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'tag_size_m': self.tag_size_m,
            'table_z_m': self.table_z_m,
            'printer': {'x': self.printer[0], 'y': self.printer[1], 'yaw_deg': self.printer[2]},
            'tags': {str(i): {'T_printer_tag': t.T_printer_tag.tolist(), 'reproj_px': round(t.reproj_px, 4),
                              'views': t.views, 'frames': t.frames,
                              'view_angle_deg': round(t.view_angle_deg, 2)}
                     for i, t in sorted(self.tags.items())},
        }
        path.write_text(json.dumps(doc, indent=2) + '\n')
        return path

    @classmethod
    def load(cls, path: str | Path) -> Registration:
        try:
            doc = json.loads(Path(path).read_text())
            tags = {int(i): RegisteredTag(np.asarray(t['T_printer_tag'], dtype=float), float(t['reproj_px']),
                                          int(t['views']), int(t['frames']), float(t['view_angle_deg']))
                    for i, t in doc['tags'].items()}
            if not tags or any(t.T_printer_tag.shape != (4, 4) for t in tags.values()):
                raise ValueError('no 4x4 tag transforms')
            p = doc['printer']
            return cls(tags, float(doc['tag_size_m']), float(doc['table_z_m']),
                       (float(p['x']), float(p['y']), float(p['yaw_deg'])), str(doc.get('registered_at', '')))
        except (OSError, KeyError, ValueError, TypeError) as exc:
            raise TagError(f'{path}: not a usable tag registration ({exc}); '
                           f'make one with: ur5vla tag-printer register') from exc


def _fit_tag(observations: list[Observation], T_cam_printer: list[np.ndarray], size_m: float,
             start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The T_printer_tag whose corners best match every observation, from `start`; and the errors."""
    def pose(p):        # p: rotation vector and translation, relative to start
        return transform(start[:3, :3] @ rotvec_to_rot(p[:3]), start[:3, 3] + p[3:])

    p, errors = _least_squares(
        lambda p: _corner_errors(observations, [T @ pose(p) for T in T_cam_printer], size_m), np.zeros(6))
    return pose(p), errors


def register(observations: list[Observation], handeye: HandEye, T_base_printer: np.ndarray,
             tag_size_m: float) -> Registration:
    """T_printer_tag for every tag seen, from the printer's known pose: for each tag, the 6-DOF pose
    whose corners reproject best onto every frame of every view, starting from the average of the
    frames' own solves. Needs the printer to be where T_base_printer says, and not to move while the
    views are taken."""
    if not observations:
        raise TagError('no tag seen in any frame, so nothing to register')
    T_pb = invert(T_base_printer)
    by_tag: dict[int, list[Observation]] = {}
    for obs in observations:
        by_tag.setdefault(obs.tag_id, []).append(obs)
    tags = {}
    for i, obs in sorted(by_tag.items()):
        T_cam_printer = [invert(handeye.base_from_camera(o.q)) @ T_base_printer for o in obs]
        T, errors = _fit_tag(obs, T_cam_printer, tag_size_m,
                             mean_transform([T_pb @ T_base_tag(o, handeye) for o in obs]))
        tags[i] = RegisteredTag(T, _rms_px(errors), len({o.view for o in obs}), len(obs),
                                max(view_angle_deg(T_cp @ T) for T_cp in T_cam_printer))
    p = T_base_printer
    return Registration(tags, tag_size_m, float(p[2, 3]),
                        (float(p[0, 3]), float(p[1, 3]), math.degrees(yaw_of(p)) % 360.0))


@dataclass(frozen=True)
class Located:
    """The printer's pose from the tags, and the checks on it."""
    x: float                            # the level fit: x, y and yaw at the registered table height
    y: float
    yaw_deg: float
    reproj_px: float                    # RMS corner error of that fit
    tilt_deg: float                     # the free 6-DOF estimate's tilt
    z_offset_mm: float                  # the tags' height minus where a level printer on the table holds them
    spread_mm: float | None             # RMS spread, x and y, of the independent sightings' own fits
    spread_deg: float | None            # ... and of their yaw. None with one sighting: nothing to compare
    sightings: int                      # independent sightings: each tag from each view
    tags: tuple[int, ...]
    problems: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.problems


def _level_fit(observations: list[Observation], T_cam_base: list[np.ndarray], reg: Registration,
               start) -> tuple[np.ndarray, np.ndarray]:
    """(x, y, yaw) of a level printer at the registered table height whose registered tags best match
    the corners seen, from `start`; and the corner errors there."""
    def errors(p):
        T_base_printer = pose_matrix(p[0], p[1], reg.table_z_m, p[2])
        return _corner_errors(observations, [T_cb @ T_base_printer @ reg.tags[o.tag_id].T_printer_tag
                                             for o, T_cb in zip(observations, T_cam_base, strict=True)],
                              reg.tag_size_m)
    return _least_squares(errors, start)


def locate(observations: list[Observation], handeye: HandEye, reg: Registration) -> Located:
    """The printer frame in base from every registered tag seen: the level fit to all their corners.
    `problems` names every check that failed; an empty list is a pose worth using."""
    usable = [o for o in observations if o.tag_id in reg.tags]
    if not usable:
        raise TagError('no registered tag in view (registered: '
                       f'{sorted(reg.tags)}); is the arm at the pose it registered from?')
    # The free estimate: each sighting's own 6-DOF solve carried to the printer, averaged. Its x, y and
    # yaw carry the tag's rotation error times the lever to the printer origin, so it only starts the
    # fit; its tilt and height are what the level fit cannot show.
    free = mean_transform([T_base_tag(o, handeye) @ invert(reg.tags[o.tag_id].T_printer_tag) for o in usable])
    T_cam_base = [invert(handeye.base_from_camera(o.q)) for o in usable]
    p, errors = _level_fit(usable, T_cam_base, reg, [free[0, 3], free[1, 3], yaw_of(free)])
    reproj = _rms_px(errors)
    # Independent sightings, each fitted alone: one tag from one view. Frames of one view are not
    # independent: they repeat that view's error, so they would agree however wrong the pose is.
    sightings: dict[tuple[int, int], list[int]] = {}
    for k, o in enumerate(usable):
        sightings.setdefault((o.view, o.tag_id), []).append(k)
    spread_mm = spread_deg = None
    if len(sightings) > 1:
        d = np.array([_level_fit([usable[k] for k in ks], [T_cam_base[k] for k in ks], reg, p)[0] - p
                      for ks in sightings.values()])
        spread_mm = float(np.sqrt(np.mean(np.sum(d[:, :2] ** 2, axis=1)))) * 1000
        spread_deg = float(np.sqrt(np.mean(np.degrees((d[:, 2] + math.pi) % (2 * math.pi) - math.pi) ** 2)))
    # Height is checked at the tags, where each solve's position is good to a millimetre or so, not at
    # the free estimate's origin, which carries the tag's rotation error times its height above it: a
    # face-on tag 0.48 m up put the origin 16 mm low with the printer exactly on the table. A level
    # printer on the table holds each tag at the table height plus its height in the printer frame.
    z_off = 1000 * float(np.mean([T_base_tag(o, handeye)[2, 3] - reg.table_z_m
                                  - reg.tags[o.tag_id].T_printer_tag[2, 3] for o in usable]))
    tilt = tilt_deg(free)
    problems = []
    if reproj > MAX_FIT_PX:
        problems.append(f'a level printer at the registered table height does not fit the corners seen '
                        f'({reproj:.2f} px RMS, over {MAX_FIT_PX:.1f}): the printer is not standing level '
                        f'where it was registered, a tag moved on the case, or the hand-eye is wrong')
    if tilt > MAX_TILT_DEG:
        problems.append(f'the printer frame from the tags solved freely is tilted {tilt:.1f} deg (over '
                        f'{MAX_TILT_DEG:.0f}): a tag that moved on the case, a wrong tag size or hand-eye, '
                        f'or a bad detection')
    if abs(z_off) > MAX_Z_OFFSET_MM:
        problems.append(f'the tags are {z_off:+.0f} mm off the height they were registered at (over '
                        f'{MAX_Z_OFFSET_MM:.0f} mm): the printer is not on the table, a tag moved on the case, '
                        f'or the tag size or hand-eye is wrong')
    if spread_mm is not None and (spread_mm > MAX_SPREAD_MM or spread_deg > MAX_SPREAD_DEG):
        problems.append(f'the independent sightings disagree: {spread_mm:.1f} mm and {spread_deg:.2f} deg RMS '
                        f'(limits {MAX_SPREAD_MM:.0f} mm, {MAX_SPREAD_DEG:.1f} deg): a tag moved on the case, '
                        f'or the printer or arm moved between views')
    return Located(float(p[0]), float(p[1]), math.degrees(p[2]) % 360.0, reproj, tilt, z_off,
                   spread_mm, spread_deg, len(sightings), tuple(sorted({o.tag_id for o in usable})),
                   tuple(problems))
