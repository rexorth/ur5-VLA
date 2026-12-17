"""Where the cell's fixed base camera sits, found by moving an AprilTag around in front of it.

Eye-to-hand: the OAK is bolted to the cell, so its pose in the robot base frame is one fixed
transform. The tag target is bolted to the gripper instead, so ITS pose on the flange is a second
unknown. Every view gives one equation tying the two together:

    T_base_cam @ T_cam_tag(i) = fk(q_i) @ T_flange_tag          q_i the joints, T_cam_tag(i) the
                                                                 tag as the camera saw it

Two views i, j eliminate T_base_cam:

    (G_j^-1 G_i) X = X (C_j^-1 C_i)        G = fk(q), C = T_cam_tag, X = T_flange_tag

which is the same A X = X B problem as the wrist's hand-eye solve, with the arm's motion inverted, so
handeye.solve_axxb does it. T_base_cam then follows from any one view, averaged over all of them.
That closed-form answer is then polished against the tag corners' pixels (`_refine`): a single tag
1.5 m away gives a tilt-noisy PnP pose, which the AX = XB solve over-trusts (in simulation with 0.3 px
corner noise it left the camera ~35 mm out; the polish brings that to ~9 mm).

The flange (`fk`), NOT the pendant's TCP, is the arm-side frame, for the reason handeye.py's module
docstring gives.

HOW GOOD IS IT? The tag does not move on the flange, so every view must give the same X.
`solve` reports the spread of X across the views (mm, deg) and, independently, how far the solved
chain puts each tag corner from where the camera saw it (px). The gates are looser than the wrist's:
this camera is ~1.5 m from the tag, where one pixel is ~3 mm, and what it must achieve is a handle
ray within ~2 cm of the handle's circle, not a 60 mm cube grasp.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..robot.ik import rot_to_rotvec
from ..robot.kinematics import fk
from ..types import CameraIntrinsics
from .handeye import (MIN_PAIR_ROT_DEG, MIN_SAMPLES, CalibrationError, FixedCamera, Residuals, apply,
                      invert, solve_axxb, transform)
from .tags import TagLayout, TagPose

MIN_VIEWS = MIN_SAMPLES
GOOD_SPREAD_MM = 5.0            # tag-on-flange spread at or under this: fuse the camera
WARN_SPREAD_MM = 12.0           # over this: the file is not written as the calibration
MAX_REPROJ_PX = 3.0             # worst tag-corner reprojection error the solved chain may leave
# The relative rotations must turn about at least two different axes: about one axis alone, the
# translation along it is unobservable. The ratio is the second to the first singular value of the
# stack of rotation vectors.
MIN_AXIS_RATIO = 0.15


@dataclass(frozen=True)
class Capture:
    """One view: where the arm was, and what the camera saw of the tag."""
    q: np.ndarray                           # (6,) joints, rad
    pose: TagPose                           # the tag target in the camera frame
    corners: dict[int, np.ndarray]          # tag id -> (4, 2) detected corner pixels
    image: str = ''                         # where its picture was saved, '' if it was not


@dataclass(frozen=True)
class BaseCamFit:
    T_base_cam: np.ndarray
    T_flange_tag: np.ndarray
    residuals: Residuals                    # reproj_px: the worst per-view RMS
    view_spread_mm: list[float]             # each view's X distance from the mean X
    view_reproj_px: list[float]             # each view's RMS tag-corner reprojection error

    @property
    def ok(self) -> bool:
        return self.residuals.trans_rms_mm <= WARN_SPREAD_MM and self.residuals.reproj_px <= MAX_REPROJ_PX

    def verdict(self) -> str:
        r = self.residuals
        if not self.ok:
            return 'TOO LOOSE to fuse with'
        return 'good' if r.trans_rms_mm <= GOOD_SPREAD_MM and r.reproj_px <= MAX_REPROJ_PX else 'usable but loose'

    def summary(self) -> str:
        r = self.residuals
        return (f'{r.n} views: tag-on-flange spread {r.trans_rms_mm:.1f} mm RMS ({r.trans_max_mm:.1f} mm '
                f'worst), rotation {r.rot_rms_deg:.2f} deg RMS, tag corners reproject within '
                f'{r.reproj_px:.2f} px -- {self.verdict()}')

    def fixed_camera(self, camera: str, note: str = '') -> FixedCamera:
        return FixedCamera(self.T_base_cam, camera, True, self.residuals,
                           time.strftime('%Y-%m-%dT%H:%M:%S%z'), note)


def _mean_transform(Ts: list[np.ndarray]) -> np.ndarray:
    """The mean of rigid transforms: mean translation, and the rotation nearest the summed rotations."""
    U, _, Vt = np.linalg.svd(sum(T[:3, :3] for T in Ts))
    R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return transform(R, np.mean([T[:3, 3] for T in Ts], axis=0))


def _spread(Ts: list[np.ndarray], mean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each transform's distance (mm) and angle (deg) from `mean`."""
    d = np.array([np.linalg.norm(T[:3, 3] - mean[:3, 3]) for T in Ts]) * 1000.0
    a = np.rad2deg([np.linalg.norm(rot_to_rotvec(mean[:3, :3].T @ T[:3, :3])) for T in Ts])
    return d, a


def _pixels(c: Capture, T_bc: np.ndarray, X: np.ndarray, layout: TagLayout,
            intr: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray]:
    """(where the solved chain puts the tag's corners, where they were detected), both (N, 2) px."""
    import cv2
    T_cam_tag = invert(T_bc) @ fk(c.q) @ X
    ids = sorted(set(c.corners) & set(layout.centres))
    obj = np.concatenate([layout.corners_3d(i) for i in ids])
    img = np.concatenate([c.corners[i] for i in ids]).astype(float)
    rvec, _ = cv2.Rodrigues(T_cam_tag[:3, :3])
    proj, _ = cv2.projectPoints(obj, rvec, T_cam_tag[:3, 3], intr.matrix, intr.dist)
    return proj.reshape(-1, 2), img


def _refine(captures: list[Capture], layout: TagLayout, intr: CameraIntrinsics, T_bc: np.ndarray,
            X: np.ndarray, iterations: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Polish (T_base_cam, T_flange_tag) by Levenberg-Marquardt on the tag corners' reprojection.

    The AX = XB solve weights every view's PnP pose equally, but a pose is far noisier along the
    camera's axis and in tilt than across it (a 130 mm tag 1.5 m away is ~45 px wide, so its tilt
    is known to a few degrees at best). Minimising the corners' pixel error is the maximum-likelihood
    fit and does not suffer that: it starts from the closed-form answer and moves it only as far as
    the pixels justify. 12 unknowns, finite-difference Jacobian: a few ms.
    """
    import cv2

    def residual(p: np.ndarray) -> np.ndarray:
        dT = [transform(cv2.Rodrigues(p[k:k + 3])[0], p[k + 3:k + 6]) for k in (0, 6)]
        Tb, Tx = T_bc @ dT[0], X @ dT[1]
        return np.concatenate([(a - b).ravel() for a, b in
                               (_pixels(c, Tb, Tx, layout, intr) for c in captures)])

    p, lam = np.zeros(12), 1e-3
    r = residual(p)
    for _ in range(iterations):
        J = np.empty((len(r), 12))
        for k in range(12):
            step = np.zeros(12)
            step[k] = 1e-6
            J[:, k] = (residual(p + step) - r) / 1e-6
        H, g = J.T @ J, J.T @ r
        for _ in range(8):
            trial = p - np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g)
            r_trial = residual(trial)
            if r_trial @ r_trial < r @ r:
                p, r, lam = trial, r_trial, lam * 0.3
                break
            lam *= 10
        else:
            break
    dT = [transform(cv2.Rodrigues(p[k:k + 3])[0], p[k + 3:k + 6]) for k in (0, 6)]
    return T_bc @ dT[0], X @ dT[1]


def reprojection_px(c: Capture, T_base_cam: np.ndarray, T_flange_tag: np.ndarray, layout: TagLayout,
                    intr: CameraIntrinsics) -> float:
    """RMS pixel distance between the tag's detected corners and where the solved chain puts them:
    the corners go through X, the arm and the camera pose, so a wrong T_base_cam or T_flange_tag
    shows here and not just as a self-consistent spread."""
    proj, img = _pixels(c, T_base_cam, T_flange_tag, layout, intr)
    return float(np.sqrt(np.mean(np.sum((proj - img) ** 2, axis=1))))


def solve(captures: list[Capture], layout: TagLayout, intr: CameraIntrinsics,
          min_pair_rot_deg: float = MIN_PAIR_ROT_DEG) -> BaseCamFit:
    """T_base_cam and T_flange_tag from views of a tag held on the gripper. Raises CalibrationError
    when the views cannot determine them (too few, too little rotation, or all about one axis)."""
    if len(captures) < MIN_VIEWS:
        raise CalibrationError(f'need at least {MIN_VIEWS} views, got {len(captures)}')
    G = [fk(np.asarray(c.q, dtype=float)) for c in captures]
    C = [transform(c.pose.R, c.pose.t) for c in captures]
    A, B = [], []
    floor = np.deg2rad(min_pair_rot_deg)
    for i in range(len(captures)):
        for j in range(i + 1, len(captures)):
            a = invert(G[j]) @ G[i]
            if np.linalg.norm(rot_to_rotvec(a[:3, :3])) < floor:
                continue
            A.append(a)
            B.append(invert(C[j]) @ C[i])
    if len(A) < 3:
        raise CalibrationError(
            f'the {len(captures)} views are at nearly the same wrist orientation (fewer than 3 pairs '
            f'turned it {min_pair_rot_deg:.0f} deg or more), so the tag\'s place on the gripper cannot be '
            f'told from the camera\'s. Turn the wrist between views, about different axes.')
    axes = np.linalg.svd(np.stack([rot_to_rotvec(a[:3, :3]) for a in A], axis=1), compute_uv=False)
    if axes[1] < MIN_AXIS_RATIO * axes[0]:
        raise CalibrationError(
            'every wrist turn between the views was about nearly the same axis, so the position part '
            'of the solve is unobservable. Turn the wrist about at least two different axes (e.g. '
            'wrist 1 and wrist 3, and tilt the tool).')
    R_X, t_X = solve_axxb(A, B)
    X = transform(R_X, t_X)
    T_bc = _mean_transform([g @ X @ invert(c) for g, c in zip(G, C, strict=True)])
    T_bc, X = _refine(captures, layout, intr, T_bc, X)
    # The tag does not move on the flange: each view's X implied by the solved camera must agree.
    Xi = [invert(g) @ T_bc @ c for g, c in zip(G, C, strict=True)]
    X_mean = _mean_transform(Xi)
    d_mm, a_deg = _spread(Xi, X_mean)
    reproj = [reprojection_px(c, T_bc, X_mean, layout, intr) for c in captures]
    res = Residuals(len(captures), float(np.sqrt(np.mean(d_mm ** 2))), float(d_mm.max()),
                    float(np.sqrt(np.mean(a_deg ** 2))), float(max(reproj)))
    return BaseCamFit(T_bc, X_mean, res, d_mm.tolist(), reproj)


# ---- the record: every capture, so the solve can be redone offline ----

def save_record(directory: Path, captures: list[Capture], layout: TagLayout, intr: CameraIntrinsics,
                camera: str, fit: BaseCamFit | None, handle_image: str = '') -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{time.strftime("%Y%m%d-%H%M%S")}.json'
    doc = {
        'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'camera': camera,
        'intrinsics': {'fx': intr.fx, 'fy': intr.fy, 'cx': intr.cx, 'cy': intr.cy,
                       'width': intr.width, 'height': intr.height, 'coeffs': list(intr.coeffs)},
        'layout': {'tag_size_m': layout.tag_size_m,
                   'centres': {str(i): list(c) for i, c in layout.centres.items()}},
        'handle_image': handle_image,
        'captures': [{'q_rad': [float(v) for v in c.q], 'R': np.asarray(c.pose.R).tolist(),
                      't': [float(v) for v in c.pose.t], 'tag_ids': list(c.pose.tag_ids),
                      'reproj_px': c.pose.reproj_px, 'image': c.image,
                      'corners': {str(i): np.asarray(px).tolist() for i, px in c.corners.items()}}
                     for c in captures],
    }
    if fit is not None:
        doc['fit'] = {'T_base_cam': fit.T_base_cam.tolist(), 'T_flange_tag': fit.T_flange_tag.tolist(),
                      'spread_mm': fit.residuals.trans_rms_mm, 'reproj_px': fit.residuals.reproj_px}
    path.write_text(json.dumps(doc, indent=2) + '\n')
    return path


def load_record(path: str | Path) -> tuple[list[Capture], TagLayout, CameraIntrinsics, str, str]:
    """(captures, layout, intrinsics, camera name, handle image path) from save_record's file."""
    doc = json.loads(Path(path).read_text())
    i = doc['intrinsics']
    intr = CameraIntrinsics(i['fx'], i['fy'], i['cx'], i['cy'], i['width'], i['height'], tuple(i['coeffs']))
    lay = doc['layout']
    layout = TagLayout({int(k): (v[0], v[1]) for k, v in lay['centres'].items()}, lay['tag_size_m'])
    captures = [Capture(np.asarray(c['q_rad'], dtype=float),
                        TagPose(np.asarray(c['R'], dtype=float), np.asarray(c['t'], dtype=float),
                                tuple(c['tag_ids']), c['reproj_px']),
                        {int(k): np.asarray(v, dtype=float) for k, v in c['corners'].items()},
                        c.get('image', ''))
                for c in doc['captures']]
    if not captures or any(len(c.q) != 6 for c in captures):
        raise CalibrationError(f'{path}: no captures with six q_rad values')
    return captures, layout, intr, doc.get('camera', ''), doc.get('handle_image', '')


# ---- the shut-handle check: does the calibration put the model's handle where the camera sees it? ----

@dataclass(frozen=True)
class HandleCheck:
    projected: tuple[float, float]          # (u, v) where the model's shut handle lands in the image
    blob: tuple[float, float] | None        # the nearest cyan blob's centroid, None if no blob
    px_off: float | None
    mm_off_circle: float | None             # that blob's ray's miss of the handle's circle, in base
    in_image: bool

    def summary(self) -> str:
        u, v = self.projected
        where = f'the shut handle projects to ({u:.0f}, {v:.0f})' + ('' if self.in_image else ' -- OUTSIDE the image')
        if self.blob is None:
            return f'{where}; no cyan blob found in the image (is the handle in view, the arm out of the way?)'
        ray = ('misses the handle plane' if self.mm_off_circle is None
               else f'passes {self.mm_off_circle:.0f} mm off the handle circle')
        return (f'{where}; nearest cyan blob ({self.blob[0]:.0f}, {self.blob[1]:.0f}), {self.px_off:.0f} px '
                f'away, its ray {ray}')


def check_shut_handle(rgb: np.ndarray, T_base_cam: np.ndarray, intr: CameraIntrinsics, printer,
                      detector, find_blobs, ray_from) -> HandleCheck:
    """Project printer.handle_seen (the shut handle, in base) into the image through T_base_cam, and
    compare with the cyan blob the door backend's `find_blobs(rgb, detector)` finds nearest it,
    by pixels and by how far that blob's ray misses the handle's circle (printer.handle_on_ray).
    `find_blobs` and `ray_from` are the door backend's functions of those names."""
    import cv2

    p_cam = apply(invert(T_base_cam), printer.handle_seen)
    uv, _ = cv2.projectPoints(p_cam.reshape(1, 3), np.zeros(3), np.zeros(3), intr.matrix, intr.dist)
    u, v = (float(x) for x in uv.reshape(2))
    in_image = p_cam[2] > 0 and 0 <= u < intr.width and 0 <= v < intr.height
    blobs = find_blobs(rgb, detector)
    if not blobs:
        return HandleCheck((u, v), None, None, None, bool(in_image))
    bu, bv, _, _ = min(blobs, key=lambda b: (b[0] - u) ** 2 + (b[1] - v) ** 2)
    origin, direction = ray_from(T_base_cam, intr, bu, bv)
    hit = printer.handle_on_ray(origin, direction)
    return HandleCheck((u, v), (bu, bv), float(np.hypot(bu - u, bv - v)),
                       None if hit is None else hit[1] * 1000.0, bool(in_image))
