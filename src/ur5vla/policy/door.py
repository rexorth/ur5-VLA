"""The printer-door policy as a PolicyBackend: `policy.backend: door`.

A reinforcement-learning policy, trained in RoboSimStudio (examples/10_ur5_cell/door_rl), that opens
the 3D printer's door with the UR5, the Axia80, the 2F-85 and the wrist D415. Its 69 inputs, its
action chain, its network and its tool-weight model live in that repo's sim-free runtime module
(door_rl/door_policy_runtime.py), imported from the path the policy file gives, so the training and
this backend cannot drift apart. What this file adds is what only the cell has:

  * the sensors, as the runtime wants them: the measured joints; the gripper's closure (the
    Robotiq's reading mapped so open reads 0 and shut on nothing 0.98); the Axia80's latest reading
    and the per-axis extremes of its binned readings since the last step (Observation.ft, ft_min,
    ft_max), which the runtime's ToolWeight turns into the contact wrench and the load peaks; and the
    cyan handle, found in the colour images of the cameras in `cameras:` -- the wrist D415, through
    its hand-eye calibration and the arm's pose when the image was taken, and the base OAK, through
    its fixed pose -- and cast onto the circle the handle travels; the newest accepted sighting from
    any camera is the policy's (a camera with `fuse: false` is detected and logged only);
  * the timing: one policy step per 0.1 s. Each chunk runs from the last target to the new one over
    0.1 s and then holds it (4 steps); with `control: {refill_fraction: 0.5, crossfade_steps: 0}`
    the next step is asked for as the 0.1 s runs out. After a hold (Observation.held) the chain
    restarts from the measured joints; a step whose chunk the loop refused is forgotten
    (chunk_refused). time_scale > 1 plays it in slow motion: each 0.1 s step runs
    over 0.1 * time_scale s, and the policy's clock (the handle's age) runs that much slower, so what
    it sees per step is as in training -- for the first slow runs;
  * the episode's end: the door seen at success_deg or more for success_hold_s (PolicyDone). A door
    angle older than door_max_age_s is unknown: success can't fire on it;
  * a guard (PolicyBackend.guards): nothing but the gripper's hand -- not the flange, the D415, the
    wrist, the forearm or the elbow -- within clearance_m of the printer's case, its AMS or the door
    glass. The door is wherever it could be: within door_rate_deg_s x (time since it was last seen)
    of that angle (at the episode's start: shut). The SafetyLayer runs it every tick on the measured
    joints and on every target, so it holds whatever the policy asks.

The checkpoint is a torch file: run from a venv with torch (`.venv-lerobot` has CPU torch). Nothing
here moves the arm by itself; the control loop executes the chunks under its usual limits.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import logging
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ConfigError, from_dict
from ..control.safety import Violation
from ..perception.handeye import FixedCamera, HandEye, load_camera_pose
from ..types import ActionChunk, CameraIntrinsics, Observation, PolicyInfo
from .base import BackendContext, PolicyBackend, PolicyDone

log = logging.getLogger(__name__)

RUNTIME_MODULE = 'door_policy_runtime'


@dataclass
class HandleDetectorConfig:
    """The cyan handle in a camera's colour image: HSV thresholds and the blob it must make."""
    hue_deg: tuple[float, float] = (165.0, 205.0)  # cyan, on the 0..360 hue circle
    sat_min: float = 0.35           # 0..1
    val_min: float = 0.20           # 0..1
    min_pixels: int = 40            # a cyan blob must be at least this big to be a candidate
    max_blobs: int = 4              # the largest this many candidates are cast; the best on the circle wins
    max_off_circle_m: float = 0.015  # a ray passing further than this from the handle's circle is rejected
    # A blob within this many pixels of the image's edge is cut off, so its centroid is not the
    # handle's centre: rejected. (On the 2026-11-06 demo such blobs landed 30-100 mm off the circle.)
    edge_margin_px: int = 2
    # The handle's distance from the camera that a detection must lie in, m: the training's wrist
    # camera finds it only 0.2-1.2 m away. Closer, the blob fills the view and its centroid wanders.
    range_m: tuple[float, float] = (0.20, 1.20)

    def __post_init__(self):
        self.hue_deg = tuple(float(v) for v in self.hue_deg)
        self.range_m = tuple(float(v) for v in self.range_m)
        if len(self.hue_deg) != 2 or not 0 <= self.hue_deg[0] < self.hue_deg[1] <= 360:
            raise ConfigError('policy.detector.hue_deg must be [low, high] within 0..360')
        if len(self.range_m) != 2 or not 0 <= self.range_m[0] < self.range_m[1]:
            raise ConfigError('policy.detector.range_m must be [near, far] in metres')
        if self.max_blobs < 1:
            raise ConfigError('policy.detector.max_blobs must be >= 1')


@dataclass
class HandleCameraConfig:
    """One camera the handle is looked for in (policy.cameras.<name>; the name is the cameras config's)."""
    # Its calibration: a hand-eye file (T_flange_cam: the camera rides on the arm) or a fixed camera's
    # (T_base_cam). A fixed camera's file marked `calibrated: false` is an estimate: log only.
    calibration: str
    detector: dict[str, Any] = field(default_factory=dict)
    # Override the camera's own intrinsics (fx, fy, cx, cy, width, height): only for a camera that
    # reports none, such as a dry run's synthetic one.
    intrinsics: dict[str, float] | None = None
    fuse: bool = True               # False: detect and log, but don't tell the policy


@dataclass
class DoorConfig:
    runtime: str                    # path to door_policy_runtime.py (RoboSimStudio, door_rl/)
    checkpoint: str                 # the training checkpoint (.pt) to run
    # The printer frame in base, measured once per session: x, y [m], yaw_deg of its +x (out of its
    # front); z [m] the table under it (optional: the runtime's nominal). The training's nominal is
    # x 0.9179, y -0.1958, yaw 171.43.
    printer: dict[str, float]
    # The cameras the handle is looked for in: name -> HandleCameraConfig.
    cameras: dict[str, dict[str, Any]]
    # The Robotiq's position reading fully open, and fully shut on nothing (ep_008/009: 0.012, 0.906).
    gripper_open_reading: float = 0.012
    gripper_shut_reading: float = 0.906
    # The guard: the least distance [m] anything but the gripper's hand may come to the printer; null = off.
    clearance_m: float | None = 0.02
    success_deg: float = 90.0
    success_hold_s: float = 1.0
    # The door's angle is unknown once no camera has seen the handle for this long [s]: success
    # can't fire on it.
    door_max_age_s: float = 0.5
    # How fast the door may have moved since it was last seen [deg/s]: the guard checks every angle
    # in that band. null: the whole range once the angle is older than door_max_age_s.
    # 50: the training's rollouts move the door under 50 deg/s 99.9% of the time (99th 33-35; brief
    # kicks to ~95).
    door_rate_deg_s: float | None = 50.0
    door_range_deg: tuple[float, float] = (0.0, 120.0)     # handle_on_ray's circle: 0 to 120 deg
    horizon: int = 4                # chunk steps, 0.1 s apart: from-target, new target, then held
    # Slow motion for bring-up: 2 = half speed (each 0.1 s policy step takes 0.2 s). Scale
    # control.max_episode_s (or --max-seconds) with it.
    time_scale: float = 1.0
    torch_threads: int = 1          # the policy shares the process with the 125 Hz execution thread
    device: str = 'cpu'

    def __post_init__(self):
        missing = {'x', 'y', 'yaw_deg'} - set(self.printer)
        if missing or set(self.printer) - {'x', 'y', 'yaw_deg', 'z'}:
            raise ConfigError('policy.printer needs x, y [m] and yaw_deg (and optionally z) of the printer '
                              f'frame in base; got {sorted(self.printer)}')
        if not self.gripper_shut_reading > self.gripper_open_reading:
            raise ConfigError('policy.gripper_shut_reading must be above gripper_open_reading')
        if self.horizon < 3:
            raise ConfigError('policy.horizon must be >= 3: the chunk must outlast the next request')
        if not 1.0 <= self.time_scale <= 10.0:
            raise ConfigError(f'policy.time_scale must be within 1 .. 10 (1 = full speed); got {self.time_scale}')
        if self.clearance_m is not None and self.clearance_m <= 0:
            raise ConfigError('policy.clearance_m must be > 0, or null to turn the guard off')
        if not isinstance(self.cameras, dict) or not self.cameras:
            raise ConfigError('policy.cameras: give at least one camera to look for the handle in '
                              '(name: {calibration: ...})')
        self.door_range_deg = tuple(float(v) for v in self.door_range_deg)
        if self.door_max_age_s <= 0 or (self.door_rate_deg_s is not None and self.door_rate_deg_s <= 0):
            raise ConfigError('policy.door_max_age_s and door_rate_deg_s must be > 0')


def load_runtime(path: str | Path):
    """Import door_policy_runtime.py from its file (it is not a package)."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ConfigError(f'policy.runtime: no file {path} (RoboSimStudio door_rl/door_policy_runtime.py)')
    spec = importlib.util.spec_from_file_location(RUNTIME_MODULE, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[RUNTIME_MODULE] = module
    spec.loader.exec_module(module)
    return module


def find_blobs(rgb: np.ndarray, cfg: HandleDetectorConfig) -> list[tuple[float, float, int, bool]]:
    """The cyan blobs in an RGB image of at least cfg.min_pixels, largest first, at most cfg.max_blobs:
    each (u, v) its centroid in pixels, its size, and whether it touches the image's edge (within
    cfg.edge_margin_px)."""
    import cv2
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)     # H 0..179 (deg / 2)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lo, hi = cfg.hue_deg[0] / 2.0, cfg.hue_deg[1] / 2.0
    mask = ((h >= lo) & (h <= hi) & (s >= cfg.sat_min * 255) & (v >= cfg.val_min * 255)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    order = 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA], kind='stable')
    out, m = [], cfg.edge_margin_px
    for i in order[:cfg.max_blobs]:
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < cfg.min_pixels:
            break
        x, y, w, h = (int(stats[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH,
                                                   cv2.CC_STAT_HEIGHT))
        edge = x <= m or y <= m or x + w >= mask.shape[1] - m or y + h >= mask.shape[0] - m
        out.append((float(centroids[i][0]), float(centroids[i][1]), area, bool(edge)))
    return out


def find_handle(rgb: np.ndarray, cfg: HandleDetectorConfig) -> tuple[float, float, int, bool] | None:
    """The largest cyan blob (see find_blobs), or None."""
    blobs = find_blobs(rgb, cfg)
    return blobs[0] if blobs else None


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


@dataclass
class Eye:
    """A camera the handle is looked for in, as connected."""
    name: str
    cfg: HandleCameraConfig
    detector: HandleDetectorConfig
    intr: CameraIntrinsics | None = None
    T_flange_cam: np.ndarray | None = None   # a camera on the arm
    T_base_cam: np.ndarray | None = None     # a camera fixed in the cell
    calibrated: bool = True
    last_seq: int | None = None
    accepted: int = 0

    @property
    def on_arm(self) -> bool:
        return self.T_flange_cam is not None

    def describe(self) -> dict[str, Any]:
        i = self.intr
        return {'calibration': self.cfg.calibration, 'mount': 'arm' if self.on_arm else 'fixed',
                'T': (self.T_flange_cam if self.on_arm else self.T_base_cam).tolist(),
                'calibrated': self.calibrated, 'fuse': self.cfg.fuse,
                'intrinsics': None if i is None else {'fx': i.fx, 'fy': i.fy, 'cx': i.cx, 'cy': i.cy},
                'detector': vars(self.detector)}


class DoorBackend(PolicyBackend):
    needs_prompt = False

    def __init__(self, **params):
        self.cfg = from_dict(DoorConfig, params, 'policy (door)')
        self.eyes: dict[str, Eye] = {}
        for name, raw in self.cfg.cameras.items():
            cc = from_dict(HandleCameraConfig, raw, f'policy.cameras.{name}')
            self.eyes[name] = Eye(name, cc, from_dict(HandleDetectorConfig, cc.detector,
                                                      f'policy.cameras.{name}.detector'))
        self.ctx: BackendContext | None = None
        self.RT = None
        self.policy = self.printer = self.tool = self.observer = self.chain = None
        self.now = time.monotonic       # the guard's clock (the frames' and observations' clock)
        self.door_deg = 0.0             # the door's angle as last seen
        # (angle, host time it was known): what the guard (exec thread) reads, swapped in one piece.
        self._door: tuple[float, float] = (0.0, -math.inf)
        self._t_known = -math.inf
        self._vector_guard = False
        self._fresh = True
        self._t_success: float | None = None
        self._before_step: tuple[np.ndarray, float, Any] | None = None    # for chunk_refused()
        self.steps = 0
        self.detections = 0

    # ---- PolicyBackend ----

    def attach(self, ctx: BackendContext) -> None:
        self.ctx = ctx
        for eye in self.eyes.values():
            if eye.cfg.intrinsics is not None:
                i = eye.cfg.intrinsics
                eye.intr = CameraIntrinsics(float(i['fx']), float(i['fy']), float(i['cx']), float(i['cy']),
                                            int(i.get('width', 640)), int(i.get('height', 480)))
            else:
                eye.intr = ctx.intrinsics.get(eye.name)

    def connect(self) -> PolicyInfo:
        c = self.cfg
        if self.ctx is None:
            raise RuntimeError('DoorBackend.connect() before attach(): it needs the run config')
        run = self.ctx.cfg
        for eye in self.eyes.values():
            if eye.name not in run.cameras:
                raise ConfigError(f'policy.cameras.{eye.name}: no camera {eye.name!r} in the cameras config')
            if eye.intr is None:
                raise ConfigError(f'camera {eye.name!r} reports no intrinsics; give '
                                  f'policy.cameras.{eye.name}.intrinsics')
        fts = run.ft_sensor
        if fts.type == 'none' or fts.tare_q_deg is None or fts.tool_mass_kg is None:
            raise ConfigError('the door policy reads the contact wrench: it needs the F/T sensor, '
                              'ft_sensor.tare_q_deg and ft_sensor.tool_mass_kg')
        if not Path(c.checkpoint).expanduser().is_file():
            raise ConfigError(f'policy.checkpoint: no file {c.checkpoint}. Set it to the checkpoint the '
                              f'training side names for deployment.')
        self.RT = RT = load_runtime(c.runtime)
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError('the door policy checkpoint is a torch file: run from a venv with torch '
                               '(.venv-lerobot has CPU torch)') from exc
        torch.set_num_threads(c.torch_threads)
        self.policy = RT.Policy(str(Path(c.checkpoint).expanduser()), device=c.device)
        p = c.printer
        kw = {} if 'z' not in p else {'z': float(p['z'])}
        self.printer = RT.PrinterPose.from_measured(float(p['x']), float(p['y']), math.radians(p['yaw_deg']), **kw)
        self.tool = RT.ToolWeight(q_tare=np.deg2rad(fts.tare_q_deg), mass=fts.tool_mass_kg, com=fts.tool_com_m)
        self.observer, self.chain = RT.Observer(self.printer), RT.Chain()
        for eye in self.eyes.values():
            self._load_pose(eye)
        self.door_deg = self.printer.door_deg(self.printer.handle_seen)
        try:                            # can the runtime's watchdog take several door angles at once?
            RT.watchdog_clearance(np.zeros(6), self.printer, np.array([0.0, 10.0]))
            self._vector_guard = True
        except (TypeError, ValueError):
            self._vector_guard = False
        yaw_off = math.degrees(self.printer.yaw_seen)
        if abs(yaw_off) > 6.0:
            log.warning('the printer is turned %.1f deg from the training nominal; it trained within '
                        '+-6 deg', yaw_off)
        log.info('door policy: checkpoint %s (update %d), printer at (%.4f, %.4f) yaw %.2f deg, handle '
                 'expected at %s', c.checkpoint, self.policy.iter, p['x'], p['y'], p['yaw_deg'],
                 np.round(self.printer.handle_seen, 4).tolist())
        if c.time_scale != 1.0:
            log.warning('door policy in SLOW MOTION: x%.2f (each 0.1 s step takes %.2f s)',
                        c.time_scale, RT.POLICY_DT * c.time_scale)
        for eye in self.eyes.values():
            log.info('door policy: handle camera %r (%s%s)', eye.name, 'on the arm' if eye.on_arm else 'fixed',
                     '' if eye.cfg.fuse else '; LOGGED ONLY, not given to the policy')
        return PolicyInfo(
            backend='door', chunk_len=c.horizon, action_dt=RT.POLICY_DT * c.time_scale, cameras=list(self.eyes),
            metadata={'checkpoint': str(c.checkpoint), 'checkpoint_sha256': sha256(Path(c.checkpoint).expanduser()),
                      'checkpoint_iter': self.policy.iter, 'runtime': str(Path(c.runtime).resolve()),
                      'runtime_sha256': sha256(Path(c.runtime).expanduser()),
                      'printer': dict(p), 'handle_seen': self.printer.handle_seen.tolist(),
                      'yaw_seen_deg': yaw_off,
                      'cameras': {name: eye.describe() for name, eye in self.eyes.items()},
                      'tool': {'mass_kg': fts.tool_mass_kg, 'com_m': list(fts.tool_com_m),
                               'tare_q_deg': list(fts.tare_q_deg)},
                      'clearance_m': c.clearance_m, 'door_max_age_s': c.door_max_age_s,
                      'door_rate_deg_s': c.door_rate_deg_s,
                      'success_deg': c.success_deg, 'success_hold_s': c.success_hold_s,
                      'time_scale': c.time_scale})

    def _load_pose(self, eye: Eye) -> None:
        pose = load_camera_pose(eye.cfg.calibration)
        if pose.camera and pose.camera != eye.name:
            raise ConfigError(f'{eye.cfg.calibration} calibrates camera {pose.camera!r}, not {eye.name!r}')
        if isinstance(pose, HandEye):
            eye.T_flange_cam = pose.T_flange_cam
            if not np.allclose(pose.T_flange_cam, self.RT.T_FLANGE_CAM, atol=1e-3):
                log.warning('the hand-eye calibration in %s differs from the one the policy trained with '
                            '(door_policy_runtime.T_FLANGE_CAM): the handle rays use the file, the '
                            'clearance guard the runtime\'s copy', eye.cfg.calibration)
        else:
            assert isinstance(pose, FixedCamera)
            eye.T_base_cam, eye.calibrated = pose.T_base_cam, pose.calibrated
            if eye.cfg.fuse and not pose.calibrated:
                raise ConfigError(f'{eye.cfg.calibration} is an estimate, not a calibration: the '
                                  f'{eye.name!r} camera can only be logged (policy.cameras.{eye.name}.fuse: '
                                  f'false) until an eye-to-hand calibration replaces it')

    def guards(self) -> list:
        return [] if self.cfg.clearance_m is None else [self.clearance_guard]

    def door_band(self, deg: float, age: float) -> tuple[float, float]:
        """The door angles [deg] the door may be at, seen at `deg` `age` seconds ago."""
        c = self.cfg
        lo, hi = c.door_range_deg
        if c.door_rate_deg_s is None:
            return (lo, hi) if age > c.door_max_age_s else (deg, deg)
        half = c.door_rate_deg_s * max(0.0, age)
        return max(lo, deg - half), min(hi, deg + half)

    def clearance(self, q: np.ndarray, lo: float, hi: float) -> float:
        """The least clearance of the arm to the printer with the door anywhere in [lo, hi] deg."""
        RT = self.RT
        if hi - lo < 0.5:
            return float(RT.watchdog_clearance(q, self.printer, 0.5 * (lo + hi)))
        if self._vector_guard:          # 1 deg apart (the glass's edge moves 5.6 mm a step): ~0.25 ms for 120
            return float(RT.watchdog_clearance(q, self.printer, np.linspace(lo, hi, int(np.ceil(hi - lo)) + 1)))
        # A runtime that takes one angle a call (~0.2 ms each, at 125 Hz on the measured joints and on
        # every target): the band's ends and a few angles between (the glass sweeps, so its worst may
        # lie inside).
        n = min(5, int(np.ceil((hi - lo) / 5.0)) + 1)
        return min(float(RT.watchdog_clearance(q, self.printer, a)) for a in np.linspace(lo, hi, n))

    def clearance_guard(self, q: np.ndarray) -> Violation | None:
        """No point of the arm but the gripper's hand within clearance_m of the printer, with the door
        anywhere it may have moved to since it was last seen."""
        deg, t_known = self._door
        age = self.now() - t_known
        lo, hi = self.door_band(deg, age)
        d = self.clearance(q, lo, hi)
        if d < self.cfg.clearance_m:
            return Violation('clearance', {
                'clearance_m': d, 'limit_m': self.cfg.clearance_m, 'door_deg': deg,
                'door_band_deg': [round(lo, 1), round(hi, 1)], 'door_age_s': round(age, 3),
                'point': 'arm (flange, D415, wrist, forearm or elbow)',
                'obstacle': "printer's case, AMS or door glass", 'source': 'the door policy (policy.clearance_m)'})
        return None

    def reset(self) -> None:
        self._fresh = True              # the runtime is reset at the first observation: it needs q
        self._t_success = None
        for eye in self.eyes.values():
            eye.last_seq, eye.accepted = None, 0
        self.steps = 0
        self.detections = 0

    def close(self) -> None:
        pass

    def closure(self, reading: float) -> float:
        """The gripper as the policy reads it: 0 open .. 0.98 shut on nothing."""
        c = self.cfg
        return float(np.clip(0.98 * (reading - c.gripper_open_reading)
                             / (c.gripper_shut_reading - c.gripper_open_reading), 0.0, 1.0))

    def infer(self, obs: Observation) -> ActionChunk:
        RT, c = self.RT, self.cfg
        closure = self.closure(obs.gripper)
        if self._fresh:
            self.observer.reset(obs.q, closure)
            self.chain.reset(obs.q)
            self.door_deg = self.printer.door_deg(self.observer.handle_live)
            self._t_known = obs.t       # the episode starts with the door shut (the operator's check)
            self._door = (self.door_deg, self._t_known)
            self._fresh = False
        elif obs.held:
            self.chain.reset(obs.q)     # the arm stopped where it was: no chunk from the old target

        looks = self._look(obs)
        self.door_deg = self.printer.door_deg(self.observer.handle_live)
        self._door = (self.door_deg, self._t_known)
        door_age = obs.t - self._t_known
        if self.door_deg >= c.success_deg and door_age <= c.door_max_age_s:
            if self._t_success is None:
                self._t_success = obs.t
            elif obs.t - self._t_success >= c.success_hold_s:
                raise PolicyDone(f'success: the door seen at {self.door_deg:.0f} deg for '
                                 f'{obs.t - self._t_success:.1f} s')
        else:
            self._t_success = None

        if obs.ft is None:
            raise RuntimeError('no F/T reading in the observation: the door policy needs the Axia80')
        wrench = self.tool.compensate(obs.q, obs.ft)
        lo = obs.ft if obs.ft_min is None else obs.ft_min
        hi = obs.ft if obs.ft_max is None else obs.ft_max
        f_peak, tau_peak = self.tool.peaks(obs.q, lo, hi)
        x = self.observer.build(obs.q, closure, wrench, f_peak, tau_peak, self.chain.p_tgt, self.clock(obs.t))
        # What this step changes on the assumption that its chunk runs; chunk_refused() puts it back.
        self._before_step = (self.observer.last_action.copy(), self.observer.g_cmd, copy.deepcopy(self.chain))
        a = self.policy.act(x)
        self.observer.note_action(a)
        q_targets, gripper = self.chain.chunk(obs.q, a, c.horizon)
        self.steps += 1
        info = {'x': x, 'a': a, 'wrench': wrench, 'f_peak': f_peak, 'tau_peak': tau_peak,
                'closure': closure, 'door_deg': self.door_deg, 'handle_live': self.observer.handle_live,
                'handle_age_s': (None if self.observer.t_capture is None
                                 else (self.clock(obs.t) - self.observer.t_capture) * c.time_scale),
                'door_age_s': door_age, 'door_band_deg': list(self.door_band(self.door_deg, door_age)),
                'look': looks, 'held': obs.held, 'reanchored': self.chain.reanchored, 'step': self.steps}
        return ActionChunk(q_targets, gripper, RT.POLICY_DT * c.time_scale, self.now(), info)

    def chunk_refused(self) -> None:
        """The arm never runs the last step. Put back the last action and gripper command the policy's
        next inputs show, and the chain, so the next step goes on from the last target the arm was
        given, not from the refused one (a jump of up to one step's motion)."""
        self.observer.last_action, self.observer.g_cmd, self.chain = self._before_step

    def clock(self, t: float) -> float:
        """The policy's clock at host time t: slower than the host's by time_scale."""
        return t / self.cfg.time_scale

    # ---- the handle, from the cameras ----

    def _look(self, obs: Observation) -> dict[str, dict[str, Any]]:
        """Look for the handle in each camera's newest frame (each frame once), and tell the observer
        where it is when a blob's ray meets the handle's circle. Returns what each camera found (only
        cameras with a new frame), for the log."""
        looks = {}
        for eye in self.eyes.values():
            frame = obs.images.get(eye.name)
            if frame is None or frame.seq == eye.last_seq:
                continue
            eye.last_seq = frame.seq
            looks[eye.name] = out = self._look_in(eye, frame, obs)
            if not out.get('accepted'):
                continue
            eye.accepted += 1
            if eye.cfg.fuse:
                self.observer.add_detection(out['point'], self.clock(frame.t_capture))
                self._t_known = max(self._t_known, frame.t_capture)
                self.detections += 1
        return looks

    def _look_in(self, eye: Eye, frame, obs: Observation) -> dict[str, Any]:
        """The best candidate blob in one frame: the largest whose ray meets the handle's circle within
        the limits; else the one whose ray came nearest the circle, and why it was rejected."""
        blobs = find_blobs(frame.rgb, eye.detector)
        if not blobs:
            return {'seq': frame.seq, 'found': False}
        T =self.camera_pose(eye, self.q_at(obs, frame.t_capture))
        tries = [self._try_blob(eye, T, blob) for blob in blobs]
        best = next((t for t in tries if t['accepted']), None) or min(
            tries, key=lambda t: t.get('off_circle_m', math.inf))
        best.update(seq=frame.seq, found=True, t_capture=frame.t_capture, candidates=len(blobs),
                    fused=bool(best['accepted'] and eye.cfg.fuse))
        return best

    def _try_blob(self, eye: Eye, T: np.ndarray, blob: tuple[float, float, int, bool]) -> dict[str, Any]:
        u, v, px, edge = blob
        origin, direction = self.ray_from(T, eye.intr, u, v)
        out = {'u': u, 'v': v, 'pixels': px, 'edge': edge, 'accepted': False}
        hit = self.printer.handle_on_ray(origin, direction)
        if hit is None:
            out['why'] = 'ray misses the handle plane'
            return out
        point, off = hit
        dist = float(np.linalg.norm(point - origin))
        out.update(point=point, off_circle_m=off, range_m=dist)
        det = eye.detector
        near, far = det.range_m
        if edge:
            out['why'] = 'blob cut off by the image edge'
        elif not near <= dist <= far:
            out['why'] = f'{dist:.2f} m from the camera, outside {near}-{far}'
        elif off > det.max_off_circle_m:
            out['why'] = f'{off * 1000:.0f} mm off the handle circle'
        else:
            out['accepted'] = True
        return out

    @staticmethod
    def q_at(obs: Observation, t: float) -> np.ndarray:
        """The joints at time t (a frame's capture), back-dated from the observation's by its velocity."""
        if obs.qd is None:
            return obs.q
        return obs.q - obs.qd * float(np.clip(obs.t - t, 0.0, 0.2))

    def camera_pose(self, eye: Eye, q: np.ndarray) -> np.ndarray:
        """T_base_cam: the camera's pose in base, for the arm at joints q."""
        if eye.on_arm:
            return self.RT.fk_frames(np.asarray(q, dtype=float)[None])[-1][0] @ eye.T_flange_cam
        return eye.T_base_cam

    @staticmethod
    def ray_from(T: np.ndarray, intr: CameraIntrinsics, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        """The ray through pixel (u, v) of a camera at T_base_cam, in base: its origin and unit direction."""
        d = np.array([(u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, 1.0])
        d = T[:3, :3] @ (d / np.linalg.norm(d))
        return T[:3, 3].copy(), d
