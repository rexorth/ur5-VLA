"""Data passed between cameras, the robot, the policy backends and the control loop.

All timestamps are host monotonic seconds (time.monotonic()), so they can be compared across
threads and devices. Drivers convert device clocks to this before handing a Frame out.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

N_JOINTS = 6


@dataclass
class Frame:
    rgb: np.ndarray                 # HxWx3 uint8, RGB order
    depth: np.ndarray | None        # HxW float32 metres, optional
    t_capture: float                # host monotonic clock, seconds
    seq: int                        # device frame counter, for drop detection
    # The image settings it was taken with (focus, exposure_us, iso or gain, white_balance_k), as
    # far as the camera reports them; None if it reports none.
    settings: dict[str, float] | None = None


@dataclass(frozen=True)
class CameraIntrinsics:
    """A camera's pinhole model, for the frames it actually delivers.

    Needed to turn a pixel plus a depth into a 3D point (perception/). `fx`, `fy`, `cx`, `cy` are
    in pixels and already match `width` x `height` AFTER any `rotate:` the driver applies, so they
    line up with Frame.rgb and Frame.depth as recorded. Distortion coefficients are OpenCV order
    (k1 k2 p1 p2 k3 ...); RealSense colour streams are rectified, so they are usually all zero.
    """
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)

    @property
    def matrix(self) -> np.ndarray:
        """The 3x3 camera matrix K, as OpenCV wants it."""
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @property
    def dist(self) -> np.ndarray:
        return np.asarray(self.coeffs, dtype=float)

    def rotated(self, deg: int) -> CameraIntrinsics:
        """The same camera's intrinsics for a frame turned `deg` clockwise (ThreadedCamera.rotate_deg
        rotates rgb and depth, so the model has to follow or every deprojection is wrong)."""
        deg %= 360
        if deg == 0:
            return self
        if deg == 180:
            return CameraIntrinsics(self.fx, self.fy, self.width - 1 - self.cx,
                                    self.height - 1 - self.cy, self.width, self.height, self.coeffs)
        if deg not in (90, 270):
            raise ValueError(f'rotate must be 0, 90, 180 or 270, got {deg}')
        # A quarter turn swaps the axes: x' = (h-1) - y, y' = x for 90 clockwise.
        if deg == 90:
            cx, cy = self.height - 1 - self.cy, self.cx
        else:
            cx, cy = self.cy, self.width - 1 - self.cx
        return CameraIntrinsics(self.fy, self.fx, cx, cy, self.height, self.width, self.coeffs)


@dataclass(frozen=True, eq=False)
class CameraPose:
    """A camera's calibrated pose: exactly one of `T_flange_cam` (a camera on the arm) or
    `T_base_cam` (a camera fixed in the cell).

    Both are 4x4 and give the camera frame, in OpenCV optical axes (x right, y down, z forward).
    The flange frame is UR tool0, with no TCP offset.
    """
    T_flange_cam: np.ndarray | None = None  # camera in the flange frame
    T_base_cam: np.ndarray | None = None    # camera in the robot base frame
    calibrated: bool = True                 # False: an estimate, not a calibration
    source: str = ''                        # the calibration file's path, for logs

    def __post_init__(self):
        if (self.T_flange_cam is None) == (self.T_base_cam is None):
            raise ValueError('CameraPose needs exactly one of T_flange_cam and T_base_cam')
        T = self.T_flange_cam if self.T_flange_cam is not None else self.T_base_cam
        if np.shape(T) != (4, 4):
            raise ValueError(f'CameraPose transform must be 4x4, got {np.shape(T)}')

    @property
    def on_arm(self) -> bool:
        return self.T_flange_cam is not None


@dataclass
class CameraHealth:
    name: str
    fps: float                      # measured over the last second or so
    drops: int                      # gaps in the device frame counter since start()
    last_frame_age_s: float | None  # None until the first frame arrives
    running: bool


@dataclass
class RobotState:
    t: float                        # host monotonic time the state was read
    q: np.ndarray                   # (6,) actual joint positions, rad
    qd: np.ndarray                  # (6,) actual joint velocities, rad/s
    tcp_pose: np.ndarray            # (6,) UR base frame, [x y z rx ry rz], m / axis-angle
    wrench: np.ndarray | None       # (6,) base frame. On CB3 a joint-current ESTIMATE, not a sensor.
    gripper: float = 0.0            # 0 open .. 1 closed
    protective_stop: bool = False
    emergency_stop: bool = False
    safety_mode: int = 1            # the controller's, see SAFETY_MODES: 1 normal, 2 reduced
    robot_mode: int = 7             # see ROBOT_MODES: 7 running (powered, brakes released)
    program_running: bool = True    # the ur_rtde control script on the controller
    speed_scaling: float = 1.0      # below 1: the controller is slowing the arm (e.g. near a limit)
    t_robot: float | None = None    # controller clock, s; None if unknown (simulated arm)
    # (6,) the F/T sensor between flange and gripper, in its own frame, N / N·m, from its zero at the
    # calibration pose (ur5vla prepare). None
    # without one. Merged in each tick like `gripper`; the arm itself doesn't read it.
    ft: np.ndarray | None = None
    # (6,) the F/T sensor's rated range per axis (what it can read before it saturates), N / N·m.
    # None without a sensor. Used to tell when a torque axis is saturated (ft_limit_nm_estimate).
    ft_range: np.ndarray | None = None
    # (6,) each: the per-axis minimum and maximum, over the F/T sensor's readings that went into `ft`
    # (their mean), of those readings averaged into ft_sensor.peak_bin_s bins, so a peak between
    # ticks is not averaged away. None without a sensor.
    ft_min: np.ndarray | None = None
    ft_max: np.ndarray | None = None

    @property
    def contact_wrench(self) -> np.ndarray | None:
        """What the force limits check: the F/T sensor if there is one, else the CB3 estimate."""
        return self.ft if self.ft is not None else self.wrench


# RTDE safety_mode and robot_mode values.
SAFETY_MODES = {1: 'normal', 2: 'reduced', 3: 'protective stop', 4: 'recovery', 5: 'safeguard stop',
                6: 'system emergency stop', 7: 'robot emergency stop', 8: 'violation', 9: 'fault',
                10: 'validate joint id', 11: 'undefined', 12: 'automatic mode safeguard stop',
                13: 'three-position enabling stop'}
SAFETY_OK = (1, 2)
ROBOT_MODES = {-1: 'no controller', 0: 'disconnected', 1: 'confirm safety', 2: 'booting', 3: 'power off',
               4: 'power on', 5: 'idle (brakes on)', 6: 'backdrive', 7: 'running', 8: 'updating firmware'}
ROBOT_RUNNING = 7


@dataclass
class Observation:
    images: dict[str, Frame]        # by logical camera name
    q: np.ndarray                   # 6 joint positions, rad
    gripper: float                  # 0 open .. 1 closed
    wrench: np.ndarray | None       # the CB3's estimate, 6, base frame
    prompt: str
    t: float                        # when the robot state in it was read
    ft: np.ndarray | None = None    # the F/T sensor, from its zero at the calibration pose; None without one
    qd: np.ndarray | None = None    # (6,) measured joint velocities, rad/s, read with q
    # (6,) each: the per-axis minimum and maximum of the F/T sensor's binned readings (RobotState.ft_min
    # and ft_max) over every tick since the previous observation of the episode (the first: since it
    # started). None without a sensor.
    ft_min: np.ndarray | None = None
    ft_max: np.ndarray | None = None
    # The arm was held since the observation behind the last accepted chunk, so it is no longer heading
    # where that chunk said: a backend integrating its own target restarts it from q.
    held: bool = False


@dataclass
class ActionChunk:
    q_targets: np.ndarray           # (H, 6) absolute joint targets, rad
    gripper: np.ndarray             # (H,) 0 open .. 1 closed
    dt: float                       # spacing between steps, s
    t_start: float                  # when step 0 is due, host monotonic s
    info: dict[str, Any] = field(default_factory=dict)  # backend timing etc., logged as-is

    def __post_init__(self):
        self.q_targets = np.asarray(self.q_targets, dtype=np.float64)
        self.gripper = np.asarray(self.gripper, dtype=np.float64)
        if self.q_targets.ndim != 2 or self.q_targets.shape[1] != N_JOINTS:
            raise ValueError(f'q_targets must be (H, {N_JOINTS}), got {self.q_targets.shape}')
        if self.gripper.shape != (len(self.q_targets),):
            raise ValueError(f'gripper must be ({len(self.q_targets)},), got {self.gripper.shape}')
        if len(self.q_targets) == 0:
            raise ValueError('empty action chunk')
        if not self.dt > 0:
            raise ValueError(f'chunk dt must be > 0, got {self.dt}')


@dataclass
class PolicyInfo:
    backend: str
    chunk_len: int | None           # None if the server does not say
    action_dt: float
    cameras: list[str]              # logical camera names the policy consumes
    metadata: dict[str, Any] = field(default_factory=dict)
