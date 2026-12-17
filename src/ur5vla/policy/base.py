"""PolicyBackend: the one interface the loop talks to.

Each adapter owns its transport, key mapping and unit conversion, and returns ActionChunks in one
canonical form: absolute joint targets in rad, gripper 0 open .. 1 closed. Adapters never touch
normalisation; each server applies its own checkpoint's stats.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..types import ActionChunk, CameraPose, Observation, PolicyInfo

if TYPE_CHECKING:
    from ..config import RunConfig

ACTION_MODES = ('absolute', 'delta')


class PolicyDone(Exception):
    """Raised by infer() when a backend has nothing more to give (e.g. replay ran out). The message is
    the reason; `detail` is what the backend measured, saved with the episode's end as `measured`."""

    def __init__(self, reason: str = '', detail: dict[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.detail = detail or {}


class PolicyBackend(ABC):
    """What every backend implements: connect, infer, reset, close. The rest has defaults.

    Order of calls: attach(ctx) once, then connect(); guards() once, when the control loop is built;
    then per episode reset() and infer() at the policy's rate, with chunk_refused() right after an
    infer() whose chunk the loop refused. A backend may be imported from outside this package
    (`backend: package.module:Class` in the policy file).
    """

    # Whether `ur5vla run` must be given a prompt (--prompt or `prompt:`): False for a backend that
    # takes no language input.
    needs_prompt: bool = True

    def attach(self, ctx: BackendContext) -> None:
        """What the run knows and an Observation does not carry: the config, the cameras'
        intrinsics. Called once before connect(). Default: nothing to take."""

    def guards(self) -> list:
        """Extra safety checks for this backend's task: callables joints (6,) -> Violation | None
        (control.safety.Guard), checked every tick on the measured joints and on every target by the
        SafetyLayer, whatever the backend commands. Called once, after connect(). Default: none."""
        return []

    def chunk_refused(self) -> None:
        """The chunk the last infer() returned will never run: the loop refused it (MergeResult.refused:
        it came too late, or from an observation before a hold). Undo whatever infer() did on the
        assumption that it would run, e.g. a remembered last action. Default: nothing to undo."""

    @abstractmethod
    def connect(self) -> PolicyInfo: ...    # handshake, chunk length, expected cameras

    @abstractmethod
    def infer(self, obs: Observation) -> ActionChunk: ...

    @abstractmethod
    def reset(self) -> None: ...            # new episode

    @abstractmethod
    def close(self) -> None: ...


@dataclass
class BackendContext:
    """Handed to PolicyBackend.attach(): what the run knows and an Observation does not carry.

    A backend from outside this package reads these fields and its own policy-file section, never
    `cfg`. All three F/T fields are None when `ft_sensor.type` is `none`; with a sensor, `ft_tare_q`
    is None until `ft_sensor.tare_q_deg` is set, and `tool_mass_kg` is None when it is set to null.
    """
    cfg: RunConfig
    intrinsics: dict[str, Any] = field(default_factory=dict)   # camera name -> CameraIntrinsics | None
    # Camera name -> calibrated pose (cameras.<name>.calibration); a camera without one is absent.
    camera_poses: dict[str, CameraPose] = field(default_factory=dict)
    ft_tare_q: np.ndarray | None = None     # (6,) rad: the arm's pose when the F/T sensor was zeroed
    tool_mass_kg: float | None = None       # kg: the tool past the F/T sensor
    # (3,) m: the tool's centre of mass from the F/T sensor's torque origin, in the flange's axes
    tool_com_m: np.ndarray | None = None


@dataclass
class ActionMapping:
    """How a policy's state/action vectors relate to the canonical robot frame."""
    action_mode: str = 'absolute'   # 'delta': joints are offsets from the observed state
    gripper_open: float = 0.0       # the policy's gripper value for fully open ...
    gripper_closed: float = 1.0     # ... and fully closed
    gripper_index: int | None = 6   # action column holding the gripper; None = no gripper

    def __post_init__(self):
        if self.action_mode not in ACTION_MODES:
            raise ValueError(f'action_mode must be one of {ACTION_MODES}, got {self.action_mode!r}')
        if self.gripper_open == self.gripper_closed:
            raise ValueError('gripper_open and gripper_closed must differ')

    def gripper_to_policy(self, g: float) -> float:
        return self.gripper_open + g * (self.gripper_closed - self.gripper_open)

    def gripper_from_policy(self, p: np.ndarray) -> np.ndarray:
        return np.clip((p - self.gripper_open) / (self.gripper_closed - self.gripper_open), 0.0, 1.0)

    def to_chunk(self, actions: Any, obs: Observation, dt: float, info: dict[str, Any]) -> ActionChunk:
        a = np.asarray(actions, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] < 6:
            raise ValueError(f'expected actions of shape (H, >=6), got {a.shape}')
        q = a[:, :6] + obs.q if self.action_mode == 'delta' else a[:, :6]
        if self.gripper_index is not None and a.shape[1] > self.gripper_index:
            g = self.gripper_from_policy(a[:, self.gripper_index])
        else:
            g = np.full(len(a), obs.gripper)
        return ActionChunk(q, g, dt, obs.t, info)
