"""The printer-door policy's ur5-VLA side, and the modular-backend plumbing it needs: the F/T sensor's
window extremes, the contact-force stop on the tool-weight-compensated wrench, backend guards in the
SafetyLayer, shadow mode, the held flag, `package.module:Class` backends, and the door backend itself
(against the training side's runtime module, when its checkout is on this machine)."""

import math
from pathlib import Path

import numpy as np
import pytest

from ur5vla import config as config_mod
from ur5vla.cameras import build_cameras
from ur5vla.config import ConfigError, FTSensorConfig
from ur5vla.control import ControlLoop, Mode
from ur5vla.control.safety import SafetyLayer, Violation, describe
from ur5vla.cli import _backend_context
from ur5vla.policy import PolicyDone, backend_class, build_backend
from ur5vla.policy.replay import ReplayBackend
from ur5vla.recording import TICKS, EpisodeRecorder
from ur5vla.robot import NoGripper, SimArm
from ur5vla.robot.axia80 import AxiaFTSensor
from ur5vla.robot.ft_sensor import FTSensor, ToolWeight
from ur5vla.types import CameraIntrinsics, Frame, Observation, RobotState

TARE = [0.0, -90.0, -90.0, -90.0, 90.0, 0.0]
COM = [0.0020, -0.0026, 0.0549]
PRINTER_VIEW = np.deg2rad([-19.49, -42.49, -91.12, -72.28, 93.36, -3.33])
RUNTIME = Path('/home/omey/abhay_ws/robosimstudio-abhay/examples/10_ur5_cell/door_rl/door_policy_runtime.py')
needs_runtime = pytest.mark.skipif(not RUNTIME.is_file(), reason='the RoboSimStudio door_rl runtime is not here')
SINE = {'action_hz': 15, 'chunk_len': 15, 'camera_map': {'base': 'base'}}
CAMS = {'base': {'type': 'synthetic', 'fps': 30}}


def state(q, ft=None, ft_min=None, ft_max=None) -> RobotState:
    z = np.zeros(6)
    return RobotState(0.0, np.asarray(q, float), z, z, z, ft=None if ft is None else np.asarray(ft, float),
                      ft_min=None if ft_min is None else np.asarray(ft_min, float),
                      ft_max=None if ft_max is None else np.asarray(ft_max, float))


# ---- the F/T sensor's window ----

def test_axia_bins_its_readings_and_keeps_the_windows_extremes():
    s = AxiaFTSensor(FTSensorConfig(type='axia80', host='127.0.0.1', peak_bin_s=0.002))
    s._rate = 1000.0                                    # 2 readings per 2 ms bin
    fx = np.array([0.0, 10.0, 0.0, 0.0, 4.0, 4.0])      # a one-reading spike, then a steady 4 N
    s._ingest(np.c_[fx, np.zeros((6, 5))], 0)
    np.testing.assert_allclose(s.wrench()[0], 3.0)      # wrench() is the mean
    lo, hi = s.window_range()
    assert hi[0] == 5.0 and lo[0] == 0.0                # the spike averaged over its bin, not lost
    s._ingest(np.array([[8.0, 0, 0, 0, 0, 0]]), 0)       # half a bin: no bin completes in this window
    s.wrench()
    assert s.window_range()[1][0] == 8.0                # ... so the window's mean stands in
    s._ingest(np.array([[6.0, 0, 0, 0, 0, 0]]), 0)       # completes the carried half: (8 + 6) / 2
    s.wrench()
    assert s.window_range()[0][0] == s.window_range()[1][0] == 7.0
    before = s.window_range()
    s.wrench()                                          # nothing new: the last window stands
    assert np.array_equal(s.window_range()[1], before[1])


def test_a_sensor_without_bins_reports_its_mean_as_the_window():
    class Plain(FTSensor):
        def connect(self): pass
        def close(self): pass
        def wrench(self): return np.ones(6)
        def wrench_last(self): return np.ones(6)
    lo, hi = Plain().window_range()
    assert np.array_equal(lo, np.ones(6)) and np.array_equal(hi, np.ones(6))


# ---- the tool's weight and the contact stop ----

def test_tool_weight_is_zero_at_the_tare_pose_and_turns_with_the_wrist():
    tw = ToolWeight(TARE, 1.324, COM)
    np.testing.assert_allclose(tw.offset(np.deg2rad(TARE)), 0.0, atol=1e-12)
    off = tw.offset(PRINTER_VIEW)
    assert 1.0 < np.linalg.norm(off[:3]) < 2 * 1.324 * 9.81
    np.testing.assert_allclose(off[3:], np.cross(COM, off[:3]))
    np.testing.assert_allclose(tw.contact(PRINTER_VIEW, off), 0.0, atol=1e-12)   # pure weight: no contact
    ext = tw.contact_extremes(PRINTER_VIEW, off - [1, 0, 0, 0, 0, 0], off + [0, 3, 0, 0, 0, 0])
    np.testing.assert_allclose(ext[:3], [1, 3, 0], atol=1e-12)


@needs_runtime
def test_tool_weight_matches_the_policy_runtimes():
    from ur5vla.policy.door import load_runtime
    rt = load_runtime(RUNTIME).ToolWeight(np.deg2rad(TARE), 1.324, COM)
    tw = ToolWeight(TARE, 1.324, COM)
    for q in (PRINTER_VIEW, np.deg2rad([10, -100, -80, -150, 200, -120])):
        np.testing.assert_allclose(tw.offset(q), rt.offset(q), atol=1e-12)


def contact_cfg(**safety):
    return config_mod.parse({'robot': {'dry_run': True},
                             'ft_sensor': {'type': 'axia80', 'host': '127.0.0.1', 'tare_q_deg': TARE},
                             'safety': safety})


def test_the_contact_limit_takes_the_tools_weight_off_and_checks_each_axis():
    cfg = contact_cfg(contact_limit_n=30, contact_limit_nm=2.0, ft_limit_n=None)
    layer = SafetyLayer(cfg.safety, cfg.robot.period_s, tool=ToolWeight.from_config(cfg.ft_sensor))
    weight = layer.tool.offset(PRINTER_VIEW)
    assert layer.check_state(state(PRINTER_VIEW, weight, weight, weight)) is None
    v = layer.check_state(state(PRINTER_VIEW, weight, weight, weight + [0, 31, 0, 0, 0, 0]))
    assert v.reason == 'contact_force' and v.detail['axis'] == 'y' and v.detail['force_n'] == pytest.approx(31)
    v = layer.check_state(state(PRINTER_VIEW, weight, weight - [0, 0, 0, 0, 0, 2.5], weight))
    assert v.reason == 'contact_torque' and v.detail['axis'] == 'z'
    assert 'contact_limit_nm' in describe(v)
    # Without the window extremes, the tick's mean stands in.
    v = layer.check_state(state(PRINTER_VIEW, weight + [40, 0, 0, 0, 0, 0]))
    assert v.reason == 'contact_force'


def test_a_contact_limit_needs_the_sensor_and_the_tool_model():
    with pytest.raises(ConfigError, match='contact'):
        config_mod.parse({'safety': {'contact_limit_n': 30}})
    with pytest.raises(ConfigError, match='tool_mass_kg'):
        config_mod.parse({'ft_sensor': {'type': 'axia80', 'host': 'x', 'tare_q_deg': TARE, 'tool_mass_kg': None},
                          'safety': {'contact_limit_n': 30}})
    with pytest.raises(ConfigError, match='tare_q_deg'):
        config_mod.parse({'ft_sensor': {'type': 'axia80', 'host': 'x'}, 'safety': {'contact_limit_nm': 2}})


# ---- guards ----

def far_guard(limit_rad):
    """A guard that trips when wrist 3 is more than limit_rad from where it started."""
    start = {}

    def guard(q):
        start.setdefault('q', q[5])
        d = abs(q[5] - start['q'])
        return Violation('clearance', {'clearance_m': 0.01, 'limit_m': 0.02, 'point': 'wrist',
                                       'obstacle': 'test box'}) if d > limit_rad else None
    return guard


def test_guards_check_the_measured_joints_and_every_target():
    cfg = config_mod.parse({'robot': {'dry_run': True}})
    layer = SafetyLayer(cfg.safety, cfg.robot.period_s, guards=[lambda q: Violation('clearance', {
        'clearance_m': 0.01, 'limit_m': 0.02}) if q[0] > 0.5 else None])
    q = np.zeros(6)
    assert layer.check_state(state(q)) is None and layer.check_command(q, q) is None
    q[0] = 0.51
    assert layer.check_state(state(q)).reason == 'clearance'
    assert layer.check_command(q, q).reason == 'clearance'
    assert '10 mm' in describe(layer.check_command(q, q))


class GuardedSine(ReplayBackend):
    def __init__(self, guard, **p):
        super().__init__(**p)
        self._guard = guard

    def guards(self):
        return [self._guard]


class Spy(ReplayBackend):
    """The sine, recording every observation it is given."""

    def __init__(self, **p):
        super().__init__(**p)
        self.seen: list[Observation] = []

    def infer(self, obs):
        self.seen.append(obs)
        return super().infer(obs)


class WindowFT(FTSensor):
    """Each tick reads 0, with window extremes -k .. +k for the k-th tick: the loop's window over
    several ticks must come out as the extremes of all of them."""

    def __init__(self):
        self.k = 0

    def connect(self): pass
    def close(self): pass

    def wrench(self):
        self.k += 1
        return np.zeros(6)

    def wrench_last(self):
        return np.zeros(6)

    def window_range(self):
        return -np.full(6, float(self.k)), np.full(6, float(self.k))


def run_loop(tmp_path, backend, *, shadow=False, ft=None, seconds=1.0, **cfg_over):
    raw = {'robot': {'dry_run': True}, 'cameras': CAMS, **cfg_over}
    cfg = config_mod.parse(raw)
    cams = build_cameras(cfg.cameras)
    for c in cams.values():
        c.start()
    try:
        arm = SimArm(cfg.robot)
        loop = ControlLoop(cfg, arm, NoGripper(), cams, backend, backend.connect(), ft, shadow=shadow)
        rec = EpisodeRecorder(tmp_path / 'ep', cams, cfg.logging)
        rec.start({'test': True})
        result = loop.run_episode('test', rec, seconds)
        rec.finish({})
    finally:
        for c in cams.values():
            c.stop()
    return result, np.load(rec.dir / TICKS), arm


def test_a_backends_guard_stops_the_episode(tmp_path):
    result, ticks, _ = run_loop(tmp_path, GuardedSine(far_guard(np.deg2rad(2.0)), **SINE), seconds=5)
    assert result.end_reason == 'safety' and result.detail['violation'] == 'clearance'
    assert np.rad2deg(np.ptp(ticks['q'][:, 5])) < 3.0          # stopped near the 2 deg it allowed


def test_shadow_mode_sends_nothing_but_records_what_it_would_have(tmp_path):
    result, ticks, _ = run_loop(tmp_path, ReplayBackend(**SINE), shadow=True, seconds=1.5)
    assert result.end_reason == 'timeout'
    assert (ticks['mode'] == Mode.SERVO).sum() > 100
    assert np.ptp(ticks['q'], axis=0).max() == 0.0             # the arm never moved
    cmd = ticks['q_cmd'][~np.isnan(ticks['q_cmd'][:, 0])]
    assert np.rad2deg(np.ptp(cmd[:, 5])) > 2.0                 # ... while the sine was commanded


def test_observations_carry_the_held_flag_qd_and_the_ft_window(tmp_path):
    # watchdog_max_s under the gap between chunks: the arm holds every cycle (a timing warning), so
    # each observation after the first follows a hold.
    backend = Spy(**SINE)
    ft = WindowFT()
    result, ticks, _ = run_loop(tmp_path, backend, ft=ft, seconds=2.5, safety={'watchdog_max_s': 0.3})
    seen = backend.seen
    assert len(seen) >= 3 and result.holds >= 1
    assert seen[0].held is False and any(o.held for o in seen[1:])
    assert all(o.qd is not None and o.qd.shape == (6,) for o in seen)
    # The window spans every tick since the previous observation: its max is the latest tick's k.
    gaps = [b.ft_max[0] - a.ft_max[0] for a, b in zip(seen, seen[1:])]
    assert min(gaps) > 5 and all(np.array_equal(o.ft_min, -o.ft_max) for o in seen)
    assert ticks['ft_max'].shape[1] == 6 and np.nanmax(ticks['ft_max'][:, 0]) > 10


# ---- registration ----

def test_backends_by_name_or_by_module_path():
    assert backend_class('replay') is ReplayBackend
    assert backend_class('ur5vla.policy.replay:ReplayBackend') is ReplayBackend
    b = build_backend({'backend': 'ur5vla.policy.replay:ReplayBackend', 'action_hz': 10})
    assert isinstance(b, ReplayBackend)
    with pytest.raises(ValueError, match='unknown'):
        backend_class('nope')
    with pytest.raises(ValueError, match='not a PolicyBackend'):
        backend_class('ur5vla.types:Frame')
    with pytest.raises(ValueError, match='has no'):
        backend_class('ur5vla.policy.replay:Nope')
    assert not backend_class('replay').needs_prompt and not backend_class('door').needs_prompt


def test_the_door_policy_files_parse_and_build():
    cfg = config_mod.load('configs/door.yaml', 'configs/policy/door_rl.yaml')
    assert cfg.control.refill_fraction == 0.5 and cfg.control.crossfade_steps == 0
    assert cfg.control.max_episode_s == 55 and not cfg.robot.compliance.enabled
    assert cfg.safety.contact_limit_n is None and cfg.safety.contact_limit_nm is None
    assert cfg.safety.workspace_min_m == [-0.9, -0.9, -0.05] and 'base2' not in cfg.cameras
    assert cfg.safety.joint_min_deg[3:] == [-360] * 3 and cfg.safety.joint_max_deg[3:] == [360] * 3
    layer = SafetyLayer(cfg.safety, cfg.robot.period_s)
    for q in (cfg.robot.start_poses['printer_view'], cfg.ft_sensor.tare_q_deg):
        assert layer.check_command(np.deg2rad(q), np.deg2rad(q)) is None
    b = build_backend(cfg.policy)
    assert set(b.eyes) == {'wrist', 'base'} and b.eyes['wrist'].cfg.fuse and not b.eyes['base'].cfg.fuse


# ---- the door backend ----

def cyan_image(box=None):
    img = np.full((480, 640, 3), 90, np.uint8)
    if box is not None:
        x0, y0, x1, y1 = box
        img[y0:y1, x0:x1] = (77, 204, 224)              # the handle's cyan
    return img


def test_the_handle_is_the_largest_cyan_blob_and_cut_off_blobs_are_flagged():
    from ur5vla.policy.door import HandleDetectorConfig, find_handle
    cfg = HandleDetectorConfig()
    assert find_handle(cyan_image(), cfg) is None
    u, v, px, edge = find_handle(cyan_image((300, 200, 320, 260)), cfg)
    assert (u, v) == pytest.approx((309.5, 229.5)) and px == 20 * 60 and not edge
    assert find_handle(cyan_image((0, 200, 20, 260)), cfg)[3]                  # at the left edge
    assert find_handle(cyan_image((300, 200, 304, 204)), cfg) is None          # too small


class StubPolicy:
    iter = 7

    def __init__(self, *a, **k):
        self.action = np.zeros(7)

    def act(self, x):
        assert x.shape == (69,) and np.all(np.isfinite(x))
        return self.action


class StubCamera:
    """A started camera, as far as _backend_context asks: its intrinsics."""

    def __init__(self, intrinsics):
        self._intrinsics = intrinsics

    def intrinsics(self):
        return self._intrinsics


@pytest.fixture
def door(monkeypatch, tmp_path):
    pytest.importorskip('torch', reason='the door backend runs from a venv with torch (.venv-lerobot)')
    import ur5vla.policy.door as door_mod
    real = door_mod.load_runtime

    def load(path):
        rt = real(path)
        rt.Policy = StubPolicy
        return rt
    monkeypatch.setattr(door_mod, 'load_runtime', load)
    ckpt = tmp_path / 'ckpt.pt'
    ckpt.write_bytes(b'stub')
    cfg = config_mod.load('configs/door.yaml', 'configs/policy/door_rl.yaml')
    params = {k: v for k, v in cfg.policy.items() if k != 'backend'}
    params.update(runtime=str(RUNTIME), checkpoint=str(ckpt), time_scale=1.0)   # whatever the live file's run speed
    b = door_mod.DoorBackend(**params)
    b.attach(_backend_context(cfg, {'wrist': StubCamera(CameraIntrinsics(607.3008, 607.1533, 324.5818, 233.7083, 640, 480)),
                                    'base': StubCamera(CameraIntrinsics(515.33, 514.68, 308.67, 239.0, 640, 480))}))
    info = b.connect()
    b.reset()
    return b, info


def door_point(RT, printer, deg):
    """The handle's centre, in base, with the door open `deg`."""
    hx, hy = RT.HINGE
    th = -math.radians(deg)                             # the door opens about -z
    h = RT.HANDLE_LOCAL
    local = [hx + math.cos(th) * (h[0] - hx) - math.sin(th) * (h[1] - hy),
             hy + math.sin(th) * (h[0] - hx) + math.cos(th) * (h[1] - hy), h[2]]
    return printer.to_base(np.array(local))


def project(T, intr, p):
    pc = np.linalg.inv(T) @ np.r_[p, 1.0]
    return intr.fx * pc[0] / pc[2] + intr.cx, intr.fy * pc[1] / pc[2] + intr.cy


def obs_at(q, t=10.0, gripper=0.012, held=False, rgb=None, seq=0):
    return Observation({'wrist': Frame(cyan_image() if rgb is None else rgb, None, t - 0.03, seq)},
                       np.asarray(q, float).copy(), gripper, None, '', t, np.zeros(6), qd=np.zeros(6),
                       ft_min=np.zeros(6), ft_max=np.zeros(6), held=held)


@needs_runtime
def test_door_chunks_run_from_the_last_target_to_the_new_one_and_hold(door):
    b, info = door
    assert info.chunk_len == 4 and info.action_dt == pytest.approx(0.1) and info.cameras == ['wrist', 'base']
    assert info.metadata['checkpoint_iter'] == 7 and len(info.metadata['runtime_sha256']) == 64
    b.policy.action = np.array([1.0, 0, 0, 0, 0, 0, 1.0])     # +x at full speed, gripper shut
    c1 = b.infer(obs_at(PRINTER_VIEW, t=10.0))
    assert c1.q_targets.shape == (4, 6) and c1.dt == pytest.approx(0.1)
    np.testing.assert_allclose(c1.q_targets[0], PRINTER_VIEW)          # starts where the arm is
    np.testing.assert_allclose(c1.q_targets[2], c1.q_targets[1])       # then held, not extrapolated
    np.testing.assert_allclose(c1.gripper, 1.0)
    step = np.abs(c1.q_targets[1] - c1.q_targets[0]).max()
    assert 0 < step <= math.radians(120) * 0.1 + 1e-9                  # the runtime's joint speed cap
    c2 = b.infer(obs_at(PRINTER_VIEW, t=10.1, seq=1))
    np.testing.assert_allclose(c2.q_targets[0], c1.q_targets[1])      # continues from its own target
    assert c2.info['x'].shape == (69,) and c2.info['look'] == {'wrist': {'seq': 1, 'found': False}}


@needs_runtime
def test_a_door_step_starts_when_its_chunk_lands_at_the_commanded_speed(door):
    from ur5vla.control.chunks import ChunkBuffer
    b, _ = door
    b.policy.action = np.array([1.0, 0, 0, 0, 0, 0, 1.0])
    landed, tick = 10.012, 0.008
    b.now = lambda: landed
    chunk = b.infer(obs_at(PRINTER_VIEW, t=10.0))
    buf = ChunkBuffer(tick, crossfade_steps=0)
    buf.reset(PRINTER_VIEW, 0.0)
    assert buf.merge(chunk, landed, buf.resets).accepted
    first, _ = buf.sample(landed)
    second, _ = buf.sample(landed + tick)
    np.testing.assert_allclose(first, PRINTER_VIEW, atol=1e-12)
    commanded = (chunk.q_targets[1] - chunk.q_targets[0]) * tick / chunk.dt
    assert np.abs(commanded).max() > 0
    np.testing.assert_allclose(second - first, commanded, atol=1e-12)


@needs_runtime
def test_after_a_hold_the_chain_restarts_from_the_measured_joints(door):
    b, _ = door
    b.policy.action = np.array([1.0, 0, 0, 0, 0, 0, -1.0])
    b.infer(obs_at(PRINTER_VIEW, t=1.0))
    b.infer(obs_at(PRINTER_VIEW, t=1.1, seq=1))
    c = b.infer(obs_at(PRINTER_VIEW, t=1.2, seq=2, held=True))
    np.testing.assert_allclose(c.q_targets[0], PRINTER_VIEW)


G_CMD, LAST_ACTION = 30, slice(32, 39)      # the policy's inputs: its gripper command and its last action


@needs_runtime
def test_a_refused_step_is_forgotten(door):
    b, _ = door
    first = np.array([1.0, 0, 0, 0, 0, 0, 1.0])         # +x, gripper shut
    b.policy.action = first
    c1 = b.infer(obs_at(PRINTER_VIEW, t=1.0))
    b.policy.action = np.array([0, 1.0, 0, 0, 0, 0, -1.0])     # +y, gripper open: the loop refuses it
    c2 = b.infer(obs_at(PRINTER_VIEW, t=1.1, seq=1))
    assert np.abs(c2.q_targets[1] - c1.q_targets[1]).max() > 1e-3
    b.chunk_refused()
    b.policy.action = first
    c3 = b.infer(obs_at(PRINTER_VIEW, t=1.2, seq=2))
    np.testing.assert_allclose(c3.info['x'][LAST_ACTION], first)
    assert c3.info['x'][G_CMD] == 1.0
    np.testing.assert_allclose(c3.q_targets[0], c1.q_targets[1])      # on from the last target the arm got


@needs_runtime
def test_the_gripper_reading_maps_onto_the_policys_closure(door):
    b, _ = door
    assert b.closure(0.012) == 0.0 and b.closure(0.906) == pytest.approx(0.98)
    assert b.closure(0.0) == 0.0 and b.closure(1.0) <= 1.0


def handle_box(b, q):
    """Where the shut door's handle appears in the wrist image at joints q: a box around it."""
    eye = b.eyes['wrist']
    u, v = project(b.camera_pose(eye, q), eye.intr, b.printer.handle_seen)
    assert 20 < u < 620 and 20 < v < 460
    return int(u) - 8, int(v) - 14, int(u) + 9, int(v) + 15


@needs_runtime
def test_a_handle_seen_on_its_circle_is_taken_and_one_off_it_is_not(door):
    b, _ = door
    box = handle_box(b, PRINTER_VIEW)
    c = b.infer(obs_at(PRINTER_VIEW, rgb=cyan_image(box)))
    look = c.info['look']['wrist']
    assert look['found'] and look['accepted'] and look['off_circle_m'] < 0.005
    assert abs(c.info['door_deg']) < 2.0 and c.info['handle_age_s'] == pytest.approx(0.03)
    # The same blob seen from a different pose: its ray misses the circle -> rejected.
    q = PRINTER_VIEW + np.deg2rad([8, 0, 0, 0, 0, 0])
    c = b.infer(obs_at(q, t=10.1, rgb=cyan_image(box), seq=1))
    assert c.info['look']['wrist']['found'] and not c.info['look']['wrist']['accepted']


@needs_runtime
def test_slow_motion_stretches_the_steps_and_the_policys_clock(door):
    b, _ = door
    b.cfg.time_scale = 2.0
    b.policy.action = np.array([1.0, 0, 0, 0, 0, 0, 0])
    c = b.infer(obs_at(PRINTER_VIEW, t=10.0, rgb=cyan_image(handle_box(b, PRINTER_VIEW))))
    assert c.dt == pytest.approx(0.2)
    assert c.info['handle_age_s'] == pytest.approx(0.03)         # in host seconds, for the log
    assert c.info['x'][44] == pytest.approx(0.015 / 3)           # half that on the policy's clock
    step = np.abs(c.q_targets[1] - c.q_targets[0]).max()
    assert step <= math.radians(120) * 0.1 + 1e-9                # the same step, over twice the time
    with pytest.raises(ConfigError, match='time_scale'):
        type(b.cfg)(**{**vars(b.cfg), 'time_scale': 0.5})


@needs_runtime
def test_success_is_the_door_seen_open_for_the_hold_time(door):
    b, _ = door
    b.infer(obs_at(PRINTER_VIEW, t=0.0))
    open_95 = door_point(b.RT, b.printer, 95)

    def seen(t):                                        # a fused sighting, as _look makes one
        b.observer.add_detection(open_95, b.clock(t))
        b._t_known = t
    seen(0.05)
    b.infer(obs_at(PRINTER_VIEW, t=0.1, seq=1))
    assert b.door_deg == pytest.approx(95, abs=0.1)
    seen(0.55)
    b.infer(obs_at(PRINTER_VIEW, t=0.6, seq=2))
    seen(1.15)
    with pytest.raises(PolicyDone, match='success'):
        b.infer(obs_at(PRINTER_VIEW, t=1.2, seq=3))


@needs_runtime
def test_a_stale_door_angle_cannot_succeed(door):
    b, _ = door
    b.infer(obs_at(PRINTER_VIEW, t=0.0))
    b.observer.add_detection(door_point(b.RT, b.printer, 95), b.clock(0.05))
    b._t_known = 0.05
    b.infer(obs_at(PRINTER_VIEW, t=0.1, seq=1))
    for k, t in enumerate((0.6, 1.2, 1.8, 2.4)):        # 95 deg, but last seen at 0.05 s
        c = b.infer(obs_at(PRINTER_VIEW, t=t, seq=2 + k))
    assert c.info['door_deg'] == pytest.approx(95, abs=0.1) and c.info['door_age_s'] == pytest.approx(2.35)
    lo, hi = c.info['door_band_deg']
    assert (lo, hi) == (0.0, 120.0)                     # 95 +- 50 x 2.35, within 0 .. 120


@needs_runtime
def test_the_clearance_guard_uses_the_door_angle_last_seen(door, monkeypatch):
    b, _ = door
    assert b.guards() == [b.clearance_guard]
    assert b.clearance_guard(PRINTER_VIEW) is None                     # 0.83 m from the printer
    seen = {}

    def near(q, printer, door_deg):
        seen['door'] = door_deg
        return 0.012
    monkeypatch.setattr(b.RT, 'watchdog_clearance', near)
    b._door, b.now = (33.0, 100.0), lambda: 100.0
    v = b.clearance_guard(PRINTER_VIEW)
    assert v.reason == 'clearance' and v.detail['clearance_m'] == 0.012 and seen['door'] == 33.0
    assert '12 mm' in describe(v)


@needs_runtime
@pytest.mark.parametrize('vector', [True, False], ids=['angles-at-once', 'one-angle-a-call'])
def test_the_guard_checks_every_angle_the_door_may_have_reached(door, monkeypatch, vector):
    b, _ = door
    assert b._vector_guard                              # the runtime takes an array of door angles
    calls = []

    def glass_near_past_50(q, printer, door_deg):       # the arm is clear unless the door is past 50 deg
        a = np.atleast_1d(np.asarray(door_deg, dtype=float))
        calls.append(a)
        return 0.01 if a.max() > 50 else 0.3
    monkeypatch.setattr(b.RT, 'watchdog_clearance', glass_near_past_50)
    b._vector_guard = vector
    b._door = (33.0, 100.0)
    b.now = lambda: 100.02                              # seen just now: 33 +- 1 deg
    assert b.clearance_guard(PRINTER_VIEW) is None
    b.now = lambda: 100.5                               # half a second ago: 8 .. 58 deg
    calls.clear()
    v = b.clearance_guard(PRINTER_VIEW)
    assert v.reason == 'clearance' and v.detail['door_band_deg'] == [8.0, 58.0]
    angles = np.concatenate(calls)
    assert angles.min() == pytest.approx(8) and angles.max() == pytest.approx(58)
    if vector:                                          # one call, every degree
        assert len(calls) == 1 and len(angles) == 51
    else:                                               # at most 5 calls
        assert len(calls) <= 5
    b.cfg.door_rate_deg_s = None                        # no rate: the whole range once stale
    assert b.door_band(33.0, 0.4) == (33.0, 33.0) and b.door_band(33.0, 0.6) == (0.0, 120.0)


@needs_runtime
def test_the_real_clearance_takes_the_worst_angle_of_the_band():
    from ur5vla.policy.door import load_runtime
    RT = load_runtime(RUNTIME)
    pr = RT.PrinterPose.nominal()
    angles = np.linspace(0, 120, 61)
    assert RT.watchdog_clearance(PRINTER_VIEW, pr, angles) == pytest.approx(
        min(RT.watchdog_clearance(PRINTER_VIEW, pr, float(a)) for a in angles))


@needs_runtime
@pytest.mark.parametrize('missing, key', [('camera_poses', 'calibration'), ('intrinsics', 'intrinsics')])
def test_a_policy_camera_without_a_pose_or_intrinsics_names_the_run_config_key(door, missing, key):
    b, _ = door
    ctx = b.ctx
    fresh = type(b)(**{**b.cfg.__dict__, 'cameras': b.cfg.cameras})
    setattr(ctx, missing, {k: v for k, v in getattr(ctx, missing).items() if k != 'wrist'})
    fresh.attach(ctx)
    with pytest.raises(ConfigError, match=f'cameras.wrist.{key}'):
        fresh.connect()


@needs_runtime
def test_the_base_camera_is_logged_but_not_fused_while_its_pose_is_an_estimate(door):
    b, _ = door
    base = b.eyes['base']
    assert not base.on_arm and not base.pose.calibrated
    q = PRINTER_VIEW
    u, v = project(base.pose.T_base_cam, base.intr, b.printer.handle_seen)
    img = cyan_image((int(u) - 3, int(v) - 6, int(u) + 4, int(v) + 7))
    img[200:260, 0:30] = (77, 204, 224)                 # a bigger cyan thing at the edge: not the handle
    obs = obs_at(q, t=10.0)
    obs.images['base'] = Frame(img, None, 9.97, 0)
    c = b.infer(obs)
    look = c.info['look']['base']
    assert look['candidates'] == 2 and look['accepted'] and not look['fused']
    assert look['off_circle_m'] < 0.005 and abs(look['u'] - u) < 1.5
    assert b.detections == 0 and base.accepted == 1     # the policy wasn't told
    # Fusing a camera whose pose is an estimate is refused.
    from ur5vla.policy.door import DoorBackend
    params = dict(vars(b.cfg))
    params['cameras'] = {**b.cfg.cameras, 'base': {**b.cfg.cameras['base'], 'fuse': True}}
    b2 = DoorBackend(**params)
    b2.attach(b.ctx)
    with pytest.raises(ConfigError, match='estimate'):
        b2.connect()


def test_a_fixed_cameras_pose_file_round_trips(tmp_path):
    from ur5vla.perception.handeye import CalibrationError, FixedCamera, HandEye, load_camera_pose
    T = np.eye(4)
    T[:3, 3] = [0.1, -0.2, 1.0]
    p = FixedCamera(T, 'base', calibrated=False, note='by eye').save(tmp_path / 'base.yaml')
    got = load_camera_pose(p)
    assert isinstance(got, FixedCamera) and got.camera == 'base' and not got.calibrated
    np.testing.assert_allclose(got.T_base_cam, T)
    assert isinstance(load_camera_pose('configs/calibration/wrist_handeye.yaml'), HandEye)
    (tmp_path / 'bad.yaml').write_text('camera: x\n')
    with pytest.raises(CalibrationError, match='neither'):
        load_camera_pose(tmp_path / 'bad.yaml')


@needs_runtime
def test_policy_check_step_prints_what_the_door_backend_made_of_each_look(door):
    from ur5vla.cli import door_estimates
    b, _ = door

    def look(q, t, seq, rgb):
        o = obs_at(q, t=t, rgb=rgb, seq=seq)
        return door_estimates(b, o, b.infer(o).info)

    lines = look(PRINTER_VIEW, 10.0, 0, cyan_image())
    assert 'not seen yet, so the shut door from the printer: line' in lines[0]
    assert lines[1:3] == ['wrist: no cyan blob', 'base: no new frame']
    assert lines[3].startswith("F/T without the tool's weight: F (")
    assert lines[4].startswith('gripper closure 0.00.  arm to printer ')
    assert '(the guard stops under 20 mm)' in lines[4]

    box = handle_box(b, PRINTER_VIEW)
    lines = look(PRINTER_VIEW, 10.1, 1, cyan_image(box))
    assert abs(float(lines[0].split()[1])) < 2.0 and 'last seen 0.03 s before' in lines[0]
    assert lines[1].startswith('wrist: ') and lines[1].endswith(": taken")
    assert float(lines[1].split(' mm off')[0].rsplit(', ', 1)[1]) < 5.0

    lines = look(PRINTER_VIEW + np.deg2rad([8, 0, 0, 0, 0, 0]), 10.2, 2, cyan_image(box))
    assert ': rejected, ' in lines[1] and 'last seen 0.13 s before' in lines[0]
