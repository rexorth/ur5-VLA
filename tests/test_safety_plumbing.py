"""What the control loop and its safety layer do for any backend: the F/T sensor's window extremes, the
contact-force stop on the tool-weight-compensated wrench, backend guards in the SafetyLayer, shadow mode,
the held flag, `package.module:Class` backends, the printer-door policy file, and the commands that
need the door backend's printer model. The loop runs a stand-in backend (the sine replay)."""

import numpy as np
import pytest

from ur5vla import cli, config as config_mod
from ur5vla.cameras import build_cameras
from ur5vla.config import ConfigError, FTSensorConfig
from ur5vla.control import ControlLoop, Mode
from ur5vla.control.safety import SafetyLayer, Violation, describe
from ur5vla.policy import backend_class, build_backend
from ur5vla.policy.replay import ReplayBackend
from ur5vla.recording import TICKS, EpisodeRecorder
from ur5vla.robot import NoGripper, SimArm
from ur5vla.robot.axia80 import AxiaFTSensor
from ur5vla.robot.ft_sensor import FTSensor, ToolWeight
from ur5vla.types import Observation, RobotState

from rss_door import needs_door, runtime

TARE = [0.0, -90.0, -90.0, -90.0, 90.0, 0.0]
COM = [0.0020, -0.0026, 0.0549]
PRINTER_VIEW = np.deg2rad([-19.49, -42.49, -91.12, -72.28, 93.36, -3.33])
SINE = {'action_hz': 15, 'chunk_len': 15, 'camera_map': {'base': 'base'}}
CAMS = {'base': {'type': 'synthetic', 'fps': 30}}


def state(q, ft=None, ft_min=None, ft_max=None) -> RobotState:
    z = np.zeros(6)
    return RobotState(0.0, np.asarray(q, float), z, z, z, ft=None if ft is None else np.asarray(ft, float),
                      ft_min=None if ft_min is None else np.asarray(ft_min, float),
                      ft_max=None if ft_max is None else np.asarray(ft_max, float))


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


@needs_door
def test_tool_weight_matches_the_policy_runtimes():
    rt = runtime().ToolWeight(np.deg2rad(TARE), 1.324, COM)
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
    assert not backend_class('replay').needs_prompt


@pytest.mark.parametrize('command', ['locate-printer', 'tag-printer register'])
def test_a_printer_command_without_the_door_backend_says_which_policy_file(command, tmp_path):
    cell = tmp_path / 'cell.yaml'
    cell.write_text('robot: {dry_run: true}\n')
    pol = tmp_path / 'p.yaml'
    pol.write_text('backend: replay\naction_hz: 15\ncamera_map: {}\n')
    argv = {'locate-printer': ['locate-printer'], 'tag-printer register': ['tag-printer', 'register', '--tag-size', '0.08']}
    with pytest.raises(SystemExit, match='-p configs/policy/door_rl.yaml'):
        cli.main([*argv[command], '-c', str(cell), '-p', str(pol)])


def test_a_missing_backend_file_is_named_not_mistaken_for_a_missing_policy_file(tmp_path, capsys):
    cell = tmp_path / 'cell.yaml'
    cell.write_text('robot: {dry_run: true}\n')
    pol = tmp_path / 'p.yaml'
    missing = tmp_path / 'nope' / 'door_backend.py'
    pol.write_text(f'backend: {missing}:DoorBackend\nprinter: {{x: 0.9, y: 0.0, yaw_deg: 180}}\n')
    with pytest.raises(SystemExit) as e:
        cli.main(['locate-printer', '-c', str(cell), '-p', str(pol)])
    assert str(e.value) == f'policy.backend: no file {missing}'


@needs_door
def test_the_door_policy_file_parses_and_builds():
    cfg = config_mod.load('configs/door.yaml', 'configs/policy/door_rl.yaml')
    assert cfg.control.refill_fraction == 0.5 and cfg.control.crossfade_steps == 0
    assert cfg.control.max_episode_s > 0 and not cfg.robot.compliance.enabled
    assert cfg.safety.contact_limit_n is None and cfg.safety.contact_limit_nm is None
    assert cfg.safety.workspace_min_m == [-0.9, -0.9, -0.05] and 'base2' not in cfg.cameras
    assert cfg.safety.joint_min_deg[3:] == [-360] * 3 and cfg.safety.joint_max_deg[3:] == [360] * 3
    layer = SafetyLayer(cfg.safety, cfg.robot.period_s)
    for q in (cfg.robot.start_poses['printer_view'], cfg.ft_sensor.tare_q_deg):
        assert layer.check_command(np.deg2rad(q), np.deg2rad(q)) is None
    b = build_backend(cfg.policy)
    assert set(b.cfg.cameras) == {'wrist', 'base'}
    assert set(cfg.policy['printer']) == {'x', 'y', 'yaw_deg'}
    assert all(isinstance(v, float) for v in cfg.policy['printer'].values())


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
