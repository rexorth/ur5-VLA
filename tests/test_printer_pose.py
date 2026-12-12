import math
from pathlib import Path

import numpy as np
import pytest

from ur5vla import cli, printer_pose
from ur5vla import config as config_mod
from ur5vla.policy.door import load_runtime
from ur5vla.robot import SimArm
from ur5vla.robot.ik import solve

RUNTIME = Path('/home/omey/abhay_ws/robosimstudio-abhay/examples/10_ur5_cell/door_rl/door_policy_runtime.py')
needs_runtime = pytest.mark.skipif(not RUNTIME.is_file(), reason='the RoboSimStudio door_rl runtime is not here')
pytestmark = needs_runtime

POSE = (0.9435, -0.2238, math.radians(173.0))
SEED = np.deg2rad([-19.49, -42.49, -91.12, -72.28, 93.36, -3.33])
ORDER = ['door_top_hinge', 'door_top_handle', 'door_bottom_handle', 'door_bottom_hinge',
         'handle_front', 'handle_top']
POLICY = f'backend: door\nruntime: {RUNTIME}\nprinter: {{x: 0.9179, y: -0.1958, yaw_deg: 171.43}}\n'


@pytest.fixture(scope='module')
def rt():
    return load_runtime(RUNTIME)


@pytest.fixture(scope='module')
def model(rt):
    return printer_pose.touch_model(rt)


def pose_of(rt, x=POSE[0], y=POSE[1], yaw=POSE[2]):
    return rt.PrinterPose(np.array([x, y, rt.NOMINAL_ORIGIN[2]]), yaw)


def touched(rt, model, pose=None, noise_mm=0.0, seed=0):
    pose = pose or pose_of(rt)
    rng = np.random.default_rng(seed)
    return {t.label: pose.to_base(np.asarray(t.local))[None] + rng.normal(0, noise_mm / 1000, (1, 3))
            for t in model}


def test_each_touch_names_the_face_that_touches_and_what_it_pins(rt, model):
    assert [t.label for t in model] == ORDER
    by = {t.label: t for t in model}
    assert [by[k].side_m for k in ORDER] == [printer_pose.TOP] * 5 + [printer_pose.BOTTOM]
    assert [by[k].axes for k in ORDER] == ['xyz'] * 4 + ['xy', 'z']
    assert [by[k].pitch_deg for k in ORDER] == [printer_pose.POINTED_DOWN] * 5 + [printer_pose.LEVEL]
    np.testing.assert_allclose(by['handle_front'].local, rt.HANDLE_LOCAL + [0.014, 0, 0])
    np.testing.assert_allclose(by['handle_top'].local, rt.HANDLE_LOCAL + [0, 0, 0.025])


def test_a_pose_comes_back_from_noisy_touches(rt, model):
    got = printer_pose.fit(touched(rt, model, noise_mm=1.0), model)
    assert math.hypot(got.x - POSE[0], got.y - POSE[1]) < 0.0015
    assert abs(got.yaw_deg - 173.0) < 0.3
    assert abs(got.z - rt.NOMINAL_ORIGIN[2]) < 0.0015
    assert max(got.residual_mm.values()) < 4


def test_the_fitted_pose_puts_the_model_where_the_touches_were(rt, model):
    got = printer_pose.fit(touched(rt, model), model)
    fed = rt.PrinterPose(np.array([got.x, got.y, got.z]), got.yaw)
    for t in model:
        np.testing.assert_allclose(fed.to_base(np.asarray(t.local)), pose_of(rt).to_base(np.asarray(t.local)),
                                   atol=1e-9)


def test_a_moved_handle_is_reported_as_an_offset_and_leaves_the_door_fit_alone(rt, model):
    base = printer_pose.fit(touched(rt, model), model)
    pose = pose_of(rt)
    shift = np.array([0.004, -0.010, 0.003])
    points = touched(rt, model)
    for label, any_height in (('handle_front', [0, 0, 0.015]), ('handle_top', [0, 0, 0])):
        local = np.asarray(next(t for t in model if t.label == label).local) + shift + any_height
        points[label] = pose.to_base(local)[None]
    got = printer_pose.fit(points, model)
    np.testing.assert_allclose(got.handle_offset_printer_mm, shift * 1000, atol=1e-6)
    assert (got.x, got.y, got.yaw) == pytest.approx((base.x, base.y, base.yaw), abs=1e-9)
    anchored = rt.PrinterPose(np.array([*got.origin_xy_from_handle, got.z]), got.yaw)
    np.testing.assert_allclose(anchored.to_base(rt.HANDLE_LOCAL)[:2],
                               pose.to_base(rt.HANDLE_LOCAL + shift)[:2], atol=1e-9)


def test_a_handle_touch_counts_only_the_coordinates_it_pins(rt, model):
    pose = pose_of(rt)
    points = touched(rt, model)
    by = {t.label: np.asarray(t.local) for t in model}
    points['handle_front'] = pose.to_base(by['handle_front'] + [0, 0, 0.020])[None]
    points['handle_top'] = pose.to_base(by['handle_top'] + [0.010, -0.010, 0])[None]
    got = printer_pose.fit(points, model)
    assert got.residual_mm['handle_front'] == pytest.approx(0, abs=1e-6)
    assert got.residual_mm['handle_top'] == pytest.approx(0, abs=1e-6)


def test_swapped_corner_labels_leave_large_residuals(rt, model):
    points = touched(rt, model)
    points['door_top_hinge'], points['door_top_handle'] = points['door_top_handle'], points['door_top_hinge']
    assert max(printer_pose.fit(points, model).residual_mm.values()) > 50


def tool_rotation(into, pitch_deg=0.0, roll_deg=0.0, turn_deg=0.0):
    """A tool pointing along `into` (horizontal) turned left by turn_deg, raised by pitch_deg, and
    rolled by roll_deg; at zero, the camera side (flange -y) points straight up."""
    h = math.radians(math.degrees(math.atan2(into[1], into[0])) + turn_deg)
    p, r = math.radians(pitch_deg), math.radians(roll_deg)
    z = np.array([math.cos(p) * math.cos(h), math.cos(p) * math.sin(h), math.sin(p)])
    up = np.array([0, 0, 1.0]) - z[2] * z
    up /= np.linalg.norm(up)
    camera_side = math.cos(r) * up + math.sin(r) * np.cross(z, up)
    y = -camera_side
    return np.column_stack([np.cross(y, z), y, z])


def configs_for(rt, model, tilt=None, tip=printer_pose.TIP_M):
    """Joint configurations putting each touch's spot on its model point, square to the door with the
    camera up, pointed 30 deg down or level as the touch asks, or at tilt[label] = (pitch, roll, turn)."""
    pose = pose_of(rt)
    into = pose.to_base(np.zeros(3)) - pose.to_base(np.array([1.0, 0, 0]))
    qs, seed = {}, SEED
    for t in model:
        R = tool_rotation(into, *(tilt or {}).get(t.label, (-30.0 if t.pitch_deg == printer_pose.POINTED_DOWN else 0.0, 0, 0)))
        q = solve(pose.to_base(np.asarray(t.local)), R, seed, np.array([0, t.side_m, tip]),
                  pos_tol_m=1e-7, rot_tol_rad=1e-7, max_iters=500)
        assert q is not None, f'no IK for {t.label}'
        qs[t.label] = [q]
        seed = q
    return qs


def test_tool_angles_reads_back_pitch_roll_and_heading(rt, model):
    qs = configs_for(rt, model, tilt={'door_top_hinge': (4.0, -7.0, 3.0)})
    pitch, roll, heading = printer_pose.tool_angles(qs['door_top_hinge'][0])
    fitted = printer_pose.fit(touched(rt, model), model)
    assert (pitch, roll, fitted.turn_deg(heading)) == pytest.approx((4.0, -7.0, 3.0), abs=1e-3)


def test_the_top_face_is_on_the_camera_side(rt, model):
    q = configs_for(rt, model)['handle_top'][0]
    assert printer_pose.tool_angles(q)[:2] == pytest.approx((0, 0), abs=1e-3)
    height = {side: printer_pose.spot_points([q], side, printer_pose.TIP_M)[0, 2]
              for side in (printer_pose.TOP, printer_pose.MIDDLE, printer_pose.BOTTOM)}
    assert height[printer_pose.TOP] - height[printer_pose.MIDDLE] == pytest.approx(0.01375, abs=1e-6)
    assert height[printer_pose.MIDDLE] - height[printer_pose.BOTTOM] == pytest.approx(0.01375, abs=1e-6)


HANDEYE = Path(__file__).resolve().parents[1] / 'configs' / 'calibration' / 'wrist_handeye.yaml'


@pytest.mark.skipif(not HANDEYE.is_file(), reason='no wrist hand-eye calibration here')
def test_the_calibrated_wrist_camera_is_on_the_side_tool_angles_calls_the_camera_side():
    import yaml
    camera_in_flange = np.asarray(yaml.safe_load(HANDEYE.read_text())['T_flange_cam'])[:3, 3]
    assert camera_in_flange[1] < -0.03 and abs(camera_in_flange[0]) < 0.01


def _keys(script):
    items = iter(script)

    def next_key(timeout):
        item = next(items)
        if callable(item):
            item()
            return None
        return item
    return next_key


def cfg_for(tmp_path):
    return config_mod.parse({'robot': {'dry_run': True}, 'logging': {'root': str(tmp_path / 'logs')}})


def script_for(arm, qs, order=ORDER):
    script = []
    for label in order:
        for q in qs[label]:
            script += [lambda q=q: arm.move_j(q, 1, 1), '\n']
        script.append('d')
    return script


def test_the_touch_loop_fits_the_pose_the_fingertip_faces_were_put_on(tmp_path, rt, model, capsys):
    cfg = cfg_for(tmp_path)
    arm = SimArm(cfg.robot)
    taken = cli._record_touches(cfg, arm, _keys(script_for(arm, configs_for(rt, model))), model, live=False)
    assert [label for label, _ in taken] == ORDER
    assert 'point 1: pitch -30.0  roll   +0.0 deg' in capsys.readouterr().out
    got = printer_pose.locate(taken, model, printer_pose.TIP_M)
    assert math.hypot(got.x - POSE[0], got.y - POSE[1]) < 0.0005
    assert abs(got.yaw_deg - 173.0) < 0.05
    assert max(got.residual_mm.values()) < 0.5


def test_a_target_with_no_touch_is_asked_again(tmp_path, rt, model, capsys):
    cfg = cfg_for(tmp_path)
    arm = SimArm(cfg.robot)
    qs = configs_for(rt, model)
    script = ['d']
    for label in ORDER:
        script += [lambda q=qs[label][0]: arm.move_j(q, 1, 1), '\n', 'd']
    taken = cli._record_touches(cfg, arm, _keys(script), model, live=False)
    assert [label for label, _ in taken] == ORDER
    assert 'no touch recorded here' in capsys.readouterr().out


@pytest.mark.parametrize('quit_at', [0, 3, 12])
def test_quit_returns_nothing(tmp_path, rt, model, quit_at):
    cfg = cfg_for(tmp_path)
    arm = SimArm(cfg.robot)
    script = script_for(arm, configs_for(rt, model))[:quit_at] + ['q']
    assert cli._record_touches(cfg, arm, _keys(script), model, live=False) is None
    assert not arm.in_freedrive
    assert not (tmp_path / 'logs').exists()


def _report(tmp_path, model, touches_q, capsys):
    result = printer_pose.locate(touches_q, model, printer_pose.TIP_M)
    path = printer_pose.save_record(tmp_path / f'r{len(list(tmp_path.iterdir()))}', touches_q,
                                    {'length_m': printer_pose.TIP_M, 'source': 'test'}, model, result)
    policy, cell = tmp_path / 'policy.yaml', tmp_path / 'cell.yaml'
    policy.write_text(POLICY)
    cell.write_text('robot: {dry_run: true}\n')
    assert cli.main(['locate-printer', '-c', str(cell), '-p', str(policy), '--record', str(path)]) == 0
    assert policy.read_text() == POLICY
    return result, capsys.readouterr().out


def test_a_saved_record_recomputes_to_the_same_line(tmp_path, rt, model, capsys):
    cfg = cfg_for(tmp_path)
    arm = SimArm(cfg.robot)
    taken = cli._record_touches(cfg, arm, _keys(script_for(arm, configs_for(rt, model))), model, live=False)
    capsys.readouterr()
    result, out = _report(tmp_path, model, taken, capsys)
    assert printer_pose.printer_line(result.x, result.y, result.yaw_deg) in out
    assert 'inside the range' in out and 'change from the policy file' in out
    assert 'CHECK THE TOUCHES' not in out


def test_a_record_with_a_corner_out_of_order_says_to_check_the_touches(tmp_path, rt, model, capsys):
    good = [(label, qs[0]) for label, qs in configs_for(rt, model).items()]
    swapped = [('door_top_handle' if label == 'door_top_hinge' else
                'door_top_hinge' if label == 'door_top_handle' else label, q) for label, q in good]
    mirrored = [({'door_top_hinge': 'door_top_handle', 'door_top_handle': 'door_top_hinge',
                  'door_bottom_hinge': 'door_bottom_handle', 'door_bottom_handle': 'door_bottom_hinge'}
                 .get(label, label), q) for label, q in good]
    for touches_q, warned in ((good, False), (swapped, True), (mirrored, True)):
        assert ('CHECK THE TOUCHES' in _report(tmp_path, model, touches_q, capsys)[1]) == warned


@pytest.mark.parametrize('tilt, warned', [
    ({'door_top_handle': (-12.0, -4.0, 4.0), 'door_bottom_hinge': (-55.0, 4.0, -4.0), 'handle_top': (4.0, 0, 40.0)},
     None),
    ({'door_bottom_hinge': (3.0, 0, 0)}, 'door_bottom_hinge: pitch +3 deg, outside -60 to -10'),
    ({'handle_top': (-8.0, 0, 0)}, 'handle_top: pitch -8 deg, outside -5 to 5'),
    ({'door_top_hinge': (-30.0, 7.0, 0)}, 'door_top_hinge: roll +7 deg, so the camera was not on top'),
    ({'handle_front': (-30.0, 0, 12.0)}, 'handle_front: turned +12 deg from square to the door'),
])
def test_a_tool_off_level_camera_up_or_square_says_to_check_the_touches(tmp_path, rt, model, capsys, tilt, warned):
    touches_q = [(label, qs[0]) for label, qs in configs_for(rt, model, tilt=tilt).items()]
    out = _report(tmp_path, model, touches_q, capsys)[1]
    if warned is None:
        assert 'CHECK THE TOUCHES' not in out
    else:
        assert warned in out
