"""Locating the printer from AprilTags on its case, against synthetic ground truth.

A true printer pose, true tag poses on its case and a true wrist hand-eye are chosen here; the
camera's view of each tag is synthesised from them (as a TagPose, or as a rendered image run through
the real detector); register then locate must give the printer pose back, and a printer moved
between the two must be found where it moved to. The hand-eye is built here, not read from
configs/calibration (which git ignores), so the tests do not depend on the cell's files.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from ur5vla import cli, collect, printer_tag
from ur5vla.perception import tags
from ur5vla.perception.handeye import HandEye, invert, transform
from ur5vla.printer_tag import Observation, RegisteredTag, Registration
from ur5vla.robot import ik
from ur5vla.robot.kinematics import fk
from ur5vla.types import CameraIntrinsics, Frame, RobotState

pytest.importorskip('cv2', reason='perception needs OpenCV (the `cameras` extra)')

TCP = np.array([0.0, 0.0, 0.2147])
LOOK = np.deg2rad([-9.23, -110.53, -37.24, -122.27, 90.0, -9.23])
INTR = CameraIntrinsics(fx=607.3, fy=607.15, cx=324.58, cy=233.71, width=640, height=480)
T_FC = transform(ik.rotvec_to_rot([0.0, np.deg2rad(4.0), 0.0]), [0.05, 0.0, 0.04])
HANDEYE = HandEye(T_FC, 'wrist')
TABLE_Z = -0.0123
PRINTER = printer_tag.pose_matrix(0.9435, -0.2238, TABLE_Z, math.radians(173.0))
# Two tags on different faces: one flat on the lid, one on a side face standing up and turned 30 deg.
T_PT = {
    3: transform(np.eye(3), [-0.10, 0.05, 0.30]),
    7: transform(ik.rotvec_to_rot([0.0, 0.0, np.deg2rad(30)]) @ ik.rotvec_to_rot([np.pi / 2, 0.0, 0.0]),
                 [0.05, -0.20, 0.15]),
}


def view_poses(centre, n=8):
    """Reachable arm poses looking at a point."""
    qs, seed = [], LOOK.copy()
    for p, R in collect.orbit_poses(np.asarray(centre), 0.35):
        q = ik.solve(p, R, seed, TCP)
        if q is not None:
            qs.append(q)
            seed = q
        if len(qs) >= n:
            break
    return qs


def corners_of(T_cam_tag, size_m=0.0362, intr=INTR):
    """The pixels a tag at T_cam_tag puts its corners at."""
    px, _ = cv2.projectPoints(tags.TagLayout({0: (0.0, 0.0)}, size_m).corners_3d(0),
                              cv2.Rodrigues(T_cam_tag[:3, :3])[0], T_cam_tag[:3, 3], intr.matrix, intr.dist)
    return px.reshape(4, 2)


def see(qs, printer, noise_m=0.0, seed=0, tag_ids=(3, 7), T_pt=T_PT):
    """What the camera would report of each tag from each pose (one view each), ignoring whether it is
    in frame. Noise moves the tag before its corners are projected."""
    rng = np.random.default_rng(seed)
    out = []
    for view, q in enumerate(qs):
        T_cb = invert(fk(q) @ T_FC)
        for i in tag_ids:
            T = T_cb @ printer @ T_pt[i]
            T = transform(T[:3, :3], T[:3, 3] + (rng.normal(0, noise_m, 3) if noise_m else 0.0))
            out.append(Observation(q, i, corners_of(T), INTR, T, 0.3, view))
    return out


@pytest.fixture(scope='module')
def poses():
    qs = view_poses(PRINTER[:3, 3] + [0, 0, 0.1])
    assert len(qs) >= 4, 'only a few orbit poses are reachable'
    return qs


def register(poses, **kw):
    return printer_tag.register(see(poses, PRINTER, **kw), HANDEYE, PRINTER, 0.0362)


def errors(got, truth):
    dyaw = (got.yaw_deg - math.degrees(printer_tag.yaw_of(truth)) + 180) % 360 - 180
    return (math.hypot(got.x - truth[0, 3], got.y - truth[1, 3]) * 1000, abs(dyaw))


class TestRoundTrip:
    def test_register_recovers_each_tag_in_the_printer_frame(self, poses):
        reg = register(poses)
        for i, T in T_PT.items():
            assert np.allclose(reg.tags[i].T_printer_tag, T, atol=1e-9)
            assert reg.tags[i].reproj_px < 1e-6 and reg.tags[i].views == len(poses)
        assert reg.table_z_m == pytest.approx(TABLE_Z)

    def test_locate_gives_the_printer_pose_back(self, poses):
        got = printer_tag.locate(see(poses, PRINTER), HANDEYE, register(poses))
        assert errors(got, PRINTER) < (1e-6, 1e-6)
        assert got.ok and got.tilt_deg < 1e-6 and abs(got.z_offset_mm) < 1e-6 and got.reproj_px < 1e-6
        assert got.tags == (3, 7) and got.sightings == 2 * len(poses)

    def test_a_moved_printer_is_found_where_it_moved_to(self, poses):
        moved = printer_tag.pose_matrix(0.9435 + 0.03, -0.2238 - 0.02, TABLE_Z, math.radians(173.0 - 5.0))
        got = printer_tag.locate(see(view_poses(moved[:3, 3]), moved), HANDEYE, register(poses))
        assert got.x == pytest.approx(moved[0, 3], abs=1e-6)
        assert got.y == pytest.approx(moved[1, 3], abs=1e-6)
        assert got.yaw_deg == pytest.approx(168.0, abs=1e-4)

    def test_one_tag_alone_is_enough(self, poses):
        reg = register(poses)
        got = printer_tag.locate(see(poses, PRINTER, tag_ids=(7,)), HANDEYE, reg)
        assert errors(got, PRINTER) < (1e-6, 1e-6) and got.tags == (7,)

    def test_noise_averages_down_and_shows_in_the_spread(self, poses):
        reg = register(poses)
        got = printer_tag.locate(see(poses, PRINTER, noise_m=0.003, seed=4), HANDEYE, reg)
        mm, deg = errors(got, PRINTER)
        assert 0.1 < got.spread_mm < 8 and mm < 4 and deg < 1.5

    def test_registration_survives_the_file(self, poses, tmp_path):
        reg = register(poses)
        back = Registration.load(reg.save(tmp_path / 'printer_tag' / 'registration.json'))
        assert back.tag_size_m == reg.tag_size_m and back.printer == reg.printer
        assert all(np.allclose(back.tags[i].T_printer_tag, reg.tags[i].T_printer_tag) for i in T_PT)
        assert back.tags[7].views == reg.tags[7].views
        got = printer_tag.locate(see(poses, PRINTER), HANDEYE, back)
        assert errors(got, PRINTER) < (1e-6, 1e-6)

    def test_a_garbage_registration_file_is_an_error_not_a_pose(self, tmp_path):
        (tmp_path / 'r.json').write_text('{"T_printer_tag": {}}')
        with pytest.raises(tags.TagError):
            Registration.load(tmp_path / 'r.json')


class TestBadDetections:
    def test_a_tilted_result_is_flagged(self, poses):
        reg = register(poses)
        tilt = transform(ik.rotvec_to_rot([np.deg2rad(6), 0.0, 0.0]), [0, 0, 0])
        bad = [Observation(o.q, o.tag_id, corners_of(o.T_cam_tag @ tilt), INTR, o.T_cam_tag @ tilt,
                           o.reproj_px, o.view) for o in see(poses, PRINTER)]
        got = printer_tag.locate(bad, HANDEYE, reg)
        assert not got.ok and got.tilt_deg > printer_tag.MAX_TILT_DEG
        assert any('tilted' in p for p in got.problems)

    def test_a_result_off_the_table_height_is_flagged(self, poses):
        reg = register(poses)
        high = printer_tag.pose_matrix(PRINTER[0, 3], PRINTER[1, 3], TABLE_Z + 0.03, math.radians(173.0))
        got = printer_tag.locate(see(poses, high), HANDEYE, reg)
        assert not got.ok and got.z_offset_mm == pytest.approx(30.0, abs=1e-3)
        assert any('height they were registered at' in p for p in got.problems)

    def test_one_tag_that_moved_on_the_case_makes_the_estimates_disagree(self, poses):
        reg = register(poses)
        slipped = dict(T_PT)
        slipped[7] = transform(T_PT[7][:3, :3], T_PT[7][:3, 3] + [0.03, 0.0, 0.0])
        got = printer_tag.locate(see(poses, PRINTER, T_pt=slipped), HANDEYE, reg)
        assert not got.ok and got.spread_mm > printer_tag.MAX_SPREAD_MM / 2

    def test_no_registered_tag_in_view_is_an_error(self, poses):
        other = Registration({9: RegisteredTag(np.eye(4), 0.0, 1, 1, 0.0)}, 0.0362, TABLE_Z, (0, 0, 0))
        with pytest.raises(tags.TagError):
            printer_tag.locate(see(poses, PRINTER), HANDEYE, other)
        with pytest.raises(tags.TagError):
            printer_tag.register([], HANDEYE, PRINTER, 0.0362)


def render(T_cam_tag, tag_id, size_m=0.0362, px=200):
    """The image the camera would take of a tag: the marker warped by the tag's projected corners."""
    import cv2
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, tags.APRILTAG_36H11))
    marker = cv2.aruco.generateImageMarker(dic, tag_id, px)
    pad = px // 2
    sheet = np.full((px + 2 * pad,) * 2, 255, np.uint8)
    sheet[pad:pad + px, pad:pad + px] = marker
    src = np.float32([[pad, pad], [pad + px, pad], [pad + px, pad + px], [pad, pad + px]])
    corners = tags.TagLayout({tag_id: (0.0, 0.0)}, size_m).corners_3d(tag_id)
    cam = corners @ T_cam_tag[:3, :3].T + T_cam_tag[:3, 3]
    uv = np.float32([[INTR.fx * x / z + INTR.cx, INTR.fy * y / z + INTR.cy] for x, y, z in cam])
    H = cv2.getPerspectiveTransform(src, uv)
    out = cv2.warpPerspective(sheet, H, (INTR.width, INTR.height), borderValue=255)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)


def test_rendered_images_go_through_the_real_detector_to_the_printer_pose():
    """The whole chain from pixels: render, detect, register, then locate a printer that moved."""
    T_pt = transform(np.eye(3), [-0.10, 0.05, 0.0])     # the arm's orbit reaches a tag this low
    centre = PRINTER @ T_pt
    qs = view_poses(centre[:3, 3], n=6)

    def frames(printer, qs):
        out = []
        for q in qs:
            T_ct = invert(fk(q) @ T_FC) @ printer @ T_pt
            if T_ct[2, 3] > 0.05:
                out += printer_tag.observe(render(T_ct, 3), q, INTR, 0.0362)
        return out

    seen = frames(PRINTER, qs)
    assert len(seen) >= 3, 'the tag should be in frame from most orbit poses'
    reg = printer_tag.register(seen, HANDEYE, PRINTER, 0.0362)
    moved = printer_tag.pose_matrix(0.9435 + 0.02, -0.2238 + 0.01, TABLE_Z, math.radians(176.0))
    got = printer_tag.locate(frames(moved, view_poses((moved @ T_pt)[:3, 3], n=6)), HANDEYE, reg)
    mm, deg = errors(got, moved)
    # One flat tag 36 mm wide at ~30 cm: a few mm and a degree or two is what the planar ambiguity allows.
    assert mm < 6 and deg < 3, f'{mm:.1f} mm, {deg:.2f} deg'


# ---- the command, end to end: a stub arm and a stub wrist camera that renders the tag ----

CLI_CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'door.yaml'
CLI_POLICY = Path(__file__).resolve().parents[1] / 'configs' / 'policy' / 'door_rl.yaml'
RUNTIME = Path('/home/omey/abhay_ws/robosimstudio-abhay/examples/10_ur5_cell/door_rl/door_policy_runtime.py')
needs_runtime = pytest.mark.skipif(not RUNTIME.is_file(), reason='the RoboSimStudio door_rl runtime is not here')
CLI_INTR = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
CLI_TAG_M = 0.08
CLI_Q = np.deg2rad([-19.49, -42.49, -91.12, -72.28, 93.36, -3.33])     # printer_view
# the wrist camera: 6 cm off the flange, looking along the tool
CLI_HANDEYE = HandEye(transform(np.eye(3), [0.0, 0.06, 0.03]), 'wrist')


def _policy_printer():
    p = yaml.safe_load(CLI_POLICY.read_text())['printer']
    return p['x'], p['y'], p['yaw_deg']


class TagWorld:
    """Where the printer is; the tag rides on it. The tag sits 0.45 m in front of the wrist camera at
    printer_view, facing it, wherever the printer is at registration."""
    def __init__(self, T_base_printer):
        T_bc = CLI_HANDEYE.base_from_camera(CLI_Q)
        T_ct = transform(cv2.Rodrigues(np.array([np.pi, 0.0, 0.0]))[0], [0.01, -0.02, 0.45])
        self.T_printer_tag = invert(T_base_printer) @ T_bc @ T_ct
        self.T_base_printer = T_base_printer
        self.blank = False

    def image(self, q):
        if self.blank:
            return np.full((480, 640, 3), 255, np.uint8)
        T_ct = invert(CLI_HANDEYE.base_from_camera(q)) @ self.T_base_printer @ self.T_printer_tag
        rvec, _ = cv2.Rodrigues(T_ct[:3, :3])
        corners = tags.TagLayout({0: (0.0, 0.0)}, CLI_TAG_M).corners_3d(0)
        px, _ = cv2.projectPoints(corners, rvec, T_ct[:3, 3], CLI_INTR.matrix, CLI_INTR.dist)
        dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, tags.APRILTAG_36H11))
        n = 240
        marker = cv2.aruco.generateImageMarker(dic, 0, n)
        # the marker image includes the black border: map its outer square onto the tag's corners
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]),
                                        px.reshape(4, 2).astype(np.float32))
        img = cv2.warpPerspective(marker, H, (640, 480), borderValue=255)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


class WristCamera:
    def __init__(self, world):
        self.world, self.seq = world, 0

    def intrinsics(self):
        return CLI_INTR

    def latest(self):
        self.seq += 1
        return Frame(self.world.image(CLI_Q), None, 0.0, self.seq)


class StillArm:
    def connect(self, receive_only=False):
        assert receive_only, 'tag-printer takes no control of the arm without --views'

    def read_state(self):
        return RobotState(t=0.0, q=CLI_Q.copy(), qd=np.zeros(6), tcp_pose=np.zeros(6), wrench=None)

    def close(self):
        pass


def run_tag_printer(monkeypatch, tmp_path, world, argv):
    handeye_file = CLI_HANDEYE.save(tmp_path / 'wrist_handeye.yaml')
    real_load = cli._load

    def load(args):
        cfg = real_load(args)
        cfg.logging.root = str(tmp_path / 'runs')       # never the real log directory
        return cfg

    monkeypatch.setattr(cli, '_load', load)
    monkeypatch.setattr(cli, '_start_cameras', lambda cfg, names, **kw: {'wrist': WristCamera(world)})
    monkeypatch.setattr(cli, '_stop_cameras', lambda cams: None)
    monkeypatch.setattr(cli, 'make_arm', lambda cfg: StillArm())
    args = cli.build_parser().parse_args(['tag-printer', *argv, '-c', str(CLI_CONFIG), '-p', str(CLI_POLICY),
                                          '--handeye', str(handeye_file), '--frames', '3'])
    return args.fn(args)


def _printer_line(out):
    """x, y, yaw_deg from the `printer:` line the command prints for the policy file."""
    line = next(ln for ln in out.splitlines() if ln.startswith('printer:'))
    p = yaml.safe_load(line)['printer']
    return p['x'], p['y'], p['yaw_deg']


@needs_runtime
def test_the_command_registers_then_finds_a_moved_printer(monkeypatch, tmp_path, capsys):
    from ur5vla.policy.door import load_runtime
    x, y, yaw = _policy_printer()
    z = float(load_runtime(str(RUNTIME)).NOMINAL_ORIGIN[2])
    world = TagWorld(printer_tag.pose_matrix(x, y, z, math.radians(yaw)))
    assert run_tag_printer(monkeypatch, tmp_path, world, ['register', '--tag-size', str(CLI_TAG_M)]) == 0, \
        capsys.readouterr()
    assert (tmp_path / 'runs' / 'printer_tag' / 'registration.json').is_file()
    capsys.readouterr()

    moved = (x + 0.015, y - 0.010, yaw + 1.5)
    world.T_base_printer = printer_tag.pose_matrix(moved[0], moved[1], z, math.radians(moved[2]))
    assert run_tag_printer(monkeypatch, tmp_path, world, ['locate']) == 0, capsys.readouterr()
    gx, gy, gyaw = _printer_line(capsys.readouterr().out)
    # 4 mm and 0.5 deg, not 2 mm and 0.3: this move is the worst one found. It lands 0.2 mm, 2.9 mm and
    # 0.35 deg off (before the level fit: 7.6 mm, 19.5 mm, 1.3 deg, and reported good), and 3.2 mm with
    # the tag's true pose in place of the registration, so it is the corners detected in this one image
    # (0.3 px RMS off a level printer at the true pose), not the fit or the registration.
    assert abs(gx - moved[0]) < 0.004 and abs(gy - moved[1]) < 0.004
    assert abs((gyaw - moved[2] + 180) % 360 - 180) < 0.5


# Printer moves after registration (mm, mm, deg), within the 4 cm and 6 deg the policy trained with.
SWEEP = [(0, 0, 1.5), (0, 0, -1.5), (20, 0, 0), (0, -20, 0), (-15, 10, -1.5), (30, -20, 3), (-25, 30, -4)]


@needs_runtime
def test_the_command_finds_the_printer_after_each_of_several_moves(monkeypatch, tmp_path, capsys):
    """One 80 mm tag, square on, 0.45 m from the camera, ~0.5 m from the printer origin: the case where
    the tag's own rotation is poorly seen and the lever to the printer origin multiplies it."""
    from ur5vla.policy.door import load_runtime
    x, y, yaw = _policy_printer()
    z = float(load_runtime(str(RUNTIME)).NOMINAL_ORIGIN[2])
    world = TagWorld(printer_tag.pose_matrix(x, y, z, math.radians(yaw)))
    assert run_tag_printer(monkeypatch, tmp_path, world, ['register', '--tag-size', str(CLI_TAG_M)]) == 0
    capsys.readouterr()
    found = []
    for dx, dy, dyaw in SWEEP:
        moved = (x + dx / 1000, y + dy / 1000, yaw + dyaw)
        world.T_base_printer = printer_tag.pose_matrix(moved[0], moved[1], z, math.radians(moved[2]))
        rc = run_tag_printer(monkeypatch, tmp_path, world, ['locate'])
        out = capsys.readouterr().out
        if rc != 0:
            found.append(f'{(dx, dy, dyaw)}: exit {rc}')
            continue
        gx, gy, gyaw = _printer_line(out)
        mm = math.hypot(gx - moved[0], gy - moved[1]) * 1000
        deg = abs((gyaw - moved[2] + 180) % 360 - 180)
        found.append(f'{(dx, dy, dyaw)}: {mm:.1f} mm, {deg:.2f} deg' + ('' if mm < 2 and deg < 0.2 else '  <--'))
    assert not any('<--' in f or 'exit' in f for f in found), '\n'.join(found)


@needs_runtime
def test_the_command_says_what_one_square_on_view_cannot_show(monkeypatch, tmp_path, capsys):
    from ur5vla.policy.door import load_runtime
    x, y, yaw = _policy_printer()
    world = TagWorld(printer_tag.pose_matrix(x, y, float(load_runtime(str(RUNTIME)).NOMINAL_ORIGIN[2]),
                                             math.radians(yaw)))
    assert run_tag_printer(monkeypatch, tmp_path, world, ['register', '--tag-size', str(CLI_TAG_M)]) == 0
    assert 'WARNING: tag 0 was seen from one view, nearly square on' in capsys.readouterr().err
    assert run_tag_printer(monkeypatch, tmp_path, world, ['locate']) == 0
    out = capsys.readouterr().out
    assert 'one tag from one view: nothing independent to check' in out
    assert 'registered from one view, square on' in out


def _q_seeing(point, T_base_cam, swing_deg, axis):
    """Joints that put the wrist camera at T_base_cam swung `swing_deg` about `axis` (base frame)
    through `point`, so it still looks at the point."""
    R = ik.rotvec_to_rot(np.asarray(axis, dtype=float) * math.radians(swing_deg))
    T_bc = transform(R @ T_base_cam[:3, :3], point + R @ (T_base_cam[:3, 3] - point))
    T_bf = T_bc @ invert(CLI_HANDEYE.T_flange_cam)
    q = ik.solve(T_bf[:3, 3], T_bf[:3, :3], CLI_Q, np.zeros(3))
    assert q is not None
    return q


def test_registering_from_three_views_pins_the_tilt_one_square_on_view_misses():
    """From one square-on view the registration gets the tag's tilt wrong, and locating from another arm
    pose inherits it; two more views from 20-25 deg to the side pin it."""
    world = TagWorld(printer_tag.pose_matrix(0.9273, -0.1937, -0.0173, math.radians(178.26)))
    # registered with the printer moved from where the tag faces the camera exactly (the moved printer of
    # test_the_command_registers_then_finds_a_moved_printer): there one frame's solve of the tag is 1.8 deg out
    world.T_base_printer = printer_tag.pose_matrix(0.9273 + 0.015, -0.1937 - 0.010, -0.0173, math.radians(179.76))
    T_true, T_bc = world.T_printer_tag, CLI_HANDEYE.base_from_camera(CLI_Q)
    tag = (world.T_base_printer @ T_true)[:3, 3]

    def seen(*qs):
        return [o for v, q in enumerate(qs)
                for o in printer_tag.observe(world.image(q), q, CLI_INTR, CLI_TAG_M, view=v)]

    def tilt_error(reg):
        R = reg.tags[0].T_printer_tag[:3, :3].T @ T_true[:3, :3]
        return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))

    one = printer_tag.register(seen(CLI_Q), CLI_HANDEYE, world.T_base_printer, CLI_TAG_M)
    sides = (_q_seeing(tag, T_bc, 25, [0, 0, 1]), _q_seeing(tag, T_bc, -20, T_bc[:3, 0]))
    three = printer_tag.register(seen(CLI_Q, *sides), CLI_HANDEYE, world.T_base_printer, CLI_TAG_M)
    assert one.tags[0].face_on_one_view and tilt_error(one) > 1.0
    assert not three.tags[0].face_on_one_view and three.tags[0].views == 3 and tilt_error(three) < 0.5
    elsewhere = seen(_q_seeing(tag, T_bc, 12, [0, 0, 1]))
    for reg, limit in ((one, None), (three, 2.5)):
        got = printer_tag.locate(elsewhere, CLI_HANDEYE, reg)
        mm = math.hypot(got.x - world.T_base_printer[0, 3], got.y - world.T_base_printer[1, 3]) * 1000
        if limit is None:
            assert mm > 3.5, 'the one-view registration should show its error from another pose'
        else:
            assert mm < limit, f'{mm:.1f} mm'


def test_the_command_says_so_when_no_tag_is_seen(monkeypatch, tmp_path, capsys):
    world = TagWorld(printer_tag.pose_matrix(0.9, -0.2, 0.0, math.pi))
    reg = printer_tag.register(printer_tag.observe(world.image(CLI_Q), CLI_Q, CLI_INTR, CLI_TAG_M), CLI_HANDEYE,
                               world.T_base_printer, CLI_TAG_M)
    reg.save(tmp_path / 'runs' / 'printer_tag' / 'registration.json')
    world.blank = True
    assert run_tag_printer(monkeypatch, tmp_path, world, ['locate']) == 1
    assert 'no tag seen' in capsys.readouterr().err


@needs_runtime
def test_register_refuses_to_guess_the_tag_size(monkeypatch, tmp_path):
    world = TagWorld(printer_tag.pose_matrix(0.9, -0.2, 0.0, math.pi))
    with pytest.raises(SystemExit, match='--tag-size'):
        run_tag_printer(monkeypatch, tmp_path, world, ['register'])
    assert not (tmp_path / 'runs' / 'printer_tag' / 'registration.json').exists()
