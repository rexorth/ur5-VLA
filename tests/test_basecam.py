"""The base camera's eye-to-hand calibration, against synthetic ground truth.

Pick a true T_base_cam and T_flange_tag, synthesise what the camera would see of the tag from a set
of arm poses (projecting the tag's corners with real intrinsics, adding pixel noise, and solving the
pose from them as the command does), and require both transforms back. A wrong calibration does not
fail, it just makes every fused handle sighting miss, so the ground truth is the only real test.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('cv2', reason='perception needs OpenCV (the `cameras` extra)')
import cv2  # noqa: E402

from ur5vla import cli  # noqa: E402
from ur5vla.perception import basecam, tags  # noqa: E402
from ur5vla.perception.handeye import CalibrationError, FixedCamera, invert, transform  # noqa: E402
from rss_door import door_module, needs_door  # noqa: E402
from ur5vla.robot.kinematics import fk  # noqa: E402
from ur5vla.types import CameraIntrinsics, Frame  # noqa: E402

INTR = CameraIntrinsics(fx=514.7, fy=514.7, cx=308.7, cy=240.0, width=640, height=480)
LAYOUT = tags.TagLayout({0: (0.0, 0.0)}, 0.13)
LOOK = np.deg2rad([-9.23, -110.53, -37.24, -122.27, 90.0, -9.23])


def ground_truth():
    """A camera 1.4 m from the tool looking at it, and the tag fixed on the flange so that it faces
    the camera at the mean pose (so the views are all visible, as a real run's are)."""
    G0 = fk(LOOK)
    tag_pos = G0[:3, 3]
    cam_pos = tag_pos + np.array([1.4, 0.2, 0.3])
    z = (tag_pos - cam_pos) / np.linalg.norm(tag_pos - cam_pos)
    y = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, z) / np.linalg.norm(np.cross(y, z))
    y = np.cross(z, x)
    T_bc = transform(np.stack([x, y, z], axis=1), cam_pos)
    T_base_tag = T_bc @ transform(np.diag([1.0, -1.0, -1.0]), [0, 0, 0])
    T_base_tag[:3, 3] = tag_pos
    return T_bc, invert(G0) @ T_base_tag


T_BC, T_FT = ground_truth()


def views(n=14, seed=1, wrist_deg=25.0):
    """Joint sets with the wrists turned about different axes, plus some arm motion."""
    rng = np.random.default_rng(seed)
    d = rng.uniform(-1, 1, (n, 6)) * np.deg2rad([8, 6, 6, wrist_deg, wrist_deg, wrist_deg])
    return [LOOK + di for di in d]


def see(q, noise_px=0.0, rng=None, T_bc=None, T_ft=None):
    """The capture the camera and arm would make at joints q."""
    T_ct = invert(T_BC if T_bc is None else T_bc) @ fk(q) @ (T_FT if T_ft is None else T_ft)
    rvec, _ = cv2.Rodrigues(T_ct[:3, :3])
    px, _ = cv2.projectPoints(LAYOUT.corners_3d(0), rvec, T_ct[:3, 3], INTR.matrix, INTR.dist)
    px = px.reshape(4, 2)
    if noise_px:
        px = px + rng.normal(0, noise_px, px.shape)
    pose = tags.solve_pose({0: px}, LAYOUT, INTR, max_reproj_px=1e9)
    return basecam.Capture(np.asarray(q, float), pose, {0: px})


def captures(qs, noise_px=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return [see(q, noise_px, rng) for q in qs]


def pose_error(T, T_true):
    d = invert(T_true) @ T
    return (np.linalg.norm(d[:3, 3]) * 1000,
            np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1))))


class TestSolve:
    def test_recovers_both_transforms_from_clean_corners(self):
        fit = basecam.solve(captures(views()), LAYOUT, INTR)
        for T, true in ((fit.T_base_cam, T_BC), (fit.T_flange_tag, T_FT)):
            mm, deg = pose_error(T, true)
            assert mm < 0.5 and deg < 0.05
        assert fit.residuals.trans_rms_mm < 0.5 and fit.residuals.reproj_px < 0.05
        assert fit.verdict() == 'good'

    def test_recovers_them_through_pixel_noise(self):
        # 0.3 px of corner noise at 1.4 m is about 1 mm per corner, typical of a good detection.
        fit = basecam.solve(captures(views(), noise_px=0.3), LAYOUT, INTR)
        mm, deg = pose_error(fit.T_base_cam, T_BC)
        assert mm < 25 and deg < 1.0, (mm, deg)
        mm, deg = pose_error(fit.T_flange_tag, T_FT)
        assert mm < 10 and deg < 2.0, (mm, deg)
        assert fit.ok

    def test_the_reported_spread_is_honest_about_noise(self):
        quiet = basecam.solve(captures(views(), noise_px=0.2), LAYOUT, INTR).residuals.trans_rms_mm
        noisy = basecam.solve(captures(views(), noise_px=2.0), LAYOUT, INTR).residuals.trans_rms_mm
        assert noisy > 3 * quiet

    def test_a_loose_fit_is_not_ok(self):
        fit = basecam.solve(captures(views(), noise_px=12.0), LAYOUT, INTR)
        assert not fit.ok and 'TOO LOOSE' in fit.summary()

    def test_a_wrong_tag_size_shows_in_the_reprojection(self):
        caps = captures(views())
        wrong = tags.TagLayout({0: (0.0, 0.0)}, 0.10)
        # The poses were solved for 0.13 m; judged against a 0.10 m tag the corners no longer land.
        fit = basecam.solve(caps, wrong, INTR)
        assert fit.residuals.reproj_px > 1.0

    def test_refuses_too_few_views(self):
        with pytest.raises(CalibrationError, match='at least'):
            basecam.solve(captures(views(3)), LAYOUT, INTR)

    def test_refuses_pure_translations(self):
        # q2 + a, q3 + b, q4 - (a + b) keeps the flange's orientation and slides it.
        rng = np.random.default_rng(3)
        qs = []
        for _ in range(10):
            a, b = rng.uniform(-0.15, 0.15, 2)
            qs.append(LOOK + np.array([0, a, b, -(a + b), 0, 0]))
        assert max(np.linalg.norm(fk(q)[:3, :3] - fk(LOOK)[:3, :3]) for q in qs) < 1e-9
        with pytest.raises(CalibrationError, match='same wrist orientation'):
            basecam.solve(captures(qs), LAYOUT, INTR)

    def test_refuses_turns_about_one_axis(self):
        qs = [LOOK + np.array([0, 0, 0, 0, 0, a]) for a in np.linspace(-0.6, 0.6, 9)]
        with pytest.raises(CalibrationError, match='different axes|same axis'):
            basecam.solve(captures(qs), LAYOUT, INTR)


class TestRecord:
    def test_a_saved_record_recomputes_the_same_fit(self, tmp_path):
        caps = captures(views(), noise_px=0.3)
        fit = basecam.solve(caps, LAYOUT, INTR)
        path = basecam.save_record(tmp_path, caps, LAYOUT, INTR, 'base', fit)
        caps2, layout2, intr2, camera, _ = basecam.load_record(path)
        fit2 = basecam.solve(caps2, layout2, intr2)
        assert camera == 'base' and intr2 == INTR and layout2 == LAYOUT
        np.testing.assert_allclose(fit2.T_base_cam, fit.T_base_cam, atol=1e-9)
        np.testing.assert_allclose(fit2.T_flange_tag, fit.T_flange_tag, atol=1e-9)
        assert fit2.residuals == fit.residuals


class FakePrinter:
    """Stands in for the runtime's PrinterPose: a handle point, and a ray's miss of it."""
    def __init__(self, p):
        self.handle_seen = np.asarray(p, float)

    def handle_on_ray(self, origin, direction):
        v = self.handle_seen - origin
        miss = np.linalg.norm(v - (v @ direction) * direction)
        return self.handle_seen, float(miss)


@needs_door
class TestShutHandleCheck:
    def _image(self, T_bc, p):
        uv, _ = cv2.projectPoints(invert(T_bc)[:3, :3] @ p + invert(T_bc)[:3, 3], np.zeros(3), np.zeros(3),
                                  INTR.matrix, INTR.dist)
        u, v = uv.reshape(2)
        img = np.zeros((480, 640, 3), np.uint8)
        img[int(v) - 4:int(v) + 4, int(u) - 4:int(u) + 4] = (20, 160, 204)     # the handle's cyan: hue 198
        return img

    def _check(self, rgb, T):
        door = door_module()
        printer = FakePrinter(T_BC[:3, 3] + T_BC[:3, :3] @ [0.1, 0.05, 1.5])
        return printer, basecam.check_shut_handle(rgb, T, INTR, printer, door.DetectorConfig(),
                                                  door.find_blobs, door.ray_from)

    def test_the_true_pose_puts_the_handle_on_its_blob(self):
        printer = FakePrinter(T_BC[:3, 3] + T_BC[:3, :3] @ [0.1, 0.05, 1.5])
        _, check = self._check(self._image(T_BC, printer.handle_seen), T_BC)
        assert check.in_image and check.px_off < 1.0 and check.mm_off_circle < 5.0       # the blob is whole pixels

    def test_a_turned_camera_shows_up_in_pixels_and_millimetres(self):
        printer = FakePrinter(T_BC[:3, 3] + T_BC[:3, :3] @ [0.1, 0.05, 1.5])
        rgb = self._image(T_BC, printer.handle_seen)
        turned = T_BC @ transform(cv2.Rodrigues(np.array([0.0, np.deg2rad(4.0), 0.0]))[0], [0, 0, 0])
        _, check = self._check(rgb, turned)
        assert check.px_off > 20 and check.mm_off_circle > 60       # ~4 deg is ~100 mm at 1.5 m

    def test_no_blob_is_said_plainly(self):
        _, check = self._check(np.zeros((480, 640, 3), np.uint8), T_BC)
        assert check.blob is None and 'no cyan blob' in check.summary()


# ---- the command, end to end, with a stub camera and arm ----

def render(q, T_bc=T_BC):
    """The image the stub camera returns with the arm at q: the 36h11 tag, warped to where it projects."""
    T_ct = invert(T_bc) @ fk(q) @ T_FT
    rvec, _ = cv2.Rodrigues(T_ct[:3, :3])
    px, _ = cv2.projectPoints(LAYOUT.corners_3d(0), rvec, T_ct[:3, 3], INTR.matrix, INTR.dist)
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, tags.APRILTAG_36H11))
    n = 240
    marker = cv2.aruco.generateImageMarker(dic, 0, n)
    H = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [n, 0], [n, n], [0, n]]), px.reshape(4, 2).astype(np.float32))
    img = cv2.warpPerspective(marker, H, (640, 480), borderValue=255)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


class StubWorld:
    """One arm pose at a time, shared by the stub arm and the stub camera."""
    def __init__(self, qs):
        self.qs, self.i = list(qs), 0
        self.step_next = False      # set by an Enter: the next state read is the next pose

    @property
    def q(self):
        return self.qs[min(self.i, len(self.qs) - 1)]


class StubCamera:
    name = 'base'

    def __init__(self, world):
        self.world, self.automatic = world, False

    def intrinsics(self):
        return INTR

    def latest(self):
        return Frame(render(self.world.q), None, 0.0, 0)


class StubArm:
    def __init__(self, world):
        self.world = world

    def read_state(self):
        from ur5vla.types import RobotState
        if self.world.step_next:
            self.world.i, self.world.step_next = self.world.i + 1, False
        q = self.world.q
        return RobotState(t=0.0, q=q.copy(), qd=np.zeros(6), tcp_pose=np.zeros(6), wrench=None)

    def freedrive(self, on):
        pass

    def recover(self):
        return False

    def close(self):
        pass


def drive(monkeypatch, tmp_path, argv_extra, qs):
    """Run `ur5vla calibrate-basecam` with a stub arm and camera: Enter at each pose, then `d`. The stub
    steps to the next pose after each Enter, so every capture's joints and picture agree."""
    world = StubWorld(qs)
    script = ['\n'] * len(qs) + ['d']

    class Keys:
        """Puts the scripted keys through the real queue the command reads."""
        def __init__(self, bindings):
            self.bindings = bindings

        def __enter__(self):
            for k in script:
                self.bindings[k]()
            return self

        def __exit__(self, *a):
            return False

    real_points = cli._record_points

    def points(cfg, arm_, next_key, live, show=None, on_record=None):
        def stepping(timeout):
            k = next_key(timeout)
            world.step_next = world.step_next or k == '\n'
            return k
        return real_points(cfg, arm_, stepping, False, show, on_record)

    real_load = cli._load

    def load(args):
        cfg = real_load(args)
        cfg.logging.root = str(tmp_path / 'runs')       # never the real log directory
        return cfg

    monkeypatch.setattr(cli, '_load', load)
    monkeypatch.setattr(cli, '_start_cameras', lambda cfg, names, **kw: {'base': StubCamera(world)})
    monkeypatch.setattr(cli, '_stop_cameras', lambda cams: None)
    monkeypatch.setattr(cli, 'make_arm', lambda cfg: StubArm(world))
    monkeypatch.setattr(cli, '_connect_arm', lambda cfg, a: None)
    monkeypatch.setattr(cli, 'KeyListener', Keys)
    monkeypatch.setattr(cli.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr(cli, '_record_points', points)
    args = cli.build_parser().parse_args(
        ['calibrate-basecam', '-c', str(CONFIG), '--tag-size', '0.13', '-y', *argv_extra])
    return cli.cmd_calibrate_basecam(args)


CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'door.yaml'


class TestTheCommand:
    def _run(self, monkeypatch, tmp_path, extra=(), qs=None):
        monkeypatch.chdir(tmp_path)
        (tmp_path / 'configs' / 'calibration').mkdir(parents=True)
        return drive(monkeypatch, tmp_path, list(extra), qs if qs is not None else views(12))

    def test_a_dry_run_writes_a_fixed_camera_and_a_record(self, monkeypatch, tmp_path, capsys):
        assert self._run(monkeypatch, tmp_path) == 0, capsys.readouterr().out
        out = capsys.readouterr().out
        fc = FixedCamera.load(tmp_path / basecam_path())
        assert fc.calibrated and fc.camera == 'base' and fc.residuals.n == 12
        mm, deg = pose_error(fc.T_base_cam, T_BC)
        assert mm < 10 and deg < 0.5, (mm, deg)
        assert 'fuse: true' in out and 'max_off_circle_m: 0.02' in out
        (record,) = (tmp_path / 'runs' / 'basecam').glob('*.json')
        assert len(json.loads(record.read_text())['captures']) == 12

    def test_the_record_recomputes_the_same_file(self, monkeypatch, tmp_path):
        assert self._run(monkeypatch, tmp_path) == 0
        (record,) = (tmp_path / 'runs' / 'basecam').glob('*.json')
        again = tmp_path / 'again.yaml'
        args = cli.build_parser().parse_args(
            ['calibrate-basecam', '-c', str(CONFIG), '--record', str(record), '--out', str(again)])
        assert cli.cmd_calibrate_basecam(args) == 0
        a, b = (FixedCamera.load(p) for p in (tmp_path / basecam_path(), again))
        np.testing.assert_allclose(a.T_base_cam, b.T_base_cam, atol=1e-6)

    def test_it_will_not_overwrite_a_calibration(self, monkeypatch, tmp_path, capsys):
        monkeypatch.chdir(tmp_path)
        existing = tmp_path / 'configs' / 'calibration' / 'base_eye_to_hand.yaml'
        existing.parent.mkdir(parents=True)
        existing.write_text('mine')
        args = cli.build_parser().parse_args(['calibrate-basecam', '-c', str(CONFIG), '--tag-size', '0.13'])
        assert cli.cmd_calibrate_basecam(args) == 1
        assert existing.read_text() == 'mine' and 'already exists' in capsys.readouterr().err

    def test_degenerate_views_are_refused_and_nothing_is_written(self, monkeypatch, tmp_path, capsys):
        qs = [LOOK + np.array([0, 0, 0, 0, 0, a]) for a in np.linspace(-0.6, 0.6, 8)]
        assert self._run(monkeypatch, tmp_path, qs=qs) == 1
        assert 'NOT calibrated' in capsys.readouterr().out
        assert not (tmp_path / basecam_path()).exists()

    def test_a_loose_fit_goes_to_rejected(self, monkeypatch, tmp_path):
        monkeypatch.setattr(basecam, 'WARN_SPREAD_MM', 1e-6)
        assert self._run(monkeypatch, tmp_path) == 1
        assert not (tmp_path / basecam_path()).exists()
        assert (tmp_path / (basecam_path() + '.rejected')).exists()


def basecam_path():
    return cli.BASECAM_PATH


@needs_door
def test_the_handle_check_reads_its_printer_and_detector_from_the_door_policy_file(capsys):
    from types import SimpleNamespace

    from ur5vla import config as config_mod
    cfg = config_mod.load('configs/door.yaml', 'configs/policy/door_rl.yaml')
    cfg.cameras['base'].pop('calibration', None)         # compare with this calibration only
    p = cfg.policy['printer']
    pr = door_module().RT.PrinterPose.from_measured(p['x'], p['y'], np.deg2rad(p['yaw_deg']))
    rgb = TestShutHandleCheck()._image(T_BC, pr.handle_seen)
    cli._basecam_handle_check(cfg, 'base', SimpleNamespace(T_base_cam=T_BC), rgb, INTR)
    out = capsys.readouterr().out
    assert 'this calibration: ' in out and 'no cyan blob' not in out
    assert 'px away' in out
