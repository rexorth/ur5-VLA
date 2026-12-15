"""What a PolicyBackend is handed (BackendContext), and loading a backend from a file path."""

from __future__ import annotations

import sys
import textwrap

import numpy as np
import pytest

from ur5vla import config as config_mod
from ur5vla.cameras import build_camera
from ur5vla.cli import _backend_context
from ur5vla.config import ConfigError
from ur5vla.perception.handeye import FixedCamera, HandEye
from ur5vla.policy import PolicyBackend, backend_class, build_backend
from ur5vla.types import CameraIntrinsics, CameraPose

BACKEND_SRC = '''
from dataclasses import dataclass
from ur5vla.policy.base import PolicyBackend
from ur5vla.types import PolicyInfo

@dataclass
class Params:
    gain: float = 1.0

class FileBackend(PolicyBackend):
    def __init__(self, gain=2.0):
        self.params = Params(gain)
    def connect(self): return PolicyInfo(backend='file', chunk_len=1, action_dt=0.1, cameras=[])
    def infer(self, obs): raise NotImplementedError
    def reset(self): pass
    def close(self): pass

NotABackend = int
'''


@pytest.fixture
def backend_file(tmp_path):
    path = tmp_path / 'my_backend.py'
    path.write_text(BACKEND_SRC)
    yield path
    for name in [n for n in sys.modules if n.startswith('_ur5vla_backend_')]:
        del sys.modules[name]


def test_a_backend_loads_from_a_file_path_and_builds(backend_file):
    cls = backend_class(f'{backend_file}:FileBackend')
    assert issubclass(cls, PolicyBackend)
    backend = build_backend({'backend': f'{backend_file}:FileBackend', 'gain': 5.0})
    assert type(backend).__name__ == 'FileBackend' and backend.params.gain == 5.0


def test_the_same_path_gives_the_same_class(backend_file):
    assert backend_class(f'{backend_file}:FileBackend') is backend_class(f'{backend_file}:FileBackend')


def test_a_home_relative_path_is_expanded(backend_file, monkeypatch):
    monkeypatch.setenv('HOME', str(backend_file.parent))
    assert backend_class('~/my_backend.py:FileBackend').__name__ == 'FileBackend'


@pytest.mark.parametrize('target', ['my_backend.py:FileBackend', './my_backend.py:FileBackend'])
def test_a_relative_path_is_rejected(target):
    with pytest.raises(ValueError, match='absolute path'):
        backend_class(target)


def test_a_path_that_is_not_a_py_file_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='absolute path'):
        backend_class(f'{tmp_path}/backend.txt:FileBackend')


def test_a_missing_file_a_missing_class_and_a_non_backend_are_clear_errors(backend_file, tmp_path):
    with pytest.raises(ValueError, match='no file'):
        backend_class(f'{tmp_path}/nope.py:FileBackend')
    with pytest.raises(ValueError, match='has no Missing'):
        backend_class(f'{backend_file}:Missing')
    with pytest.raises(ValueError, match='not a PolicyBackend'):
        backend_class(f'{backend_file}:NotABackend')


# ---- the context the CLI builds ----

T_WRIST = np.eye(4)
T_WRIST[:3, 3] = [0.0, -0.05, 0.1]
T_BASE = np.eye(4)
T_BASE[:3, 3] = [1.0, 0.2, 0.5]
TARE = [-19.0, -42.0, -91.0, -72.0, 93.0, -3.0]


class Cam:
    def __init__(self, intrinsics=None):
        self._i = intrinsics

    def intrinsics(self):
        return self._i


@pytest.fixture
def files(tmp_path):
    return {'wrist': str(HandEye(T_WRIST, 'wrist').save(tmp_path / 'wrist.yaml')),
            'base': str(FixedCamera(T_BASE, 'base', calibrated=False).save(tmp_path / 'base.yaml'))}


def cfg_with(cameras, ft=None):
    raw = {'robot': {'dry_run': True},
           'cameras': {n: {'type': 'synthetic', **c} for n, c in cameras.items()}}
    if ft is not None:
        raw['ft_sensor'] = ft
    return config_mod.parse(raw)


def test_calibration_files_become_camera_poses(files):
    cfg = cfg_with({'wrist': {'calibration': files['wrist']}, 'base': {'calibration': files['base']}})
    ctx = _backend_context(cfg, {'wrist': Cam(), 'base': Cam()})
    wrist, base = ctx.camera_poses['wrist'], ctx.camera_poses['base']
    assert wrist.on_arm and wrist.calibrated and wrist.T_base_cam is None
    np.testing.assert_allclose(wrist.T_flange_cam, T_WRIST)
    assert not base.on_arm and not base.calibrated and base.T_flange_cam is None
    np.testing.assert_allclose(base.T_base_cam, T_BASE)
    assert wrist.source == files['wrist']


def test_a_camera_without_calibration_has_no_pose(files):
    cfg = cfg_with({'wrist': {'calibration': files['wrist']}, 'base': {}})
    assert set(_backend_context(cfg, {'wrist': Cam(), 'base': Cam()}).camera_poses) == {'wrist'}


def test_a_calibration_naming_another_camera_is_a_config_error(files):
    cfg = cfg_with({'base': {'calibration': files['wrist']}})
    with pytest.raises(ConfigError, match="calibrates camera 'wrist', not 'base'"):
        _backend_context(cfg, {'base': Cam()})


def test_a_missing_calibration_file_is_a_config_error(tmp_path):
    cfg = cfg_with({'wrist': {'calibration': str(tmp_path / 'nope.yaml')}})
    with pytest.raises(ConfigError, match='cameras.wrist.calibration'):
        _backend_context(cfg, {'wrist': Cam()})


def test_the_tare_arrives_in_radians_with_the_tool():
    cfg = cfg_with({}, {'type': 'axia80', 'host': '127.0.0.1', 'tare_q_deg': TARE,
                        'tool_mass_kg': 1.5, 'tool_com_m': [0.001, -0.002, 0.05]})
    ctx = _backend_context(cfg, {})
    np.testing.assert_allclose(ctx.ft_tare_q, np.deg2rad(TARE))
    assert ctx.tool_mass_kg == 1.5
    np.testing.assert_allclose(ctx.tool_com_m, [0.001, -0.002, 0.05])


def test_no_ft_sensor_leaves_the_tare_and_tool_unset():
    ctx = _backend_context(cfg_with({}, {'type': 'none'}), {})
    assert ctx.ft_tare_q is None and ctx.tool_mass_kg is None and ctx.tool_com_m is None


OVERRIDE = {'fx': 600.0, 'fy': 601.0, 'cx': 320.0, 'cy': 240.0, 'width': 640, 'height': 480}


def test_the_intrinsics_override_is_used_only_when_the_driver_reports_none():
    cfg = cfg_with({'a': {'intrinsics': OVERRIDE}, 'b': {'intrinsics': OVERRIDE}})
    real = CameraIntrinsics(500.0, 500.0, 300.0, 200.0, 640, 480)
    ctx = _backend_context(cfg, {'a': Cam(), 'b': Cam(real)})
    assert ctx.intrinsics['a'] == CameraIntrinsics(600.0, 601.0, 320.0, 240.0, 640, 480)
    assert ctx.intrinsics['b'] is real


def test_a_camera_with_no_intrinsics_anywhere_reports_none():
    assert _backend_context(cfg_with({'a': {}}), {'a': Cam()}).intrinsics == {'a': None}


def test_the_driver_never_receives_calibration_or_intrinsics():
    cam = build_camera('a', {'type': 'synthetic', 'calibration': '/x.yaml', 'intrinsics': OVERRIDE,
                             'width': 64, 'height': 48})
    assert cam.name == 'a'


def test_a_camera_pose_is_exactly_one_4x4_transform():
    with pytest.raises(ValueError, match='exactly one'):
        CameraPose()
    with pytest.raises(ValueError, match='exactly one'):
        CameraPose(T_flange_cam=np.eye(4), T_base_cam=np.eye(4))
    with pytest.raises(ValueError, match='4x4'):
        CameraPose(T_base_cam=np.eye(3))
