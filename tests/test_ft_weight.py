"""`ur5vla ft-weight`: the tool-weight fit (ft_weight.py) and the command that collects its readings."""

import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from ur5vla import cli, ft_weight
from ur5vla.robot import arm as arm_mod
from ur5vla.robot import ft_sensor

DRY_RUN = Path(__file__).parents[1] / 'configs' / 'dry_run.yaml'
TARE_Q = [0.0, -90.0, -90.0, -90.0, 90.0, 0.0]
MASS, COM = 1.324, [0.002, -0.0026, 0.0549]
BIAS = np.array([0.4, -0.3, 0.2, 0.02, -0.01, 0.03])


def noisy(q_deg, mass=MASS, com=COM, bias=BIAS, seed=0):
    rng = np.random.default_rng(seed)
    return ft_weight.model(q_deg, TARE_Q, mass, com, bias) + rng.normal(0, [0.3] * 3 + [0.01] * 3, (len(q_deg), 6))


def test_the_fit_recovers_mass_centre_and_offset():
    q = np.array(ft_weight.default_poses(TARE_Q))
    got = ft_weight.fit(q, noisy(q), TARE_Q)
    assert got.mass_kg == pytest.approx(MASS, abs=0.03)
    assert np.allclose(got.com_m, COM, atol=2e-3)
    assert np.allclose(got.bias, BIAS, atol=[0.3] * 3 + [0.02] * 3)
    assert got.cond_force < ft_weight.WARN_COND and got.cond_torque < ft_weight.WARN_COND


def test_the_fit_is_exact_without_noise():
    q = np.array(ft_weight.default_poses(TARE_Q))
    got = ft_weight.fit(q, ft_weight.model(q, TARE_Q, 0.9, [0.01, 0.02, -0.03], BIAS), TARE_Q)
    assert got.mass_kg == pytest.approx(0.9)
    assert np.allclose(got.com_m, [0.01, 0.02, -0.03])


def test_the_model_matches_the_runtimes():
    q = np.array(ft_weight.default_poses(TARE_Q))
    tool = ft_sensor.ToolWeight(TARE_Q, MASS, COM)
    assert np.allclose(ft_weight.model(q, TARE_Q, MASS, COM), [tool.offset(np.deg2rad(x)) for x in q])


def test_turning_only_wrist_3_is_refused():
    """Turning about the tool's axis, pointing down, leaves gravity in the flange's axes alone."""
    q = np.array([[0, -90, -90, -90, 90, w] for w in range(-180, 180, 30)], dtype=float)
    with pytest.raises(ft_weight.FitError, match='tilt'):
        ft_weight.fit(q, noisy(q), TARE_Q)


def test_two_distinct_orientations_are_refused():
    """Two tilts, however often read, differ along one direction only: the centre can't be told."""
    q = np.array([[0, -90, -90, -90, 90, 0], [0, -90, -90, -45, 90, 0]] * 4, dtype=float)
    with pytest.raises(ft_weight.FitError, match='two directions'):
        ft_weight.fit(q, noisy(q), TARE_Q)


def test_tilting_in_one_plane_is_enough():
    q = np.array([[0, -90, -90, w1, 90, 0] for w1 in range(-150, -29, 10)], dtype=float)
    got = ft_weight.fit(q, noisy(q), TARE_Q)
    assert got.mass_kg == pytest.approx(MASS, abs=0.1)


def test_too_few_poses_are_refused():
    q = np.array(ft_weight.default_poses(TARE_Q))[:3]
    with pytest.raises(ft_weight.FitError, match='at least'):
        ft_weight.fit(q, noisy(q), TARE_Q)


def test_a_sensor_that_reads_zero_is_refused():
    q = np.array(ft_weight.default_poses(TARE_Q))
    with pytest.raises(ft_weight.FitError, match='mass'):
        ft_weight.fit(q, np.zeros((len(q), 6)), TARE_Q)


def test_a_thin_pose_set_warns_about_its_conditioning():
    q = np.array(ft_weight.default_poses(TARE_Q))[:8]
    got = ft_weight.fit(q, noisy(q), TARE_Q)
    assert any('poses' in w for w in got.warnings(len(q)))


def test_the_report_gives_the_lines_to_paste_and_the_current_leftover():
    q = np.array(ft_weight.default_poses(TARE_Q))
    r = noisy(q, mass=1.0, com=[0, 0, 0.05], bias=np.zeros(6))
    text = ft_weight.report(q, r, TARE_Q, ft_weight.fit(q, r, TARE_Q), (MASS, COM))
    assert re.search(r'^tool_mass_kg: 1\.0\d\d$', text, re.M)
    assert re.search(r'^tool_com_m: \[[-\d., ]+\]$', text, re.M)
    assert 'current config' in text and 'refit (as pasted)' in text


def test_a_missing_or_old_tare_is_called_out():
    now = 1e6
    assert 'no tare record' in ft_weight.tare_note(None, TARE_Q, now)
    assert 'h ago' in ft_weight.tare_note({'q_deg': TARE_Q, 'time': now - 10 * 3600}, TARE_Q, now)
    assert ft_weight.tare_note({'q_deg': TARE_Q, 'time': now - 60}, TARE_Q, now) is None


# the command, in a dry run: the simulated arm, and a sensor that reads what gravity would make it read

class GravityFT(ft_sensor.SimFTSensor):
    def __init__(self, arm):
        self.arm, self.rng = arm, np.random.default_rng(1)

    def wrench(self):
        q = np.rad2deg(self.arm.read_state().q)
        return ft_weight.model(q[None], TARE_Q, MASS, COM, BIAS)[0] + self.rng.normal(0, 0.05, 6)


def cell(tmp_path):
    raw = yaml.safe_load(DRY_RUN.read_text())
    raw['ft_sensor'] = {'type': 'axia80', 'host': '192.0.2.1', 'tare_q_deg': TARE_Q,
                        'tool_mass_kg': 1.2, 'tool_com_m': [0.0, 0.0, 0.05]}
    raw.setdefault('robot', {})['start_q_deg'] = TARE_Q
    raw['logging'] = {'root': str(tmp_path / 'runs')}
    path = tmp_path / 'cell.yaml'
    path.write_text(yaml.safe_dump(raw))
    return str(path)


@pytest.fixture
def dry(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    arms = []
    monkeypatch.setattr(cli, 'make_arm', lambda cfg: arms.append(arm_mod.make_arm(cfg)) or arms[-1])
    monkeypatch.setattr(cli, 'make_ft_sensor', lambda cfg, dry_run: GravityFT(arms[-1]))
    monkeypatch.setattr(cli, '_wait_still', lambda arm, **kw: True)
    return arms


def test_the_dry_run_visits_the_poses_fits_and_saves_a_record(dry, tmp_path, capsys):
    assert cli.main(['ft-weight', '-c', cell(tmp_path), '--dry-run', '-y', '--dwell', '0.01']) == 0
    out = capsys.readouterr().out
    mass = float(re.search(r'^tool_mass_kg: (\S+)$', out, re.M).group(1))
    assert mass == pytest.approx(MASS, abs=0.02)
    assert 'no tare record' in out
    (record,) = (tmp_path / 'runs' / 'ft_weight').glob('*.json')
    assert len(json.loads(record.read_text())['q_deg']) == len(ft_weight.default_poses(TARE_Q))
    assert yaml.safe_load((tmp_path / 'cell.yaml').read_text())['ft_sensor']['tool_mass_kg'] == 1.2
    capsys.readouterr()
    assert cli.main(['ft-weight', '-c', cell(tmp_path), '--record', str(record)]) == 0
    again = capsys.readouterr().out
    assert re.search(r'^tool_mass_kg: (\S+)$', again, re.M).group(1) == f'{mass}'
    assert re.search(r'^tool_com_m: .*$', again, re.M).group(0) == re.search(r'^tool_com_m: .*$', out, re.M).group(0)


def test_a_refused_pose_ends_the_run(dry, tmp_path, capsys):
    raw = yaml.safe_load(Path(cell(tmp_path)).read_text())
    raw['safety'] = {'joint_max_deg': [360, 360, 360, 360, 200, 360]}      # wrist 2 stops at 200 deg
    Path(tmp_path / 'cell.yaml').write_text(yaml.safe_dump(raw))
    assert cli.main(['ft-weight', '-c', str(tmp_path / 'cell.yaml'), '--dry-run', '-y', '--dwell', '0.01']) == 1
    out = capsys.readouterr().out
    assert 'refused' in out and 'tool_mass_kg' not in out
    assert not (tmp_path / 'runs' / 'ft_weight').exists()


def test_declining_moves_nothing(dry, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr('builtins.input', lambda prompt='': 'n')
    assert cli.main(['ft-weight', '-c', cell(tmp_path), '--dry-run', '--dwell', '0.01']) == 1
    assert np.allclose(dry[0].read_state().q, np.deg2rad(TARE_Q))
