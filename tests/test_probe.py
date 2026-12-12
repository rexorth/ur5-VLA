"""`ur5vla probe-table`: lower the closed gripper onto the table until the F/T sensor feels 2 N, and
read the fingertips' length off the flange height. The F/T sensor here is a fake whose force rises
with how far the simulated fingertips are below a table plane."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import yaml

from ur5vla import cli, config as config_mod, printer_pose, probe
from ur5vla.control import SafetyLayer
from ur5vla.control.safety import Violation
from ur5vla.robot import FTSensor, SimArm
from ur5vla.robot.arm import SIM_HOME_DEG
from ur5vla.robot.kinematics import fk
from ur5vla.probe import Sample

DRY_RUN = Path(__file__).parents[1] / 'configs' / 'dry_run.yaml'
HOME_Q = np.deg2rad(SIM_HOME_DEG)
FLANGE_Z = float(fk(HOME_Q)[2, 3])
TIP = 0.2655                    # the fake fingertips' true length: 3.5 mm off the CAD guess
STIFFNESS = 4000.0              # N per m below the plane
CONTACT_AFTER_M = 0.008         # the fingertips reach the table this far below the start


class FakeFT(FTSensor):
    """Reads a constant tool weight plus k * how far the fingertips are below the table plane."""

    def __init__(self, arm, table_z, tip=TIP, weight=(0.5, -0.3, 8.0)):
        self.arm, self.table_z, self.tip = arm, table_z, tip
        self.weight = np.array(weight)
        self.tares = 0
        self.fault_text = None

    def connect(self): pass

    def close(self): pass

    def wrench(self):
        flange_z = fk(self.arm.read_state().q)[2, 3]
        depth = max(0.0, self.table_z + self.tip - flange_z)
        return np.r_[self.weight + [0.0, 0.0, STIFFNESS * depth], np.zeros(3)]

    def fault(self):
        return self.fault_text

    def tare(self, average_s=0.5):
        self.tares += 1
        return np.zeros(6)


class SpyArm(SimArm):
    def __init__(self, cfg, q_deg=SIM_HOME_DEG):
        cfg.start_q_deg = list(q_deg)
        super().__init__(cfg)
        self.n_stop = 0

    def servo_stop(self):
        self.n_stop += 1
        return super().servo_stop()


def dry_cfg(tmp_path):
    raw = yaml.safe_load(DRY_RUN.read_text())
    raw['ft_sensor'] = {'type': 'axia80', 'host': '192.0.2.1', 'tare_q_deg': SIM_HOME_DEG}
    raw['logging'] = {'root': str(tmp_path / 'runs')}
    path = tmp_path / 'cell.yaml'
    path.write_text(yaml.safe_dump(raw))
    return config_mod.load(str(path)), str(path)


def rig(q_deg=SIM_HOME_DEG, table_below_m=CONTACT_AFTER_M):
    cfg, _ = dry_cfg(Path(tempfile.mkdtemp()))
    arm = SpyArm(cfg.robot, q_deg)
    table_z = FLANGE_Z - TIP - table_below_m
    return arm, FakeFT(arm, table_z), SafetyLayer(cfg.safety, cfg.robot.period_s), table_z


def test_it_finds_the_table_and_the_fingertip_length_and_comes_back():
    arm, ft, safety, table_z = rig()
    result = probe.probe_down(arm, ft, safety, max_travel_m=CONTACT_AFTER_M + probe.PAST_GUESS_M)
    assert result.outcome == 'contact'
    contact = probe.contact_height(result.samples)
    assert contact.flange_z_at_zero_force_m == pytest.approx(table_z + TIP, abs=3e-4)
    assert probe.tip_length_m(contact.flange_z_at_zero_force_m, table_z, result.start_q) == pytest.approx(TIP, abs=3e-4)
    assert contact.stiffness_n_per_mm == pytest.approx(STIFFNESS / 1000, rel=0.05)
    assert result.samples[-1].force_n >= probe.THRESHOLD_N
    assert arm.n_stop >= 1 and result.retracted
    assert np.allclose(arm.read_state().q, HOME_Q, atol=1e-6)
    assert ft.tares == 0


def test_a_table_out_of_reach_is_no_contact_and_the_arm_returns():
    arm, ft, safety, _ = rig(table_below_m=0.05)
    result = probe.probe_down(arm, ft, safety, max_travel_m=0.006)
    assert result.outcome == 'no_contact' and probe.contact_height(result.samples) is None
    assert FLANGE_Z - result.samples[-1].flange_z_m == pytest.approx(0.006, abs=5e-4)
    assert arm.n_stop >= 1
    assert np.allclose(arm.read_state().q, HOME_Q, atol=1e-6)
    assert ft.tares == 0


class OverLimit(SafetyLayer):
    def check_state(self, state):
        return Violation('force', {'force_n': 99.0, 'limit_n': 30.0}) if state.q[1] != HOME_Q[1] else None


@pytest.mark.parametrize('how', ['safety', 'ft_fault'])
def test_a_violation_or_an_ft_fault_mid_descent_stops_the_arm(how):
    arm, ft, safety, _ = rig(table_below_m=0.05)
    if how == 'safety':
        safety = OverLimit(safety.cfg, safety.period_s)
    else:
        real = ft.wrench
        calls = []

        def wrench():
            calls.append(1)
            ft.fault_text = 'no data' if len(calls) > 80 else None     # past the baseline
            return real()
        ft.wrench = wrench
    result = probe.probe_down(arm, ft, safety, max_travel_m=0.01)
    assert result.outcome == 'stopped' and result.detail
    assert arm.n_servo >= 1 and arm.n_stop >= 1
    assert ft.tares == 0


def test_a_tool_not_pointing_down_is_refused_before_any_motion():
    arm, ft, safety, _ = rig(q_deg=[0.0, -90.0, 90.0, -90.0, -80.0, 0.0])      # wrist 2 off by 10 deg
    result = probe.probe_down(arm, ft, safety, max_travel_m=0.01)
    assert result.outcome == 'stopped' and 'straight down' in result.detail
    assert arm.n_servo == 0 and arm.n_stop == 0


def make_samples(zs, k=4000.0, z_plane=0.100):
    return [Sample(i * 0.008, z, k * max(0.0, z_plane - z)) for i, z in enumerate(zs)]


def test_contact_height_on_hand_made_samples():
    zs = np.arange(0.110, 0.0985, -0.0002)             # 0.2 mm steps through the plane at 0.100
    contact = probe.contact_height(make_samples(zs))
    assert contact.flange_z_at_zero_force_m == pytest.approx(0.100, abs=1e-6)
    assert contact.flange_z_at_threshold_m == pytest.approx(0.100 - 0.0005, abs=1e-6)
    assert contact.stiffness_n_per_mm == pytest.approx(4.0)
    assert probe.contact_height(make_samples(zs[:20])) is None          # never reached 2 N


def test_contact_height_without_an_onset_still_gives_the_threshold_height():
    contact = probe.contact_height([Sample(0, 0.10, 0.0), Sample(1, 0.099, 5.0)])
    assert contact.flange_z_at_zero_force_m is None
    assert 0.099 < contact.flange_z_at_threshold_m < 0.10


def cli_run(tmp_path, monkeypatch, table_z, *extra):
    monkeypatch.chdir(tmp_path)
    _, path = dry_cfg(tmp_path)
    return cli.main(['probe-table', '-c', path, '--dry-run', '-y', '--table-z', str(table_z), *extra])


@pytest.mark.parametrize('above_m', [0.003, 0.060])
def test_the_cli_refuses_when_the_guessed_fingertip_is_not_5_to_50_mm_above_the_table(
        tmp_path, monkeypatch, capsys, above_m):
    table_z = FLANGE_Z - printer_pose.TIP_M - above_m
    assert cli_run(tmp_path, monkeypatch, table_z) == 1
    out = capsys.readouterr().out
    assert 'not 5 to 50 mm' in out and 'Move the flange' in out
    assert not (tmp_path / 'runs' / 'probe').exists()


def test_the_cli_stops_15_mm_past_the_guessed_table_and_reports_no_contact(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(probe, 'SPEED_M_S', 0.02)
    assert cli_run(tmp_path, monkeypatch, FLANGE_Z - printer_pose.TIP_M - 0.006) == 1
    out = capsys.readouterr().out
    assert 'no contact' in out and 'over 21 mm' in out


def test_the_cli_reports_the_length_to_use_and_saves_the_samples(tmp_path, monkeypatch, capsys):
    table_z = FLANGE_Z - TIP - CONTACT_AFTER_M
    made = []

    def make_ft(cfg, dry_run):
        made.append(FakeFT(made_arm[0], table_z))
        return made[0]
    made_arm = []
    real_make_arm = cli.make_arm
    monkeypatch.setattr(cli, 'make_arm', lambda cfg: made_arm.append(real_make_arm(cfg)) or made_arm[0])
    monkeypatch.setattr(cli, 'make_ft_sensor', make_ft)
    assert cli_run(tmp_path, monkeypatch, table_z) == 0
    out = capsys.readouterr().out
    assert 'fingertip length: 265.' in out and '--tip-m 0.265' in out
    assert len(list((tmp_path / 'runs' / 'probe').glob('*.json'))) == 1
    assert made[0].tares == 0
