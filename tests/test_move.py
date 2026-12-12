"""`ur5vla move`: a checked, confirmed moveJ to a named pose or to joint angles."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from ur5vla import cli
from ur5vla.robot.arm import SIM_HOME_DEG

from test_prepare import spy_moves

DRY_RUN = Path(__file__).parents[1] / 'configs' / 'dry_run.yaml'
LOOK_Q = [10.0, -80.0, 85.0, -95.0, -90.0, 5.0]


def cell(tmp_path):
    raw = yaml.safe_load(DRY_RUN.read_text())
    raw['robot']['start_poses'] = {'look': LOOK_Q}
    raw.setdefault('safety', {})['joint_max_deg'] = [170.0] * 6
    path = tmp_path / 'cell.yaml'
    path.write_text(yaml.safe_dump(raw))
    return str(path)


def test_move_to_a_named_pose(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    moves, arms = spy_moves(monkeypatch)
    assert cli.main(['move', '-c', cell(tmp_path), '--pose', 'look', '--dry-run', '-y']) == 0
    assert moves == ["pose 'look'"]
    assert np.allclose(arms[0].read_state().q, np.deg2rad(LOOK_Q))
    assert f'now at {LOOK_Q} deg' in capsys.readouterr().out


def test_move_to_joint_angles_negative_ones_included(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, arms = spy_moves(monkeypatch)
    q = ['-5', '-95', '80', '-75', '-90', '-10']
    assert cli.main(['move', '-c', cell(tmp_path), '--q', *q, '--dry-run', '-y']) == 0
    assert np.allclose(arms[0].read_state().q, np.deg2rad([float(v) for v in q]))


def test_an_unknown_pose_lists_the_ones_there_are(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="no pose 'nowhere'.*it has: look"):
        cli.main(['move', '-c', cell(tmp_path), '--pose', 'nowhere', '--dry-run', '-y'])


def test_a_target_past_the_joint_limits_is_refused_and_the_arm_stays(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _, arms = spy_moves(monkeypatch)
    assert cli.main(['move', '-c', cell(tmp_path), '--q', '0', '-90', '90', '-90', '-90', '200',
                     '--dry-run', '-y']) == 1
    assert 'target refused' in capsys.readouterr().out
    assert np.allclose(arms[0].read_state().q, np.deg2rad(SIM_HOME_DEG))


def test_declining_leaves_the_arm_where_it_is(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, arms = spy_moves(monkeypatch)
    monkeypatch.setattr('builtins.input', lambda prompt: 'n')
    assert cli.main(['move', '-c', cell(tmp_path), '--pose', 'look', '--dry-run']) == 1
    assert np.allclose(arms[0].read_state().q, np.deg2rad(SIM_HOME_DEG))


def test_a_move_that_ends_short_of_the_target_is_refused(tmp_path, monkeypatch, capsys):
    # moveJ returning True is trusted to mean the arm arrived, which is not verified on the hardware:
    # the joints read back after the move decide. This arm "completes" each move 2 deg short on joint 0.
    from ur5vla.robot.arm import SimArm
    real_move_j = SimArm.move_j

    def short(self, q, speed, accel):
        real_move_j(self, np.asarray(q) - np.deg2rad([2.0, 0, 0, 0, 0, 0]), speed, accel)
    monkeypatch.setattr(SimArm, 'move_j', short)
    monkeypatch.chdir(tmp_path)
    assert cli.main(['move', '-c', cell(tmp_path), '--pose', 'look', '--dry-run', '-y']) == 1
    out = capsys.readouterr().out
    assert "move to the pose 'look' did not arrive: joint 0 ended 2.00 deg from it" in out
    assert 'now at' not in out
