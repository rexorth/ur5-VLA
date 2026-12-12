"""The verify skill's config guard (.claude/skills/verify/scripts/guard_config.py), which ur5v runs before
any ur5vla command: it must check the config ur5vla will load, however the options are spelled. Only
the guard runs here, never ur5vla, so a guard that wrongly passes reaches no hardware."""

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]
GUARD = REPO / '.claude' / 'skills' / 'verify' / 'scripts' / 'guard_config.py'
CELL = str(REPO / 'configs' / 'cell.yaml')     # the real cell: hardware cameras, dry_run off


def guard(*args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(GUARD), *args], capture_output=True, text=True, cwd=REPO)


@pytest.fixture
def dry(tmp_path) -> str:
    path = tmp_path / 'dry.yaml'
    path.write_text(f'include: [{REPO / "configs" / "dry_run.yaml"}]\n')
    return str(path)


def test_a_dry_run_with_synthetic_cameras_passes(dry):
    assert guard('state', '-c', dry).returncode == 0
    assert guard('run', f'--config={dry}', '-p', 'configs/policy/replay_sine.yaml').returncode == 0


@pytest.mark.parametrize('then', [['-c', CELL], [f'--config={CELL}'], [f'-c{CELL}'], ['--conf', CELL]])
def test_a_later_config_option_is_the_one_checked(dry, then):
    # ur5vla's argparse uses the last -c however it is spelled; the guard looked up only the first.
    r = guard('state', '-c', dry, *then)
    assert r.returncode != 0 and 'refusing, this would reach real hardware' in r.stderr


def test_no_config_is_the_real_cell():
    r = guard('state', '--dry-run')
    assert r.returncode != 0 and 'give -c' in r.stderr
