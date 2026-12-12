"""The y/n and outcome prompts: Enter is affirmative, --yes skips them, and an unrecognized key
re-asks instead of defaulting."""

import builtins
import contextlib
import json
import os
import signal
from pathlib import Path

import pytest

from ur5vla import cli
from ur5vla.recording import EpisodeRecorder

from test_prepare import cell, fake_gamepad

DRY_RUN = Path(__file__).parents[1] / 'configs' / 'dry_run.yaml'
SINE = Path(__file__).parents[1] / 'configs' / 'policy' / 'replay_sine.yaml'


def _answers(monkeypatch, *replies):
    it = iter(replies)
    monkeypatch.setattr(builtins, 'input', lambda *a, **k: next(it))


def _no_prompt(monkeypatch):
    def boom(*a, **k):
        raise AssertionError('should not prompt with assume_yes')
    monkeypatch.setattr(builtins, 'input', boom)


def test_confirm_enter_is_yes(monkeypatch):
    _answers(monkeypatch, '')
    assert cli._confirm('go?', assume_yes=False) is True


def test_confirm_y_and_n(monkeypatch):
    _answers(monkeypatch, 'y')
    assert cli._confirm('go?', False) is True
    _answers(monkeypatch, 'n')
    assert cli._confirm('go?', False) is False


def test_confirm_reprompts_until_valid(monkeypatch, capsys):
    _answers(monkeypatch, 'maybe', 'x', 'n')
    assert cli._confirm('go?', False) is False
    assert capsys.readouterr().out.count('please answer') == 2


def test_confirm_assume_yes_skips_prompt(monkeypatch):
    _no_prompt(monkeypatch)
    assert cli._confirm('go?', assume_yes=True) is True


def test_outcome_enter_is_success(monkeypatch):
    _answers(monkeypatch, '')
    assert cli._ask_label(assume_yes=False) == 'success'


def test_outcome_letters(monkeypatch):
    for key, label in (('s', 'success'), ('f', 'fail'), ('d', 'discard')):
        _answers(monkeypatch, key)
        assert cli._ask_label(False) == label


def test_outcome_reprompts_until_valid(monkeypatch, capsys):
    _answers(monkeypatch, 'z', 'f')
    assert cli._ask_label(False) == 'fail'
    assert 'please answer s, f, or d' in capsys.readouterr().out


def test_outcome_assume_yes_is_unlabelled(monkeypatch):
    _no_prompt(monkeypatch)
    assert cli._ask_label(assume_yes=True) == 'unlabelled'


def _interrupted_at_the_outcome(monkeypatch, exc):
    """Enter at every prompt (start the episode, confirm the moves) until the outcome prompt, where the
    operator presses Ctrl-C (KeyboardInterrupt) or input ends (EOFError)."""
    def answer(prompt=''):
        if prompt.startswith('outcome'):
            raise exc
        return ''
    monkeypatch.setattr(builtins, 'input', answer)


def _assert_saved_unlabelled(episode: Path):
    meta = json.loads((episode / 'meta.json').read_text())
    assert meta['outcome']['label'] == 'unlabelled' and meta['n_ticks'] > 0
    assert (episode / 'ticks.npz').is_file()
    cameras = [d for d in (episode / 'cameras').iterdir() if d.is_dir()]
    assert cameras and all((d / 'index.csv').is_file() for d in cameras)


@pytest.mark.parametrize('exc', [KeyboardInterrupt, EOFError])
def test_an_interrupted_outcome_prompt_still_saves_the_rollout(tmp_path, monkeypatch, exc):
    monkeypatch.chdir(tmp_path)
    _interrupted_at_the_outcome(monkeypatch, exc)
    with contextlib.suppress(EOFError):     # main turns Ctrl-C into exit 130; end of input goes through
        cli.main(['run', '-c', str(DRY_RUN), '-p', str(SINE), '--dry-run', '--max-seconds', '1'])
    _assert_saved_unlabelled(next((tmp_path / 'runs').glob('*/ep_000')))


@pytest.mark.parametrize('exc', [KeyboardInterrupt, EOFError])
def test_an_interrupted_outcome_prompt_still_saves_the_demo(tmp_path, monkeypatch, exc):
    fake_gamepad(monkeypatch)               # holds the deadman, then ends the demo with Menu
    monkeypatch.chdir(tmp_path)
    _interrupted_at_the_outcome(monkeypatch, exc)
    with contextlib.suppress(EOFError):
        cli.main(['demo', '-c', cell(tmp_path), '--dry-run', '--prompt', 'p', '--max-seconds', '3'])
    _assert_saved_unlabelled(next((tmp_path / 'runs').glob('*_demo/ep_000')))


def test_a_second_ctrl_c_while_the_episode_saves_does_not_cut_the_save_short(tmp_path, monkeypatch):
    finish = EpisodeRecorder.finish

    def finish_under_ctrl_c(self, outcome):
        os.kill(os.getpid(), signal.SIGINT)     # the operator presses Ctrl-C again
        finish(self, outcome)
    monkeypatch.setattr(EpisodeRecorder, 'finish', finish_under_ctrl_c)
    monkeypatch.chdir(tmp_path)
    _interrupted_at_the_outcome(monkeypatch, KeyboardInterrupt)
    assert cli.main(['run', '-c', str(DRY_RUN), '-p', str(SINE), '--dry-run', '--max-seconds', '1']) == 130
    _assert_saved_unlabelled(next((tmp_path / 'runs').glob('*/ep_000')))
