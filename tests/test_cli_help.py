"""Bad arguments print the command's full help (every option and what it does), then the error,
and exit 2: someone who typed `ur5vla gripper close` needs to see `--close` and what it does."""

import pytest

from ur5vla import cli

# Option descriptions appear only in the full help, never in argparse's one-line usage.
GRIPPER_HELP = ('open fully', 'close fully, or onto an object', 'go to G: 0 open .. 1 closed')


def bad_args(capsys, argv) -> list[str]:
    with pytest.raises(SystemExit) as exit_:
        cli.main(argv)
    assert exit_.value.code == 2
    return capsys.readouterr().err.rstrip('\n').splitlines()


def test_a_leftover_word_shows_that_commands_options(capsys):
    lines = bad_args(capsys, ['gripper', 'close'])
    assert all(any(h in line for line in lines) for h in GRIPPER_HELP)
    assert lines[-1] == 'ur5vla gripper: error: unrecognized arguments: close'


def test_a_bad_value_shows_that_commands_options(capsys):
    lines = bad_args(capsys, ['gripper', '--to', 'x'])
    assert all(any(h in line for line in lines) for h in GRIPPER_HELP)
    assert lines[-1] == "ur5vla gripper: error: argument --to: invalid float value: 'x'"


def test_an_unknown_command_shows_every_command(capsys):
    lines = bad_args(capsys, ['grippr'])
    assert any('read-only robot state' in line for line in lines)      # the command list's notes
    assert lines[-1].startswith("ur5vla: error: argument cmd: invalid choice: 'grippr'")


def test_good_arguments_still_parse():
    assert cli.build_parser().parse_args(['gripper', '--close']).close is True
