"""`ur5vla policy-check`: the policy queried on live observations while the arm stays where it is."""

from pathlib import Path

from ur5vla import cli
from ur5vla.policy.replay import ReplayBackend

CONFIGS = Path(__file__).parents[1] / 'configs'


class Spy(ReplayBackend):
    """The sine, recording every observation it is given."""

    def __init__(self, **p):
        super().__init__(**p)
        self.seen = []

    def infer(self, obs):
        self.seen.append(obs)
        return super().infer(obs)


def test_every_observation_says_the_arm_was_held(monkeypatch):
    # policy-check never runs a chunk, so the arm is never heading where the last one said. A backend
    # that steps from its own last target (the door chain) must restart from the measured joints each
    # time, or |step0 - q| shows that drift instead of the policy's step.
    spies = []

    def build(policy):
        spies.append(Spy(**{k: v for k, v in policy.items() if k != 'backend'}))
        return spies[-1]
    monkeypatch.setattr(cli, 'build_backend', build)
    assert cli.main(['policy-check', '-c', str(CONFIGS / 'dry_run.yaml'),
                     '-p', str(CONFIGS / 'policy' / 'replay_sine.yaml'), '--dry-run', '-n', '3']) == 0
    assert [obs.held for obs in spies[0].seen] == [True, True, True]
