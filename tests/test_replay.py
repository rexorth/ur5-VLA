"""The replay backend: a recorded episode's chunks, played back in order."""

import json

import numpy as np
import pytest

from ur5vla.policy import PolicyDone
from ur5vla.policy.replay import ReplayBackend
from ur5vla.recording import CHUNKS
from ur5vla.types import Observation


def test_replay_skips_the_chunks_the_arm_never_ran(tmp_path):
    # As the loop logs them: a chunk merged too late, or from before a hold, is refused and never moves
    # the arm, so replaying it would run something the recorded episode didn't.
    with (tmp_path / CHUNKS).open('w') as f:
        for k, refused in enumerate([None, 'late', None, 'reset', None]):
            f.write(json.dumps({'q_targets': [[float(k)] * 6] * 3, 'gripper': [0.0] * 3, 'dt': 0.1,
                                'accepted': refused is None, 'refused': refused}) + '\n')
    backend = ReplayBackend(episode=str(tmp_path))
    backend.connect()
    obs = Observation({}, np.zeros(6), 0.0, None, '', 1.0)
    chunks = [backend.infer(obs) for _ in range(3)]
    assert [c.q_targets[0, 0] for c in chunks] == [0.0, 2.0, 4.0]
    assert [c.info['replayed_chunk'] for c in chunks] == [0, 2, 4]      # the line in chunks.jsonl
    with pytest.raises(PolicyDone, match='replayed all 3 chunks'):
        backend.infer(obs)
