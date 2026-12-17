"""RoboSimStudio's door backend, as configs/policy/door_rl.yaml loads it, for the tests that need its
printer model or detector. They skip when that checkout is not on this machine."""

import sys
from pathlib import Path

import pytest
import yaml

from ur5vla.policy import backend_class

SPEC = yaml.safe_load((Path(__file__).resolve().parents[1] / 'configs/policy/door_rl.yaml').read_text())['backend']
FILE = Path(SPEC.rsplit(':', 1)[0])
needs_door = pytest.mark.skipif(not FILE.is_file(), reason='the RoboSimStudio door_rl folder is not here')


def door_module():
    """The module the spec loads: RT (the runtime), DetectorConfig, find_blobs, ray_from, DoorBackend."""
    return sys.modules[backend_class(SPEC).__module__]


def runtime():
    return door_module().RT
