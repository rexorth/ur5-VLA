"""RoboSimStudio's door backend, as configs/policy/door_rl.yaml loads it, for the tests that need its
printer model or detector. They skip when that checkout is not on this machine."""

import sys
from pathlib import Path

import pytest

from ur5vla.policy import backend_class

FILE = Path('/home/omey/abhay_ws/robosimstudio-abhay/examples/10_ur5_cell/door_rl/door_backend.py')
SPEC = f'{FILE}:DoorBackend'
needs_door = pytest.mark.skipif(not FILE.is_file(), reason='the RoboSimStudio door_rl folder is not here')


def door_module():
    """The module the spec loads: RT (the runtime), DetectorConfig, find_blobs, ray_from, DoorBackend."""
    return sys.modules[backend_class(SPEC).__module__]


def runtime():
    return door_module().RT
