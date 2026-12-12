"""Policy backends, built from the `policy:` config block by `backend` name.

Imported on first use: openpi-client and lerobot live in separate venvs, so each backend module
may only import cleanly in its own. `backend:` is one of BACKENDS' names, or `package.module:Class`
for a backend that lives outside this package (any PolicyBackend subclass importable from the venv).
"""

from __future__ import annotations

import importlib
from typing import Any

from .base import ActionMapping, BackendContext, PolicyBackend, PolicyDone

BACKENDS: dict[str, str] = {
    'openpi': 'ur5vla.policy.openpi:OpenPIBackend',
    'lerobot': 'ur5vla.policy.lerobot:LeRobotBackend',
    'replay': 'ur5vla.policy.replay:ReplayBackend',
    # Not a model: an engineered skill driving the arm, to collect training data (skills/).
    'scripted': 'ur5vla.policy.scripted:ScriptedBackend',
    # A reinforcement-learning policy trained in RoboSimStudio to open the 3D printer's door.
    'door': 'ur5vla.policy.door:DoorBackend',
}


def backend_class(name: str) -> type[PolicyBackend]:
    """The class a `backend:` value names: a BACKENDS name, or `package.module:Class`."""
    if name in BACKENDS:
        target = BACKENDS[name]
    elif ':' in name:
        target = name
    else:
        raise ValueError(f'policy.backend: unknown {name!r}; known: {sorted(BACKENDS)}, or '
                         f'package.module:Class')
    module, cls_name = target.split(':', 1)
    try:
        cls = getattr(importlib.import_module(module), cls_name)
    except AttributeError as exc:
        raise ValueError(f'policy.backend: {module} has no {cls_name}') from exc
    if not (isinstance(cls, type) and issubclass(cls, PolicyBackend)):
        raise ValueError(f'policy.backend: {target} is not a PolicyBackend')
    return cls


def build_backend(cfg: dict[str, Any]) -> PolicyBackend:
    params = dict(cfg)
    return backend_class(params.pop('backend'))(**params)


__all__ = ['ActionMapping', 'BackendContext', 'PolicyBackend', 'PolicyDone', 'BACKENDS', 'backend_class',
           'build_backend']
