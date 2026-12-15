"""Policy backends, built from the `policy:` config block by `backend` name.

Imported on first use: openpi-client and lerobot live in separate venvs, so each backend module
may only import cleanly in its own. `backend:` is one of BACKENDS' names, `package.module:Class`
for a backend that lives outside this package (any PolicyBackend subclass importable from the venv),
or `/absolute/path/file.py:Class` for one in a file that is not installed anywhere.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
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


def _load_file_module(path: Path):
    """The module in the .py file at `path`, loaded once per path."""
    name = '_ur5vla_backend_' + ''.join(c if c.isalnum() else '_' for c in str(path))
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module      # before exec: a @dataclass in the file looks its module up here
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def backend_class(name: str) -> type[PolicyBackend]:
    """The class a `backend:` value names: a BACKENDS name, `package.module:Class` or `/abs/file.py:Class`."""
    if name in BACKENDS:
        target = BACKENDS[name]
    elif ':' in name:
        target = name
    else:
        raise ValueError(f'policy.backend: unknown {name!r}; known: {sorted(BACKENDS)}, or '
                         f'package.module:Class, or /absolute/path/file.py:Class')
    module, cls_name = target.rsplit(':', 1)
    if module.endswith('.py') or '/' in module or module.startswith('~'):
        path = Path(module).expanduser()
        if not path.is_absolute() or path.suffix != '.py':
            raise ValueError(f'policy.backend: {target}: a file backend needs an absolute path ending '
                             f'in .py, as /absolute/path/file.py:Class')
        if not path.is_file():
            raise ValueError(f'policy.backend: no file {path}')
        mod = _load_file_module(path)
    else:
        mod = importlib.import_module(module)
    try:
        cls = getattr(mod, cls_name)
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
