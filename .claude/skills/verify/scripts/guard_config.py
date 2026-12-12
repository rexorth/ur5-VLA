"""ur5v's config guard: exits non-zero unless a ur5vla command line is a pure dry run.

    python guard_config.py <ur5vla args, the subcommand first>

The command line goes through ur5vla's own parser and the config through the _load every allowlisted
command calls, so what is checked is the config ur5vla will run with, however its options are spelled:
a repeated -c or -p (argparse keeps the last), --config=PATH, -cPATH, or an abbreviation (--conf).
Looking the options up by hand found the first -c and missed the others, so `-c dry.yaml -c
configs/default.yaml` passed the guard and ran on the real cell's config.
"""

import sys

from ur5vla import cli
from ur5vla import config as C

args = cli.build_parser().parse_args(sys.argv[1:])
if args.config == C.DEFAULT_CONFIG:
    sys.exit('ur5v: give -c <evidence dir>/dry.yaml (or door_dry.yaml): the default config is the real cell')
cfg = cli._load(args)               # applies --dry-run, as the command will
bad = []
if not cfg.robot.dry_run:
    bad.append('robot.dry_run is off')
for name, cam in cfg.cameras.items():
    if cam.get('type') != 'synthetic':
        bad.append(f'camera {name!r} is {cam.get("type")!r}, not synthetic')
if bad:
    sys.exit('ur5v: refusing, this would reach real hardware: ' + '; '.join(bad))
