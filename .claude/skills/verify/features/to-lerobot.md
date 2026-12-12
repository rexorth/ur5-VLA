# LeRobot conversion

`ur5vla to-lerobot` turns recorded episodes (demos or rollouts) into a LeRobot dataset for training:
state, action, camera videos and stats.

## Sub-features

- `convert-rollout` converts a dry-run rollout chosen by kind and label.
- `convert-stats` prints per-feature ranges and writes `meta/stats.json` and `coverage.csv`.

## How to get to it (user POV)

- `ur5vla to-lerobot <run dir or ep dirs> --repo-id <user>/<name> --root <new dir> --fps <action_hz> --gripper-source {command,state} [--kinds ...] [--labels ...]`

## Driving it with ur5v

Preconditions:

- `$V doctor` is OK and `E=$($V new convert)` exists.
- A recorded run in `$E`: do **Episode** in [policy-run.md](./policy-run.md) first, then set
  `R=$(ls -d $E/*_replay | tail -1)`.

- **Convert.** Run
  `$V ur5vla $E --lerobot --timeout 300 -- to-lerobot $R --repo-id local/verify --root $E/lerobot --fps 15 --gripper-source command --kinds rollout --labels unlabelled`.
  The log ends with per-feature ranges, for `observation.state` and then `action`. For the sine,
  `wrist_3.pos` spans 0.17 rad (±5 deg around where the episode started; `-0.087 .. +0.087` from the
  boot pose, `-0.145 .. +0.029` from `printer_view`), and the other joints are constant. Then `[exit 0]`.
- **Dataset.** `$E/lerobot/meta/info.json` exists, and its episode count equals the episodes given.
  `$E/lerobot/videos/observation.images.base` and `.../wrist` exist.

## Gotchas

- Needs `.venv-lerobot`. In `.venv` it fails with
  `ImportError: writing a dataset needs lerobot (with its dataset extra)`.
- `--gripper-source` is required.
- The defaults keep only `--kinds demo --labels success`. A dry-run rollout is `kind: rollout`,
  `label: unlabelled`, so without those flags it exits 2 with `no episodes with label in ['success']`.
- `--root` must not exist yet.
- On a sine run it warns that five joints and the gripper `(almost) never move`. That is expected
  here, and it is not a failure.
