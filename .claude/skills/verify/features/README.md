# ur5-VLA verification map

The maintained source for verifying what a `ur5vla` user can do, without the real cell. Read this
index first, then use the matching feature file as the recipe.

## Baseline preconditions

- Run from the repo root, with `V=.claude/skills/verify/scripts/ur5v`.
- `$V doctor` ends with `OK: worth driving`. If it reports a live cell process, stop and tell the user.
- One evidence dir per verification: `E=$($V new <name>)`. Never reuse another run's `$E`.
- Every command goes through `$V ur5vla $E ...` or `$V exec $E ...`, never bare `ur5vla`.

## Driving conventions

- Use `-c $E/dry.yaml` (plain) or `-c $E/door_dry.yaml -p $E/door_rl_dry.yaml` (the door task).
  Never use `configs/cell.yaml`, `configs/door.yaml` or `configs/engineered.yaml` directly; the
  helper refuses them.
- Use `-y` with `run`, and bound every episode with `--max-seconds`.
- Find what a run recorded with `EP=$(ls -d $E/*_<backend>*/ep_000 | tail -1)`.
- Read evidence outside the helper; reading files is not driving the CLI.

## Proof and skip reporting

- CLI proof is the log in `$E/logs/`: the command, its output and `[exit N]`.
- An episode's proof is also its recording: `meta.json` (`kind`, `dry_run`,
  `outcome.result.end_reason`, `n_ticks`, `n_chunks`) and its `ticks.npz` / `chunks.jsonl`.
- An exit code of 0 is not success for `run`: read the `episode N ended: <reason>` line.
- Name the feature ID with each artifact. Report a journey you could not run with the command and
  the unmet precondition. A dry run proves loop logic, not the arm: say so.

## Feature entry contract

Each feature file has an H1 title and one paragraph, then exactly four H2 sections: `Sub-features`,
`How to get to it (user POV)`, `Driving it with ur5v`, `Gotchas`.

## Features

- [Policy run](./policy-run.md) covers a policy episode end to end: the start, the control loop,
  the safety stops, `--shadow`, and the recording.
- [Door policy](./door-policy.md) covers the printer-door RL backend offline (a recorded episode)
  and in the live loop dry.
- [Policy check](./policy-check.md) covers querying a policy without motion.
- [Arm, gripper and I/O](./arm-devices.md) covers `state`, `gripper` and `io` on the simulated
  arm.
- [LeRobot conversion](./to-lerobot.md) covers turning recorded episodes into a LeRobot dataset.
