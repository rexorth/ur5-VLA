# Policy run

`ur5vla run` loads a policy, moves to a start pose, then streams the policy's joint chunks to the
arm at 125 Hz under the safety layer, and records each episode. In a dry run the simulated arm
follows exactly; the loop, the chunk merging, every safety check and the recorder are the real code.

## Sub-features

- `run-episode` runs one bounded episode and ends it on timeout.
- `run-record` writes `ep_NNN/` with `meta.json`, `ticks.npz`, `chunks.jsonl`, `events.jsonl` and
  camera frames.
- `run-start` moves to a named start pose (`--start <pose>`) before the episode.
- `run-shadow` runs everything but sends no servoJ and no gripper command (`--shadow`); the run
  name ends in `_shadow`.
- `run-safety-stop` ends the episode with `safety {...}` when a target breaks a limit.

## How to get to it (user POV)

- `ur5vla run -c <cell> -p <policy> [--start <pose>] [--shadow] -y --max-seconds S`

## Driving it with ur5v

Preconditions:

- `$V doctor` is OK and `E=$($V new run)` exists.
- `configs/policy/replay_sine.yaml` is present: a 5 deg, 4 s sine on wrist 3 that needs no server
  and no cameras.

- **Episode.** Run a 4 s sine episode:
  `$V ur5vla $E -- run -c $E/dry.yaml -p configs/policy/replay_sine.yaml -y --max-seconds 4`.
  The log has `DRY RUN: simulated arm, nothing is connected`,
  `episode 0 ended: timeout   4.0 s, 10 chunks` (±1 chunk), `saved .../ep_000` and `[exit 0]`.
- **Recording.** `EP=$(ls -d $E/*_replay/ep_000 | tail -1)` and read `$EP/meta.json`.
  `kind` is `rollout`, `dry_run` is `true`, `outcome.result.end_reason` is `timeout`, and `n_ticks`
  is about 125 x seconds (498 for 4 s). `ticks.npz` holds `q`, `q_cmd`, `ft_min` and `ft_max`.
- **Shadow.** The same command with `--shadow`. The log prints `SHADOW MODE: ...`, and the run dir
  ends in `_replay_shadow`. Its `meta.json` has `shadow: true`, and `ticks.npz` `q` stays at the
  start pose while `q_cmd` carries the sine.
- **Start pose.** `$E/dry.yaml` has no start poses, so use the door cell's:
  `$V ur5vla $E -- run -c $E/door_dry.yaml -p configs/policy/replay_sine.yaml --start printer_view -y --max-seconds 3`.
  It zeroes the simulated F/T sensor at the calibration pose, then prints
  `start pose 'printer_view' [-19.49, -42.49, -91.12, -72.28, 93.36, -3.33] deg`. The episode's first
  `ticks.npz` `q` equals that pose.

## Gotchas

- Stdin is not a terminal under the helper, so operator keys are off: end episodes with
  `--max-seconds`, not `[d]`.
- `run` says `warm-up inference: ... DISCARDED` before every first episode: that query is not part
  of the episode.
- The sine policy starts wherever the arm is. The simulated arm boots at
  `[0, -90, 90, -90, -90, 0]` deg.
- `--start <pose>` on `$E/dry.yaml` fails with `no pose '<pose>' under robot.start_poses ... it has:
  none`. `configs/dry_run.yaml` does not include `sections/robot.yaml`; `door_dry.yaml` does.
- A run dir is named `<stamp>_<backend>[_shadow][_<tag>]`. Glob with that in mind.
