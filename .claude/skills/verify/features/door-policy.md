# Door policy

The printer-door RL policy is RoboSimStudio's `DoorBackend` (`door_rl/door_backend.py`), which
`configs/policy/door_rl.yaml` loads by file path. It reads joints, gripper, F/T peaks and where the
cameras see the cyan handle, and outputs joint targets every 0.1 s. It owns the detector, the door
estimate, the finish rules and the printer-clearance guard. ur5-VLA runs it in the live loop and
gives it the hardware layer. RoboSimStudio holds the offline replay tests (`door_rl/test_real_replay.py`,
`test_offline_baseline.py`), so this skill does not.

## Sub-features

- `door-live-dry` runs a door episode in the live control loop with the arm, gripper and F/T sensor
  simulated and synthetic cameras.
- `door-start-check` is the backend's printer-pose check: it ends the episode before any motion.
- `door-shadow` runs the same episode with `--shadow`, which sends nothing to the arm.
- `door-guard` stops the arm when it would come within `clearance_m` of the printer.

## How to get to it (user POV)

- `ur5vla run -c configs/door.yaml -p configs/policy/door_rl.yaml --start printer_view [--shadow]`
  (on the cell; here, through `$E/door_dry.yaml` and `$E/door_rl_dry.yaml`)

## Driving it with ur5v

Preconditions:

- `$V doctor` is OK, including both `door have` lines, and `E=$($V new door)` exists.
- Run from the checkout you are verifying with `PYTHONPATH=<repo>/src` set, because a worktree's
  `.venv-lerobot` may be an editable install of another checkout.

- **Live loop, dry.** Run
  `$V ur5vla $E --lerobot -- run -c $E/door_dry.yaml -p $E/door_rl_dry.yaml --start printer_view -y --max-seconds 20`.
  The log names the backend's cameras (`handle camera 'wrist' (on the arm)`, `'base' (fixed; LOGGED ONLY ...)`),
  then `PolicyInfo(backend='door', ... 'checkpoint_iter': 26400 ...)`. It moves to the calibration
  pose, then `printer_view`. The synthetic cameras never show the handle, so the start check ends the
  episode as `policy_done`, `handle_not_seen`, in about 1.6 s with 8 chunks. Read the end reason from
  the `episode 0 ended:` line and from `meta.json` (`outcome.result.end_reason`, and `measured` in
  `outcome.result.detail`). `ticks.npz` shows 0.0 deg of joint motion while servoing.
- **Shadow.** The same with `--shadow`: the same end, 0.0 deg of motion, and no command sent.
- **Clearance guard.** A `clearance` end reason names the point, the distance and the door band. It
  needs a pose near the printer; the synthetic cameras never show the handle, so this dry run cannot
  reach it. `tests/test_safety_plumbing.py::test_a_backends_guard_stops_the_episode` checks the loop's
  half with a stand-in guard.

## Gotchas

- **A `step` or `tcp_speed` stop in the first second means the chunk timing has regressed.** Until
  2026-12-11 the door backend set each chunk's start (`ActionChunk.t_start`, then named `t_obs`) to the
  observation's time. The chunk is merged
  ~10-15 ms later, once the policy has run, and the merge drops that part of the step, so one tick
  made it up at 1.6-4.5x the policy's speed. Every live dry episode stopped within 0.3 s, on `step`
  (wrist 3 at 160-354 deg/s against 143) or `tcp_speed` (0.51-0.61 m/s against 0.5).
  `crossfade_steps: 1` did not help.

  The door backend now stamps the chunk when inference finishes (`self.now()`), so each step starts
  when it lands, as in training. On 2026-12-11, 6 of 6 dry runs (3 x update 15900, 3 x update 21900) ran to the 8 s timeout:
  - observations every 102-105 ms;
  - peak per-tick speed 1.01-1.12x what each chunk asked;
  - 15900, blind, peaked at 128 deg/s and 0.44 m/s, close to the limits; 21900 at 74 deg/s and 0.34 m/s.

  A chunk whose observation came before a hold is refused (`refused: reset` in `chunks.jsonl`), and
  observations carry `held` until a chunk from after the hold is accepted. Before that rule, one inference slower than ~0.2 s let the stale
  chunk resume the arm and stopped it on `step` (272-425 deg/s). `test_a_chunk_from_before_a_hold_never_resumes_the_arm`
  in `tests/test_loop.py` guards it.

  Do not raise the limits, or edit the generated configs, to make the journey pass.
- The start check ends the dry episode before the arm moves, so this journey cannot show chunk timing,
  the clearance guard or the finish rules. A camera that sees the handle is needed for those.
- Synthetic frames never contain the handle, so the live dry run cannot show detection or success.
  RoboSimStudio's replay tests prove detection.
- The door backend needs `.venv-lerobot` (CPU torch). In `.venv` it fails on import.
- Synthetic cameras report no intrinsics: `door_rl_dry.yaml` adds the D415's and the OAK's. Without
  them `connect` raises `camera 'wrist' reports no intrinsics`.
- `door.yaml`'s real cameras cannot be overridden in one file (the merge keeps their device keys);
  that is why `door_nocams.yaml` removes them first.
