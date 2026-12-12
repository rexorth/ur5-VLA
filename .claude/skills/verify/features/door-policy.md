# Door policy

The `door` backend runs the printer-door RL policy (RoboSimStudio `door_rl`): it reads joints,
gripper, F/T peaks and where the cameras see the cyan handle, and outputs joint targets every
0.1 s. It adds a clearance guard against the printer. It can be driven offline on a recorded
episode (bring-up step 1, docs/door-policy.md) or in the live loop with the arm simulated.

## Sub-features

- `door-offline` replays recorded episode 8 (2026-11-06) through the backend with the deploy
  checkpoint, and saves every step.
- `door-detect` finds the handle in the wrist and base cameras and casts it onto the door's circle;
  the base camera is logged only.
- `door-live-dry` runs a door episode in the live control loop with the arm, gripper and F/T sensor
  simulated and synthetic cameras.
- `door-guard` stops the arm when it would come within `clearance_m` of the printer.

## How to get to it (user POV)

- `.venv-lerobot/bin/python scripts/door_offline.py --ticks ... --frames wrist=... --frames base=... --checkpoint ... --out ...`
- `ur5vla run -c configs/door.yaml -p configs/policy/door_rl.yaml --start printer_view [--shadow]`
  (on the cell; here, through `$E/door_dry.yaml` and `$E/door_rl_dry.yaml`)

## Driving it with ur5v

Preconditions:

- `$V doctor` is OK, including every `door have` line, and `E=$($V new door)` exists.
- Set `RS=../robosimstudio-abhay`, `D=/data/ur5VLA-data/20261106-031031_demo/ep_008/cameras`, and
  `CK=$(python3 -c "import yaml; print(yaml.safe_load(open('configs/policy/door_rl.yaml'))['checkpoint'])")`.

- **Offline replay.** Run
  `$V exec $E --lerobot --label door_offline -- python scripts/door_offline.py --ticks $RS/examples/live/twins/printer_door/ref/ticks_ep008.npz --frames wrist=$D/wrist/rgb --frames base=$D/base/rgb --checkpoint $CK --out $E/door_offline.npz`.
  It takes ~6 s. With update 15900 on 2026-12-10, the log read:
  - `524 steps -> .../door_offline.npz`;
  - `wrist: handle found in 69% of steps, accepted 19% (last at 27.4 s)`;
  - `base: handle found in 100% of steps, accepted 99% ... [logged only]`;
  - the shut door at about `-4 deg`;
  - `contact wrench |F| median 1.34 N`.

  A change to detection, the tool-weight model or the runtime moves these numbers: compare against
  them and explain any difference.
- **Live loop, dry.** Run
  `$V ur5vla $E --lerobot -- run -c $E/door_dry.yaml -p $E/door_rl_dry.yaml --start printer_view -y --max-seconds 6`.
  The log names the checkpoint and its update, `handle camera 'wrist' (on the arm)` and
  `'base' (fixed; LOGGED ONLY ...)`. It moves to the calibration pose, then `printer_view`.
  The journey passes when the episode ends on `timeout`. Read the end reason from the log line and
  from `meta.json`.
- **Clearance guard.** A `clearance` end reason names the point, the distance and the door band. It
  needs a pose near the printer; the synthetic cameras never show the handle, so the door stays at
  its start (shut).

## Gotchas

- **A `step` or `tcp_speed` stop in the first second means the chunk timing has regressed.** Until
  2026-12-11 the door backend set each chunk's start (`ActionChunk.t_start`, then named `t_obs`) to the
  observation's time. The chunk is merged
  ~10-15 ms later, once the policy has run, and the merge drops that part of the step, so one tick
  made it up at 1.6-4.5x the policy's speed. Every live dry episode stopped within 0.3 s, on `step`
  (wrist 3 at 160-354 deg/s against 143) or `tcp_speed` (0.51-0.61 m/s against 0.5).
  `crossfade_steps: 1` did not help.

  `door.py` now stamps the chunk when inference finishes (`self.now()`), so each step starts when it
  lands, as in training. `test_a_door_step_starts_when_its_chunk_lands_at_the_commanded_speed` guards
  it. On 2026-12-11, 6 of 6 dry runs (3 x update 15900, 3 x update 21900) ran to the 8 s timeout:
  - observations every 102-105 ms;
  - peak per-tick speed 1.01-1.12x what each chunk asked;
  - 15900, blind, peaked at 128 deg/s and 0.44 m/s, close to the limits; 21900 at 74 deg/s and 0.34 m/s.

  A chunk whose observation came before a hold is refused (`refused: reset` in `chunks.jsonl`), and
  observations carry `held` until a chunk from after the hold is accepted. Before that rule, one inference slower than ~0.2 s let the stale
  chunk resume the arm and stopped it on `step` (272-425 deg/s). `test_a_chunk_from_before_a_hold_never_resumes_the_arm`
  in `tests/test_loop.py` guards it.

  Do not raise the limits, or edit the generated configs, to make the journey pass.
- Synthetic frames never contain the handle, so the live dry run cannot show detection or success.
  Prove detection with the offline replay.
- The door backend needs `.venv-lerobot` (CPU torch). In `.venv` it fails on import.
- Synthetic cameras report no intrinsics: `door_rl_dry.yaml` adds the D415's and the OAK's. Without
  them `connect` raises `camera 'wrist' reports no intrinsics`.
- `door.yaml`'s real cameras cannot be overridden in one file (the merge keeps their device keys);
  that is why `door_nocams.yaml` removes them first.
- The offline replay applies no actions (the arm follows the recording), so inputs 18-20, 30 and
  32-38 drift from a closed-loop run by design.
