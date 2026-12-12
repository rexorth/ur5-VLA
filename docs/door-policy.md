# The printer-door policy: runbook

A reinforcement-learning policy, trained in RoboSimStudio
(`robosimstudio-abhay/examples/10_ur5_cell/door_rl`), that opens the X1E printer's door with the UR5,
the Axia80, the 2F-85 and the wrist D415. It has no language input and no learned vision. It reads
the joints, the gripper, the Axia80 and the cyan handle's position, which ur5-VLA finds in the
cameras' colour images (the wrist D415; the base OAK once it is calibrated). Every 0.1 s it outputs a
hand velocity and a gripper command.

The training side's design document is `door_rl/DEPLOY.md`. This page covers running the policy from
ur5-VLA.

**The arm moves only with your go.** Follow the steps below in order, and keep the e-stop in hand
from step 3 on.

| File | What it is |
|---|---|
| `configs/door.yaml` | The cell for this task (a master of its own): the joint limits, the TCP speed, gripper force 0.1 and the tool-weight model |
| `configs/policy/door_rl.yaml` | The policy: runtime path, checkpoint, printer pose, the cameras and their handle detectors, gripper calibration, guard, success, door-angle age, time scale |
| `configs/calibration/base_overlay_estimate.yaml` | The base OAK's pose in the robot base frame, read off the sim overlay by eye: an ESTIMATE, so that camera is logged only |
| `src/ur5vla/policy/door.py` | The `door` backend |
| `scripts/door_offline.py` | Bring-up step 1: a recorded episode through the backend, offline |
| `door_rl/door_policy_runtime.py` | The training side's sim-free module (69 inputs, action chain, network loader, tool weight), imported as is |

Run everything from **`.venv-lerobot`**: it has the CPU torch the checkpoint needs, and the policy
runs in-process (no server, about 2 ms per step).

---

## Before the first run

1. **The checkpoint.** `checkpoint:` in `configs/policy/door_rl.yaml` is update 21900 of
   `ppo_door_v5_half`, chosen on 2026-12-11 over `deploy.pt` (update 15900). In simulation it opened the
   door in all 32 attempts at the measured printer pose, and stayed within every limit in 72% of them.
   `connect` checks it takes 69 inputs and logs its sha256 and update number into every episode's
   `meta.json`.
2. **The tool cables.** The policy swings the wrists far beyond the demos. In simulation:
   - wrist 1 goes from -135 to 48 deg (rarely -173 to 52);
   - wrist 3 goes from -146 to 72 deg;
   - wrist 2 passes THROUGH 180 deg in about 99% of episodes, peaking at 202-250 deg for about 2 s
     while the door passes 42 deg.

   The joint limits in `configs/door.yaml` leave wrists 1-3 at the UR5's own -360..360 deg (the
   user's call, 2026-12-10: decided from real testing). The Axia80, D415 and gripper cables have
   not been checked for these rotations. Base, shoulder and elbow are limited to the policy's
   simulated range plus 15 deg.
3. **The printer pose, once per session.** See [Printer pose](#printer-pose) below. The yaml holds
   the training's nominal values. With them, the shut door reads about -4 deg in the offline run.
4. **The F/T calibration pose** is `ft_sensor.tare_q_deg` [0, -90, -90, -90, 90, 0]. The tool-weight
   model (1.324 kg, centre of mass (2.0, -2.6, 54.9) mm) assumes the sensor was zeroed there. `run`
   does this before each episode (`--reuse-tare` skips it while the zero still holds). If anything
   on the tool changes, refit the model (the training side's `axia_twin.compensate`).
5. **The cameras.** Each entry under `cameras:` in the policy file names its calibration file:
   - The wrist D415's hand-eye calibration, `configs/calibration/wrist_handeye.yaml`. `connect` warns
     if it differs from the one the policy trained with.
   - The base OAK's pose, `configs/calibration/base_overlay_estimate.yaml`. This is the sim overlay's
     viewpoint, set by eye, and about 4 deg (over 10 cm at the handle) off on episode 8. So the base
     camera has `fuse: false`: its detections are logged (`look.base`) but not given to the policy.
     `connect` refuses `fuse: true` with a file marked `calibrated: false`. An eye-to-hand calibration
     must replace the file first.

   Intrinsics come from the cameras themselves.

## Bring-up, in order

### Step 1: offline, a recorded episode (nothing connects)

```
.venv-lerobot/bin/python scripts/door_offline.py \
    --ticks ../robosimstudio-abhay/examples/live/twins/printer_door/ref/ticks_ep008.npz \
    --frames wrist=/data/ur5VLA-data/20261106-031031_demo/ep_008/cameras/wrist/rgb \
    --frames base=/data/ur5VLA-data/20261106-031031_demo/ep_008/cameras/base/rgb \
    --checkpoint <ckpt.pt> --out door_offline_ep008.npz
```

This feeds the recorded joints, gripper, F/T and wrist frames to the backend every 0.1 s, exactly as
the live loop would, and saves every step (the 69 inputs, the action, the door angle, the handle
detections). The training side compares the npz with its twin replaying the same joints.
`--no-policy` runs the inputs only, with no checkpoint. The arm follows the recording, not the
actions, so rows 18-20, 30 and 32-38 differ from a closed-loop run.

Check:
- The summary's handle detections are accepted while the door is shut, a few mm off the circle.
- The door angle reads about 0 deg while the door is shut.
- The free-space contact wrench is a newton or two.

### Step 1b: `policy-check` on the live sensors (read-only)

```
.venv-lerobot/bin/ur5vla policy-check -c configs/door.yaml -p configs/policy/door_rl.yaml -n 5
```

The arm connects receive-only and the gripper read-only, so nothing moves. This runs five steps on
the live joints, gripper, Axia80 and D415. Nothing is executed, so the targets drift further from
the arm with each step; that is expected.

### Step 2: shadow mode

```
.venv-lerobot/bin/ur5vla run -c configs/door.yaml -p configs/policy/door_rl.yaml \
    --start printer_view --shadow --max-seconds 20
```

- **Before each episode the arm still moves, after your confirmation:** first to the F/T
  calibration pose (to zero the sensor), then to `printer_view`.
- **During the episode, nothing is sent:** no servoJ and no gripper command. The policy runs on the
  live sensors with every safety check on its targets.
- The episode records what would have been sent (`ticks.npz` `q_cmd`, `g_cmd`) and every step's
  inputs (`chunks.jsonl`, see [Logs](#logs)).
- The arm stays at `printer_view`. `run` holds the arm's control connection, so it can't be
  teleoperated during a shadow episode. To look from other poses, add them to
  `robot.start_poses` and pass `--start`.

Check:
- The targets are smooth and stay inside every box (a violation ends the episode, as it would live).
- The handle is found from `printer_view`.
- The contact wrench in free space is near zero at every wrist angle.
- `f_peak` / `tau_peak` stay a few N / a few tenths of N m.

The arm doesn't follow its targets in shadow mode, so once they lead it by 0.3 rad the chain
re-anchors to the measured joints (`reanchored` in the log). That is expected here.

### Step 3: slow, the approach only

In `configs/policy/door_rl.yaml`, set `time_scale: 2` (or 3). Each 0.1 s policy step then takes
0.2 s (0.3 s). The policy's own clock is slowed to match, so each step looks to it as in training.
Give `--max-seconds` 55 x the scale.

```
.venv-lerobot/bin/ur5vla run -c configs/door.yaml -p configs/policy/door_rl.yaml \
    --start printer_view --max-seconds 110
```

- There is no contact-force stop for this task. The force stop is the raw F/T limit, 100 N / 5 N m
  on the reading's norm with the tool's weight included (`safety.ft_limit_n/_nm`).
- Watch the approach, and end the episode with **[d]** before the fingers reach the handle.
- Keep the e-stop in hand.

### Step 4: the door

`time_scale: 1`, supervised, the e-stop in hand. Everything is logged.

## What stops an episode

These are in addition to ur5-VLA's usual checks (e-stop, the robot's own stops, data loss, step
size, TCP speed, the joint and TCP boxes, gripper and F/T faults). All of them are SafetyLayer
checks, so they hold whatever the backend asks:

| Reason | What | Set in |
|---|---|---|
| `force` / `torque` | The raw reading's norm, tool weight included: 100 N / 5 N m. (`configs/door.yaml` sets no `contact_limit_n/_nm`, the per-axis stop with the weight taken off) | `safety.ft_limit_n`, `ft_limit_nm` |
| `clearance` | The flange, D415, wrist, mid-forearm or elbow within 2 cm of the printer's case, AMS or door glass. The door may be anywhere within `door_rate_deg_s` (50 deg/s, the training's 99.9th percentile) x the time since it was last seen of that angle (from the episode's start: shut), and the check takes the worst of that band. It checks the measured joints and every target, every tick | `policy.clearance_m`, `door_rate_deg_s`, `door_range_deg` |
| success (`PolicyDone`) | The door seen at 90 deg or more for 1 s. A door angle older than 0.5 s doesn't count | `policy.success_deg`, `success_hold_s`, `door_max_age_s` |
| timeout | 55 s (the training's 550 steps) | `control.max_episode_s` / `--max-seconds` |

After any hold (a pause, a dropped chunk), the policy's chain restarts from the measured joints
rather than from its old target.

## Printer pose

The policy needs the printer frame in the robot's base frame. The frame's origin is on the table under the
middle of the printer's front, +x points out of the front, and +y points along the front toward the
handle. `printer:` in `configs/policy/door_rl.yaml` holds the origin's x and y and the yaw of +x.

Measure the frame once per session, before any real run. The policy trained with the printer anywhere
within 4 cm and 6 deg of nominal, but it was always told where the printer was. A wrong `printer:` is
therefore a wrong input, even when the real printer is inside that range. `connect` warns beyond 6 deg.

## Logs

Each episode directory holds the usual `ticks.npz`, `chunks.jsonl`, `events.jsonl` and `meta.json`.

`chunks.jsonl` has one line per policy step, and its `info` holds:

| Key | What |
|---|---|
| `x` | The 69 inputs |
| `a` | The action (7) |
| `wrench` | The compensated contact wrench |
| `f_peak`, `tau_peak` | The window's load peaks |
| `closure` | The gripper as the policy reads it (0 open, 0.98 shut on nothing) |
| `door_deg` | The door angle estimate |
| `handle_live`, `handle_age_s` | The handle position the policy uses, and its age |
| `look` | Per camera with a new frame: the chosen blob's pixel, size, ray hit, distance off the circle and range, whether it was accepted and fused, and why it was rejected if it was |
| `door_age_s`, `door_band_deg` | How old the door angle is, and the band of angles the guard assumes |
| `held` | Whether the arm was held before this step |
| `reanchored` | Whether the chain re-anchored to the measured joints |
| `step` | The step number |

`ticks.npz` also gains `ft_min` / `ft_max`: each tick's per-axis extremes of the 2 ms bins.
`meta.json` records the checkpoint and runtime sha256, the printer pose, the hand-eye and the tool
model.

## Known limits

- **The door angle goes stale while the hand works the handle.** The wrist camera is then 9-13 cm
  from the handle, closer than its detector accepts (from 0.2 m). The base camera is logged only
  until it is calibrated. Even calibrated, the training sim finds the arm blocking its view of the
  handle in 93% of the swing. So during the swing:
  - Success can't fire until a camera sees the door again.
  - The guard's door band widens by 50 deg each second, so it may stop the episode where the arm
    passes near where the door could be.

  The user decided the door angle comes from the cameras, not inferred from the hand. A tag on the
  door, away from the handle, is under discussion with the training side.
- **With the nominal printer pose, the shut door reads about -4 deg** (episode 8, offline).
  Measuring the printer pose should remove it.
- **Dry runs** (`--dry-run`): the simulated F/T sensor reads zero, so the compensated wrench shows
  minus the tool's weight change (up to about 26 N).
