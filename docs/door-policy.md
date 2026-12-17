# The printer-door policy: runbook

A reinforcement-learning policy, trained in RoboSimStudio
(`robosimstudio-abhay/examples/10_ur5_cell/door_rl`), that opens the X1E printer's door with the UR5,
the Axia80, the 2F-85 and the wrist D415. It has no language input and no learned vision. It reads
the joints, the gripper, the Axia80 and the cyan handle's position, which it finds in the cameras'
colour images (the wrist D415; the base OAK once it is calibrated). Every 0.1 s it outputs a
hand velocity and a gripper command.

RoboSimStudio owns the policy and everything about the door: the handle detector, the door estimate,
the finish rules and the printer-clearance guard. They are one class, `DoorBackend`, in
`door_rl/door_backend.py`, which `configs/policy/door_rl.yaml` loads by file path. Its design
document is `door_rl/DEPLOY.md` (section 13 lists every policy key). ur5-VLA is the hardware layer:
the cameras and their calibration, the F/T sensor, the safety limits, the loop and the logs. This
page covers running it from ur5-VLA.

**The arm moves only with your go.** Follow the steps below in order, and keep the e-stop in hand
from step 3 on.

| File | What it is |
|---|---|
| `configs/door.yaml` | The cell for this task (a master of its own): the joint limits, the TCP speed, gripper force 0.1, the tool-weight model and the cameras' calibration files |
| `configs/policy/door_rl.yaml` | The policy: the backend file, the checkpoint (26400), the printer pose, the cameras' detectors, the gripper calibration, the clearance guard, the time scale |
| `configs/calibration/base_overlay_estimate.yaml` | The base OAK's pose in the robot base frame, read off the sim overlay by eye: an ESTIMATE, so that camera is logged only |
| `door_rl/door_backend.py` | RoboSimStudio's `DoorBackend`, loaded by file path. It imports `door_policy_runtime.py` (69 inputs, action chain, network loader, tool weight) from the same folder |

The tests that replay a recorded episode through the backend, offline, are RoboSimStudio's:
`door_rl/test_real_replay.py` and `door_rl/test_offline_baseline.py`.

Run everything from **`.venv-lerobot`**: it has the CPU torch the checkpoint needs, and the policy
runs in-process (no server, about 2 ms per step).

---

## Before the first run

1. **The checkpoint.** `checkpoint:` in `configs/policy/door_rl.yaml` is `candidate_26400.pt` of
   `ppo_door_v9_ring`. It opens the door, lets go and backs off. The backend picks its finish rule
   from the checkpoint's own settings (`DEPLOY.md` section 8).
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
   the last touch measurement (its comment has the date). Measure it again whenever the printer may have moved: the
   backend's start check ends the episode before any motion if the shut handle is not where this pose
   puts it.
4. **The F/T calibration pose** is `ft_sensor.tare_q_deg` [0, -90, -90, -90, 90, 0]. The tool-weight
   model (1.324 kg, centre of mass (2.0, -2.6, 54.9) mm) assumes the sensor was zeroed there. `run`
   does this before each episode (`--reuse-tare` skips it while the zero still holds). If anything
   on the tool changes, refit the model (the training side's `axia_twin.compensate`).

   To check the model, or refit it from readings at many poses instead of one episode, run
   `ur5vla ft-weight -c configs/door.yaml` ([procedures 3.10b](procedures.md#310b-ur5vla-ft-weight)).
   It moves the arm through the orientations this policy reaches (wrist 2 from 50 to past 180 deg),
   reads the F/T sensor at each, and prints the leftover of the current model, then the refit's
   `tool_mass_kg` and `tool_com_m` to paste. It never writes the config. Leftovers within the
   training's own noise (about 1.5 N per force axis and 0.08 N·m per torque axis) are acceptable.
5. **The cameras.** Each camera the policy looks in names its calibration file under `cameras:` in
   the run config (`configs/door.yaml`), as `calibration:`. The policy file holds only its detector
   and `fuse`:
   - The wrist D415's hand-eye calibration, `configs/calibration/wrist_handeye.yaml`. The backend warns
     if it differs from the one the policy trained with.
   - The base OAK's pose, `configs/calibration/base_overlay_estimate.yaml`. This is the sim overlay's
     viewpoint, set by eye, and about 4 deg (over 10 cm at the handle) off on episode 8. So the base
     camera has `fuse: false`: its detections are logged (`looks.base`) but not given to the policy.
     With `fuse: true` and a file marked `calibrated: false`, the backend warns and still only logs the
     camera. An eye-to-hand calibration must replace the file first. See [Base camera](#base-camera).

   Intrinsics come from the cameras themselves. A camera that reports none (a dry run's synthetic
   one) takes `intrinsics: {fx, fy, cx, cy, width, height}` from its run-config entry. `connect`
   refuses a policy camera with no calibration or no intrinsics.

## Bring-up, in order

### Step 1: offline, a recorded episode (nothing connects)

This step is RoboSimStudio's. Run `door_rl/test_real_replay.py` (the recorded real runs through the
detector and estimator, against what ur5-VLA logged) and `door_rl/test_offline_baseline.py` there.
`DEPLOY.md` section 0 lists the other tests. Nothing in ur5-VLA replays an episode through the door backend.

### Step 1b: `policy-check` on the live sensors (read-only)

```
.venv-lerobot/bin/ur5vla policy-check -c configs/door.yaml -p configs/policy/door_rl.yaml -n 5
```

The arm connects receive-only and the gripper read-only, so nothing moves. This runs five steps on
the live joints, gripper, Axia80 and D415. Nothing is executed, so each step starts from the measured joints (the check marks the arm held), not from the last target.

To check the estimates by hand, add `--step` (it ignores `-n`):

```
.venv-lerobot/bin/ur5vla policy-check -c configs/door.yaml -p configs/policy/door_rl.yaml --step
```

Each time you press Enter, it takes one observation and prints what the backend put in `chunk.info`
for it. Type `q` then Enter to stop.

1. Move the arm to `printer_view` with the door shut.
2. Press Enter. The first observation takes the door as shut, as an episode does.
3. Open the door by hand to a known angle, then press Enter again. Repeat at other angles.

For each observation it prints the `info` keys one per line (the 69 inputs show as
their shape). The ones to read are `door_deg` (the door angle estimate), `door_band_deg`, `looks` (for
each camera, the cyan blob it found: its pixels, its distance, how far its ray lands off the handle's
circle, and whether it was taken or why it was rejected; the base camera is logged only), `checks` and
`closure`. When the policy would end the episode there, it prints the reason.

### Step 2: shadow mode

```
.venv-lerobot/bin/ur5vla run -c configs/door.yaml -p configs/policy/door_rl.yaml \
    --start printer_view --shadow --max-seconds 20
```

At the start the backend checks the printer pose: it holds the arm for up to 1.5 s while it looks for the
handle. The episode ends as `printer_pose_off` or `handle_not_seen` before any motion if the handle is not
where the pose puts it.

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
- The contact wrench in free space is near zero at every wrist angle: inputs `x[21:27]` in the chunk's
  `info` are the compensated wrench (force / 20 N, torque / 2 N m).
- The window peaks, `x[27]` and `x[28]` (the largest force over 100 N and torque over 5 N m), stay small
  (DEPLOY.md section 4).

The arm doesn't follow its targets in shadow mode, so once they lead it by 0.3 rad the chain
re-anchors to the measured joints (`reanchored` in the log). That is expected here.

### Step 3: slow, the approach only

`time_scale: 2` in `configs/policy/door_rl.yaml` runs at half speed: each 0.1 s policy step takes 0.2 s,
and the policy's own clock slows to match. `control.max_episode_s` is 112 (the policy's 55 s at half
speed, plus up to 1.5 s of start check).

```
.venv-lerobot/bin/ur5vla run -c configs/door.yaml -p configs/policy/door_rl.yaml \
    --start printer_view --max-seconds 112
```

- There is no contact-force stop for this task. The force stop is the raw F/T limit, 100 N / 5 N m
  on the reading's norm with the tool's weight included (`safety.ft_limit_n/_nm`).
- Watch the approach, and end the episode with **[d]** before the fingers reach the handle.
- Keep the e-stop in hand.

### Step 4: the door

`time_scale: 1` (and `control.max_episode_s: 57`), supervised, the e-stop in hand. Everything is logged.

## What stops an episode

These are in addition to ur5-VLA's usual checks (e-stop, the robot's own stops, data loss, step
size, TCP speed, the joint and TCP boxes, gripper and F/T faults). The backend's rules (`DEPLOY.md`
sections 8, 9 and 15):

| Reason | What |
|---|---|
| `force` / `torque` | ur5-VLA's: the raw reading's norm, tool weight included: 100 N / 5 N m (`safety.ft_limit_n`, `ft_limit_nm`). `configs/door.yaml` sets no `contact_limit_n/_nm` |
| `clearance` | The backend's guard, which ur5-VLA's safety layer runs on the measured joints and every target, every tick. The flange, D415, wrist, mid-forearm or elbow within `clearance_m` (2 cm) of the printer's case, AMS or door glass. The door may be anywhere within `guard_rate_deg_s` (50 deg/s) x the time since it was last seen of that angle, from 0 to 120 deg; the check takes the worst of that band |
| `printer_pose_off`, `handle_not_seen` | The start check, before any motion: the shut handle is more than 25 mm from where `printer:` puts it, or no fused camera saw it within 1.5 s |
| `released` | Once the confirmed door angle has reached 90 deg: the gripper is open, the door is at 85 deg or more and the fingertip is 10 cm out past the door's outermost point. The expected end |
| `release_late` | 3 s of policy time after the door first reached 90 deg, if `released` never fired (the backstop) |
| `timeout` | 55 s of policy time (`timeout_s`), counted from the first policy step |

The confirmed door angle is the lowest of the last two accepted sightings from different frames, so one
false sighting ends nothing. After any hold (a pause, a dropped chunk), the policy's chain restarts from
the measured joints rather than from its old target.

## Base camera

The base OAK sees the handle through the whole swing, while the wrist camera loses it, so fusing its
sightings would give the policy the door's angle all the way. That needs the OAK's pose to a few
millimetres, which the sim-overlay estimate does not give (the shut handle casts about 137 mm off the
circle). `ur5vla calibrate-basecam` measures it with an AprilTag held on the gripper; the full
procedure is [3.13](procedures.md#313-ur5vla-calibrate-basecam).

```bash
ur5vla calibrate-basecam -c configs/door.yaml -p configs/policy/door_rl.yaml --tag-size 0.13
```

1. Measure the printer pose first (the check at the end compares against it).
2. Run the command, capture 12 to 15 views, and finish with the arm out of the camera's view of the handle.
3. If the fit is good, it writes `configs/calibration/base_eye_to_hand.yaml` and prints the policy
   lines to change. It edits no config. Paste the calibration under `cameras.base` in `configs/door.yaml`:

   ```yaml
       calibration: configs/calibration/base_eye_to_hand.yaml
   ```

   and these in the policy file (`max_off_circle_m` is one top-level key for every camera):

   ```yaml
   cameras:
     base:
       fuse: true
   ```
4. Run `policy-check` ([step 1b](#step-1b-policy-check-on-the-live-sensors-read-only)) and watch
   `looks.base`: the shut handle should show under 20 mm off the circle. Only then run with the camera fused.

Redo it whenever the OAK or its mount is touched. Do not fuse on a calibration the command refused.

## Printer pose

The policy needs the printer frame in the robot's base frame. The frame's origin is on the table under the
middle of the printer's front, +x points out of the front, and +y points along the front toward the
handle. `printer:` in `configs/policy/door_rl.yaml` holds the origin's x and y and the yaw of +x.

Measure the frame once per session, before any real run. The policy trained with the printer anywhere
within 4 cm and 6 deg of nominal, but it was always told where the printer was. A wrong `printer:` is
therefore a wrong input, even when the real printer is inside that range. The start check ends the episode when the shut handle reads more than 25 mm from where `printer:` puts it. With the 13-17 mm bias seen on real runs, that catches a pose error of about 8 to 42 mm depending on its direction (DEPLOY.md section 15). It catches gross errors only; it does not replace measuring.

### Measure it by touch

`ur5vla locate-printer` records six touches in freedrive and fits the frame to the printer model in the
door backend's runtime (`door_policy_runtime.py`). Every touch uses the closed fingertips with the wrist camera on top.

1. Shut the door.
2. Close the gripper fully: `.venv-lerobot/bin/ur5vla gripper -c configs/door.yaml --close`.
3. Start the tool:

	```
	.venv-lerobot/bin/ur5vla locate-printer -c configs/door.yaml -p configs/policy/door_rl.yaml
	```

4. Answer yes to start freedrive, and hold the arm. It goes limp.
5. For each point the tool names, put the fingertips where it says and press **Enter**. Press **d** to
   go to the next point.
6. Read the report. If it shows `CHECK THE TOUCHES`, redo the points it names.
7. Copy the `printer:` line it prints into `configs/policy/door_rl.yaml`. The tool never writes a config file.

The six points, in the order the tool asks for them:

| Label | Point | Tool | Touch with |
|---|---|---|---|
| `door_top_hinge` | Top corner of the door glass, hinge side (left, looking at the door) | Pointed down at the door | Fingertips' top edge, slid up to the glass's top edge |
| `door_top_handle` | Top corner of the door glass, handle side | Pointed down at the door | Fingertips' top edge, slid up to the glass's top edge |
| `door_bottom_handle` | Bottom corner of the door glass, handle side | Pointed down at the door | Fingertips' top edge, slid down to the glass's bottom edge |
| `door_bottom_hinge` | Bottom corner of the door glass, hinge side | Pointed down at the door | Fingertips' top edge, slid down to the glass's bottom edge |
| `handle_front` | Front of the cyan handle, halfway up | Pointed down at the door | Fingertips' top edge |
| `handle_top` | Top end of the cyan handle | Level | Underside of the fingertips |

At a door corner, put the middle of the top edge on the glass's side edge.

The fingertips' top edge is the edge of their end on the camera side. "Pointed down at the door" means
pitch -10 to -60 deg, about -30 deg, and square to the door. The live line shows the pitch and the roll. Keep
the roll within 5 deg of 0, so the camera stays on top.

The tool computes each touch from the joint angles and two dimensions of the closed fingertips:

- `printer_pose.TIP_M`, 262 mm from the flange to the end: 255 mm from the CAD model plus 7 mm of soft grip.
- `printer_pose.GRIP_HALF_M`, half of the 27.5 mm from the top face to the bottom face. The fingers close
  along flange x and the camera is on flange -y, so the top face is at flange y = -13.75 mm.

When the fingertips point down at the door, their top edge reaches the glass first, at any pitch. The
pitch therefore does not have to be exact. Only the roll and the turn from square do. The bottom corners
cannot be touched with a level tool. The glass ends 33 mm above the table, and a level tool there puts the
F/T sensor's mount 2.4 mm from the table. This was checked in the CAD model,
`../ur5-workspace/scene_real.xml`. Pointed 30 deg down, the lowest point is the fingertips, 20 mm above the
table.

The fit uses the four door corners only. The report gives each point's distance from the fitted model,
and each touch's pitch, roll, and turn from square. It shows `CHECK THE TOUCHES` in three cases:

- A door corner is more than 10 mm from where the other corners put it. A corner touched out of order gives this.
- The fit turns the printer to face away from the robot. Touching the hinge-side and handle-side corners
  the wrong way round gives this, with no residual at all.
- A touch's pitch is outside its range, or its roll or turn is more than 5 deg. A different part of the
  fingertips then touched than the one the fit uses.

The handle touches pin only part of the handle's position. The front touch gives the handle's x and y,
and the top touch gives its z. The handle's bottom end stands on a 10 mm foot in the model and cannot be
touched. The report gives the handle's offset from the model handle in the printer frame. The policy
reads the shut handle's position from `printer:`. So when the handle is more than 5 mm off, the report
also prints the `printer:` line that puts the model handle on the touched handle, at the fitted yaw.

A wrong `TIP_M` moves the fitted printer along the tool's direction, by the same amount. To use a
different length, give it with `--tip-m L`.

`ur5vla probe-table -c configs/door.yaml` measures the length. Point the tool straight down with the
fingertips 5 to 50 mm above the table, then run it. It closes the gripper, asks, and lowers the tool at
5 mm/s until the F/T sensor reads 2 N more than it did at the start. It then goes back up and prints the
`--tip-m` value. It stops at most 15 mm past where a 262 mm fingertip would meet the table. It never
tares the F/T sensor. The length is measured against the table height `--table-z`, which defaults to
-14 mm, the wrist camera's plane fit of the table.

Every session saves its touches, with the joint angles of each, to
`<logging.root>/printer_pose/<time>.json`. To recompute a saved session without the robot, for example
after a change to the printer model, run:

```
.venv-lerobot/bin/ur5vla locate-printer -c configs/door.yaml -p configs/policy/door_rl.yaml --record FILE
```

### Locate it with a tag, per run

Touching takes minutes. With AprilTags (36h11 family, the same as the hand-eye calibration's) fixed to the
printer's case, the wrist camera finds the printer in a few seconds instead. `ur5vla tag-printer` has two
steps, and it never moves the arm and never writes a config file. It reads the joints only, like `policy-check`.

**Where to put the tags.** Anywhere on the case that the wrist camera can see from `printer_view`: the code
assumes nothing about where. Each tag id is registered on its own, so tags can be on different faces and at
any angle, and need no measured spacing. Fix them rigidly (a tag that flexes or slips is an error you
cannot see). Use several if you can, and the biggest the case has room for: a 36 mm tag at 30 cm is about 70 pixels across,
and its rotation out of the plane is the weak part of the pose. A 60 to 100 mm tag
seen from `printer_view` is much better. Measure the black square's edge with calipers and give it as
`--tag-size`: a wrong size scales the camera-to-tag distance, which looks like a plausible pose.

**Register, once, after a touch measurement.** Print each tag, fix it, measure the printer by touch (above)
and paste its `printer:` line into the policy file, or keep the touch record. Then put the arm at a pose
where the wrist camera sees the tag(s), for example `--start printer_view` on `run`, or by hand, and run:

```
.venv-lerobot/bin/ur5vla tag-printer register -c configs/door.yaml -p configs/policy/door_rl.yaml \
    --tag-size 0.060 [--record <logging.root>/printer_pose/FILE.json] [--views 3]
```

It takes 15 frames (`--frames`) from each view and detects the tags. For each tag, it finds the one pose in
the printer frame whose corners best match every frame of every view, and prints how far the corners miss
that pose (RMS, in pixels). It saves the poses and the tag size to
`<logging.root>/printer_tag/registration.json`. The printer must be where the `printer:` line (or
`--record`) says it is, and must not move afterwards relative to the tags. It refuses to save a tag whose
corners miss by more than 1 px RMS. That means the printer, the tag, or the arm moved during a view, or the
views disagree because the hand-eye is off.

**Register from 2 or 3 views.** A tag seen nearly square on hardly moves its corners when it tilts a degree
or two, so from one such view its tilt in the printer frame is poorly determined. In a test with one 80 mm
tag square on at 0.45 m, one view put the tag's tilt 1.8 deg out. Locating from the same arm pose cancels
most of that error, because the camera sees the same picture. From arm poses 12 to 20 deg away, the printer
came out up to 7 mm off, and no check caught it. Two more views, from 20 to 25 deg to the side, brought the
tilt error to 0.1 to 0.5 deg and the error from other poses to 4 mm or less, mostly under 2 mm. `register` prints
a WARNING when a tag was seen from one view within 20 deg of square on. `--views N` lets you freedrive to N
poses, press **Enter** then **d** at each, and hold still while it captures.

**Locate, each run.** Put the arm at the pose you registered from (`printer_view`) and run:

```
.venv-lerobot/bin/ur5vla tag-printer locate -c configs/door.yaml -p configs/policy/door_rl.yaml
```

The printer stands level on the table, so locate does not solve for a full 6-DOF pose. It finds the x, y,
and yaw of a level printer at the registered table height whose tags put their corners closest to the
corners detected, over every tag, frame, and view. The old way solved each tag on its own and inverted the
chain, which multiplies the tag's rotation error by the tag's distance from the printer origin. In the test
above, a 1.8 deg tag error put the printer 2 cm off, and the checks passed it.

It prints the `printer:` line to paste, the RMS corner error of that fit, the checks below, what the frames
can and cannot show, and the change from the policy file's `printer:` line. It exits non-zero, with no line
to paste, when no registered tag is in view, or when any of these fails:

- The level printer misses the detected corners by more than 1 px RMS. The printer is not standing level
  where it was registered, a tag moved on the case, or the hand-eye is wrong.
- The tags, each solved on its own, tilt the printer frame more than 2 deg. A tag that was bumped, or peeled
  off and stuck back, shows here. A tag seen square on can trip this check by itself, because its own solve
  is that uncertain. If the corner fit is good, add a view or a second tag.
- The tags are more than 10 mm off the height they were registered at. The printer is not on the table, a
  tag moved, or the tag size or hand-eye is wrong.
- The independent sightings disagree by more than 5 mm or 1.5 deg RMS. An independent sighting is one tag
  from one view. The frames of one view repeat that view's error, so their agreement shows nothing about
  accuracy. With one tag from one view, locate says that there is nothing independent to check against.

**How accurate to expect.** In tests with one 80 mm tag square on at 0.45 m, about 0.5 m from the printer
origin, locate from the registration pose came within 1.5 mm and 0.13 deg after seven moves of up to 4 cm
and 4 deg. The worst move found was 2.9 mm and 0.35 deg off. That error comes from the detected corners,
not the fit: with the tag's true pose in place of the registration, the error is 3.2 mm. In that geometry,
each pixel of corner error moves the printer about 8 mm and 1 deg, and the detector finds corners to about
0.2 px. Yaw is the weak part. It comes mostly from how far the tag turns within its own plane, and the
farther the tag is from the printer origin along the table, the more a yaw error moves x and y. A larger
tag, a tag nearer the bottom middle of the front face, a second tag, or `--views` at locate all help. Add the
hand-eye error (`wrist_handeye.yaml`, a few mm), most of which cancels when you locate from the pose you
registered from. The policy trained with the printer within 4 cm and 6 deg. To check it on the cell: after
registering, move the printer a few centimetres, run `locate-printer` by touch and `tag-printer locate`, and
compare the two `printer:` lines. Do this again whenever the hand-eye is recalibrated or a tag is touched,
and register again after either.

## Logs

Each episode directory holds the usual `ticks.npz`, `chunks.jsonl`, `events.jsonl` and `meta.json`.

`chunks.jsonl` has one line per policy step. Its `info` is whatever the backend put in `chunk.info`.
`DoorBackend` logs `x` (the 69 inputs), `a` (the action), `closure`, `door_deg`, `door_age_s`,
`door_band_deg`, `handle_live`, `looks` (per camera with a new frame: the blob, its ray hit, how far off
the circle, whether it was accepted and fused, and why not), `checks`, `held`, `reanchored` and `step`.
During the start check each hold chunk has `hold: true`, `held_steps`, `looks`, `checks` and `door_deg`.
`DoorBackend.infer` in `door_backend.py` is the source.

`ticks.npz` also gains `ft_min` / `ft_max`: each tick's per-axis extremes of the 2 ms bins.
`meta.json` records what the backend reports on connect. When the backend ends the episode, the
outcome's `result.detail.measured` holds what it measured (the door angle, the looks, the pose check).

## Known limits

- **The door angle goes stale while the hand works the handle.** The wrist camera is then 9-13 cm
  from the handle, closer than its detector accepts (from 0.2 m). The base camera is logged only
  until it is calibrated. So during the swing no finish rule can fire until a camera sees the door
  again, and the guard's door band widens by 50 deg each second, so it may stop the episode where the
  arm passes near where the door could be. `timeout` and `release_late` still end it.
- **Dry runs** (`--dry-run`): the simulated F/T sensor reads zero, so the compensated wrench shows
  minus the tool's weight change (up to about 26 N).
