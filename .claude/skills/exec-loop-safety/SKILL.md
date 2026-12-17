---
name: exec-loop-safety
description: Exhaustively check the control loop's execution thread (ControlLoop._exec_loop in src/ur5vla/control/loop.py), the code that streams servoJ to the UR5, against six promises, in every sequence of outcomes up to 3-4 ticks. Use after any change to loop.py's execution thread, its stops, holds, shadow mode or --on-violation handling, or to how it calls the arm, gripper, F/T sensor, SafetyLayer or ChunkBuffer. Offline; touches no hardware.
---

# Execution-thread safety check

## What it proves, in plain words

`_exec_loop` is the only code that sends the arm anything during a policy episode. The check runs the
**real** `_exec_loop`, but feeds it stand-ins for everything it reads or calls: the arm, gripper,
F/T sensor, SafetyLayer, chunk buffer and recorder, and the flags other threads set. It tries
**every** sequence of their answers, including every exception they can raise, for up to 3 ticks
(`--ticks 4` for a deeper run). It does this under all 9 run modes: `--on-violation stop|ignore|pause`
x `--shadow` x compliance, less shadow with compliance, which the constructor refuses. Each run is
held to six promises:

| Property | Promise | Harm if broken |
|---|---|---|
| P1 refused-never-sent | servoJ only gets a target the SafetyLayer accepted this tick, or one `--on-violation ignore` may drive through (soft and sendable), or, on a settle tick without compliance, the command already sent | the arm is sent a target a safety limit refused |
| P2 stop-ends-in-servostop | when the thread exits, servoJ is not left active: a servoStop follows the last accepted servoJ (not in shadow) | the controller keeps servoing after the episode is over |
| P3 shadow-sends-nothing | `--shadow` never calls servoJ, servoStop or the gripper | a "nothing moves" bring-up run moves the arm |
| P4 hard-stop-is-final | after an e-stop, a hard state violation (robot stopped) or a gripper / F/T fault, nothing more is sent, the thread ends, and the episode ends as `estop` or `safety` | the arm keeps moving through an e-stop or a fault |
| P5 gripper-gets-finite | the gripper is never commanded a NaN or inf value | the Robotiq conversion raises mid-tick, and a dry run silently drives a NaN gripper |
| P6 refused-target-dropped | a target the SafetyLayer refused, that the loop holds on (`pause`, or `ignore` of a NaN) rather than ending or driving through, is dropped from the buffer (`buffer.reset`) that tick, in any mode | a NaN stays in the buffer and blends into every later chunk, so nothing is sent again; a refused resume target leaves the next observation without `held`, so the door chain steps on from targets the arm never reached and the arm never resumes (#7, #8) |

Other threads reach `_exec_loop` only through flags it reads once a tick: `running`, `estop`,
`_stale` and `_watchdog_deadline`, plus `buffer.sample()`. A choice at each read therefore covers
every interleaving with the inference and main threads, at tick granularity.

## Run it

From the repo root (no GPU, no network, no robot; about 15 s):

```
.venv/bin/python verification/exec_loop/check.py              # 3 ticks: every change
.venv/bin/python verification/exec_loop/check.py --ticks 4    # ~4 min: before trusting a change to holds/stops
.venv/bin/python verification/exec_loop/check.py --mutants    # ~2 min: shows each property can still fail
```

It exits 0 on `PASS`, and 1 with one `FAIL` block per broken property. Each block gives the number
of failing runs and the simplest run, one line per tick: each choice as `point=value`, in the order
`_exec_loop` met them, then `=>` what broke. `--mutants` runs six broken variants of `loop.py`, built
in memory. Each must be `CAUGHT`, failing its property in more runs than the code as it is.

## Fixed finding (2026-12-10): a NaN gripper left servoJ running

Before the fix, P2 failed in 952 of 62,862 runs at 3 ticks. The simplest run:

```
tick 1: ... buffer.sample=target_nan_gripper, safety.check_command=None, arm.servo_j=ok
=> the thread exited on ValueError('cannot convert float NaN to integer') with servoJ still active
```

A chunk's gripper value was NaN, and `SafetyLayer.check_command` checked only the joints. The joints
passed and `servo_j` succeeded. Then `RobotiqGripper.command` raised on `int(round(nan))` before
`_exec_loop` set `mode = Mode.SERVO`. The `finally` stops servoJ only when `mode == Mode.SERVO`, so on
the first send of an episode, or the first after a hold, servoJ was left running.

Two changes fixed it:
1. `_exec_loop` sets `mode, sent = Mode.SERVO, q_cmd` right after `servo_j` succeeds, before
   `self.gripper.command(g_cmd)`. Any exception after a successful servoJ now ends in servoStop.
   `test_gripper_failure_after_servoj_still_ends_in_servostop` in `tests/test_loop.py` guards it.
2. `check_command` takes `gripper=` and refuses a non-finite gripper as `invalid_target`, like a
   non-finite joint. Both rules live in `non_finite_target` in `safety.py`, which the stand-in also
   calls. `_exec_loop` passes `gripper=g_next`. The two `test_nan_gripper_target_*` tests
   in `tests/test_loop.py` guard it.

P5 was added with the fix. Its mutant drops `gripper=g_next` from `_exec_loop`, and P5 then fails.

This check cannot see the first change on its own. With `gripper=g_next` in place, no NaN reaches
`gripper.command`, and the stand-in gripper raises only on NaN, as the real `RobotiqGripper.command`
does. If `mode, sent = Mode.SERVO, q_cmd` moves back below `self.gripper.command(g_cmd)`, this check
still passes. `test_gripper_failure_after_servoj_still_ends_in_servostop` fails.

## Fixed finding (2026-12-12): a target refused outside SERVO stayed in the buffer

The hold branch reset the buffer only when `mode == Mode.SERVO`. Under `--on-violation pause` (or
`ignore` of a NaN), a target refused while the arm held or had not started stayed in the buffer:
- a NaN chunk blended into every later chunk (0 x NaN is NaN), so the arm got nothing more (#8);
- a refused resume target never moved the reset count, so the next observation did not carry
  `held`, and a backend that steps on from its own targets kept asking for targets the arm never
  reached (#7).

The hold branch now also resets the buffer when this tick's target was refused while not servoing
(`elif target is not None:`). P6 was added with the fix; its mutant turns that branch off. Before the
fix P6 fails in `pause` and `ignore` runs whose first target is refused. `tests/test_loop.py` guards
it end to end: `test_a_refused_resume_target_restarts_the_backend_from_the_arm` and
`test_a_nan_chunk_does_not_block_the_chunks_after_it`.

## Is it a real bug or a modelling error?

A counterexample is real only if every choice in it is something the real component can do. Check
each one against the code it stands for:

| Choice point | Stands for | Options, and why they are possible |
|---|---|---|
| `running` | `run_episode` clearing the flag (timeout, operator, end) | True, then False at any tick; always False at the bound |
| `arm.read_state` | `RTDEArm.read_state` | ok, or an exception (RTDE receive failure) |
| `estop` | `ControlLoop.estop`, set from any thread | False, then True, and stays set |
| `safety.check_state` | `SafetyLayer.check_state` | None, `force` (soft), `robot_stopped` (hard), with the real detail keys |
| `gripper.fault`, `ft.fault` | `RobotiqGripper.fault`, the F/T `fault()` | None or a fault string |
| `watchdog_deadline`, `stale_camera` | `_watchdog_deadline`, `_stale`, set by the inference thread | none, or expired / set |
| `buffer.sample` | `ChunkBuffer.sample` | None, a target, a target whose gripper is NaN (a policy can return one, and `ActionChunk` checks only shapes) |
| `safety.check_command` | `SafetyLayer.check_command` | None, `joint_limit` (soft), `invalid_target` (soft, unsendable), `clearance` (hard: a backend guard). Only `invalid_target` when `q`, or the `gripper` the loop passes, is not finite. The real check returns that verdict first |
| `arm.servo_j` | `RTDEArm.servo_j` | ok; `ArmError`, raised only when servoJ returns False, i.e. the control script stopped, so nothing is servoing; another exception (ur_rtde failure) |
| `recorder.log_tick` | `EpisodeRecorder.log_tick` | ok, or `OSError` |

Run as is, not stood in for: all of `_exec_loop`, `_stop`, `_relax`, `_log_relaxed`, `_end`,
`_accumulate`, `_read_state`, `SOFT_VIOLATIONS`, `UNSENDABLE`, `safety.describe`,
`safety.non_finite_target` and `RobotiqGripper.command`.

Assumed, not checked:
- `servo_stop()` and `log_event()` never raise.
- `compliance.offset()` returns finite numbers.
- A servoJ that raised a non-`ArmError` exception left the controller as it was.

If a counterexample needs a stand-in to do something its real component cannot, fix the stand-in in
`verification/exec_loop/check.py`. Cite the code that shows it, as the `ArmError` row above does: that
row was once a modelling error. Never weaken a property or drop an option to make a run pass.

## Does my change touch it?

Yes, if it changes any of:
- `ControlLoop._exec_loop`, `_stop`, `_relax`, `_end` or `__init__`'s shadow/compliance rule;
- `SOFT_VIOLATIONS` / `UNSENDABLE`;
- `RobotiqGripper.command`;
- what `SafetyLayer.check_state` / `check_command` can return;
- `ChunkBuffer.sample`'s contract;
- `Arm.servo_j` / `servo_stop` semantics.

Changes to `_infer_steps`, chunk merging or timing, the backends, recording formats or the CLI do not
touch it. Run it anyway if unsure: it takes 15 s.

## Keeping it true to the code

Each new call or flag read in `_exec_loop` needs a choice point in `build()`, with options its real
component can produce; a new property needs a check in `check_run()` and a mutant in `MUTANTS`.
`--mutants` exits with `mutant anchor not found exactly once` when `loop.py`'s text moves. Update the
anchor to the equivalent new line; never delete the mutant.

Coverage record:

| File | sha256[:16] at the last confirmed sync | Covered |
|---|---|---|
| `src/ur5vla/control/loop.py` | `e106352837895b32` | `_exec_loop`, `_stop`, `_relax`, `_log_relaxed`, `_end`, `SOFT_VIOLATIONS`, `UNSENDABLE`, the shadow/compliance refusal in `__init__` |
| `src/ur5vla/robot/robotiq.py` | `5abcebc3d7140b6d` | `RobotiqGripper.command` |
| `src/ur5vla/control/safety.py` | `6a8415a43a29f5b9` | `non_finite_target` only: the `SafetyLayer` stand-in calls it to decide when `invalid_target` is the only verdict. The other limits are stood in for |

**Last confirmed sync:** commit `f6150f6` plus the uncommitted working tree of 2026-12-10, after the
NaN-gripper fix. The door work, not yet committed, includes shadow mode, backend guards and the
contact limits. Moved forward on 2026-12-11 over the inference thread's refusal of chunks from
before a hold, `Observation.held` worked out from the buffer's reset count (the hold branch no longer
sets a `_held` flag) and the `ActionChunk.t_start` rename; all five mutants were still caught.
Moved forward on 2026-12-12, from commit `f832e15`, over the hold branch's reset of a target refused
outside SERVO (P6 added) and two changes to the inference thread only: the wait for the arm to stop
before a held observation, and `backend.chunk_refused()`. All six mutants were caught (P6's in 17,675
runs), and `--ticks 4` passed in 477,534 runs. At this sync, 3 ticks give 41,498 runs.
Moved forward on 2026-12-16 from commit `28b2402`, over `_end`, which now logs and swallows an exception
from `log_event('end')` so the end still takes effect: before, `_done` was never set and the episode
never ended. The check's recorder never raises, so `test_an_end_the_log_cannot_write_still_ends_the_episode`
in `tests/test_loop.py` guards this. The inference thread's `PolicyDone` handler also passes the
backend's `detail` on, as `measured`. All six mutants were caught, and 3 ticks passed in 41,498 runs. The check prints
the current hashes first. If they differ from the table, or `git log -- src/ur5vla/control/loop.py`
shows commits after the sync, re-read the changed code against the choice-point table. Move the
hashes and sync commit forward only after confirming the check still describes the code.

## Not covered

- The inference thread (`_infer_steps`), the watchdog arithmetic and chunk timing. The 2026-12-10
  door finding, each merged chunk resuming ~10-15 ms along its trajectory and doubling the per-tick
  speed, was numeric timing outside this model. It was fixed on 2026-12-11 in the door backend (now RoboSimStudio's DoorBackend); see the
  `verify` skill's door feature. So is the inference thread's refusal of a chunk whose observation
  came before a hold (`ChunkBuffer.merge(..., since)`); `tests/test_loop.py` guards it. So are the
  wait for the arm to stop before an observation that carries `held`, with the hold point moved to
  where it stopped (#6), and `PolicyBackend.chunk_refused` after a refused chunk (#12); both are
  guarded in `tests/test_loop.py`.
- What `ChunkBuffer` does with a reset. The stand-in only records the call: P6 checks that
  `_exec_loop` drops a refused target, not that `ChunkBuffer.reset` empties the trajectory
  (`tests/test_units.py`).
- Whether the SafetyLayer's limits are right (`tests/test_stops.py` and others).
- Real time: overruns, a servoJ call that blocks, the 2 s join in `run_episode`.
- The controller's own behaviour, and runs longer than the tick bound.
