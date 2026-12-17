---
name: verify
description: Prove a change to ur5-VLA (the `ur5vla` CLI that runs policies on a UR5 arm) works by driving the real CLI in dry run -- simulated arm, gripper and F/T sensor, synthetic cameras, no network -- and the door policy (RoboSimStudio's backend) in the live loop. Use after changing the control loop, safety layer, policy backends (replay, or how the door backend is loaded), recording, or `to-lerobot` conversion, before saying it works. Never moves or connects to the real arm.
---

# Verify ur5-VLA

The surface is the `ur5vla` command line (`src/ur5vla/cli.py`). The real target is a UR5 on the robot LAN
with an Axia80, a Robotiq 2F-85, an OAK and a D415. **This skill never touches any of them.** Its
helper, `scripts/ur5v`, runs every command inside `unshare -rn`, a network namespace holding only
loopback, so the arm, F/T sensor and policy servers on the LAN are unreachable. It also refuses any
`ur5vla` call whose config is not a dry run (`robot.dry_run`) with only `synthetic` cameras, and any
subcommand outside its allowlist (`state gripper io policy-check run prepare move to-lerobot`). Do not
call `ur5vla` directly, and do not run anything on the real cell. Motion on the real arm needs the
user's own go, given in this session; this skill is not that.

Helper: `.claude/skills/verify/scripts/ur5v` (below, `V=.claude/skills/verify/scripts/ur5v`, run
from the repo root).

## Doctor

```
$V doctor
```

Read-only. It prints the git revision and the number of uncommitted paths (what you are verifying).
It checks:
- no real `ur5vla` or `collect_loop` process is running;
- `unshare -rn` works and its namespace has no route;
- both venvs start (`.venv`, `.venv-lerobot`);
- `configs/dry_run.yaml` is still a pure dry run;
- the door backend file and checkpoint, which live in RoboSimStudio, exist.

It ends `OK: worth driving` or `NOT OK`. Run it first, and again whenever anything looks off.

If a real cell process is running, **stop**. Its 125 Hz control loop shares this CPU, and load from a
verification run can make it overrun. Tell the user and wait.

## Launch

There is no server: each `ur5vla` command starts, runs and exits. "Launch" is making an evidence
dir:

```
E=$($V new <short-name>)        # e.g. E=$($V new door-step)
```

It creates `runs/verify/<stamp>-<name>/` (git-ignored), holding:
- `dry.yaml`: `configs/dry_run.yaml`, recording into `$E`;
- `door_nocams.yaml` + `door_dry.yaml`: `configs/door.yaml` with its real cameras swapped for
  synthetic ones, dry run on, recording into `$E`. The synthetic cameras in `door_dry.yaml` carry each real camera's `calibration:` and `intrinsics:` (synthetic cameras report
  none);
- `door_rl_dry.yaml`: a copy of `configs/policy/door_rl.yaml` (its `backend:` is RoboSimStudio's `door_backend.py`);
- `git_head.txt`, `git_status.txt`: the build under test.

The configs are generated from the live files each time, so they track edits to `door.yaml`, except the cameras' `calibration:` and `intrinsics:`, which `ur5v new` sets, and
`door_rl.yaml`. Ready means `$V new` printed the path.

## Drive

```
$V ur5vla $E [--lerobot] [--timeout S] -- <ur5vla args...>
$V exec   $E [--lerobot] [--timeout S] [--label L] -- <command...>   # scripts, pytest
```

- `--lerobot` uses `.venv-lerobot`, which the door backend (CPU torch) and `to-lerobot` (the lerobot
  dataset extra) need. Otherwise `.venv` is used.
- `--timeout` defaults to 120 s.
- Each call is logged to `$E/logs/NN-<label>.log`, ending with `[exit N]`, and the exit code passes
  through.
- `-y` skips `run`'s confirmations; stdin is not a terminal, so operator keys are off and episodes
  end by `--max-seconds` or a stop.

Concrete recipes are in [features/](features/README.md); start with its README.

Complementary, not a substitute: `$V exec $E --label pytest -- python -m pytest -q` (unit tests;
`--lerobot` adds the torch paths. Set `PYTHONPATH=<repo>/src` when the venv's editable install points at another checkout).

## Evidence

Everything stays in `$E`:
- `logs/`: every command, its output and its exit code;
- `<stamp>_<backend>/ep_NNN/`: what `run` recorded (`meta.json`, `ticks.npz`, `chunks.jsonl`,
  `events.jsonl`, camera frames) and `session.log`;
- any `--out` / `--root` you point into `$E`.

Proof standards:
- Drive the user's path: `ur5vla <subcommand>` with the same flags a user types. Never call
  internals or edit configs in place.
- Capture the action and the resulting state: the command's output *and* the recorded episode (its
  end reason in `meta.json` under `outcome.result`, and its tick and chunk counts).
- Check side effects, not only exit codes. A `run` that exits 0 can still end on a safety stop:
  read `episode 0 ended: <reason>`.
- A dry run is not the arm. It proves loop logic, safety checks, recording, the backend's inputs and
  outputs, and timing on this machine. It does **not** prove servo tracking, real camera timing, the
  F/T sensor, cables or contact. Say which you proved.
- What the dry run skips was checked by observation on 2026-12-10 (strace of `run`): no `connect()`,
  no `/dev` opens but `/dev/null`. Its only writes outside `$E` were `.git/index.lock`, from the git
  status each recording stores. If you change device or camera code, re-check by tracing a `run` on
  `$E/dry.yaml` the same way; `exec` does not check configs, so give it `$E/dry.yaml` yourself.

## Cleanup

```
$V cleanup $E
```

It stops any process still running from `$E`, matched by the evidence path in its argv, so only what
this run started. It then lists the evidence, which it keeps. Every drive is foreground with a
timeout, so normally nothing is left. Delete `$E` only when the user no longer needs the proof.

## Helpers

`scripts/ur5v` is the only helper. `$V help` prints its usage. It refuses, with the reason:
- the default or real-cell config;
- `--dry-run` with real cameras;
- `teleop`, `demo`, `leader`, `gamepad`, `flange-demo`, `workspace`, `calibrate-handeye`, `collect`
  and `cube-check` (they need operator devices or the real cell);
- `ur5vla` through `exec`.

Do not add a bypass. If a journey needs a refused path, report it as unverifiable here.
