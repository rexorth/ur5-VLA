# Policy check

`ur5vla policy-check` connects to a policy and queries it a few times on live observations without
moving the arm, printing each query's latency and how far the chunk is from the current joints.

## Sub-features

- `check-connect` prints the backend's `PolicyInfo`.
- `check-query` runs N queries, each printing latency, horizon, `dt`, `|step0 - q|`,
  `|chunk - q|` and the gripper range.

## How to get to it (user POV)

- `ur5vla policy-check -c <cell> -p <policy> -n N`

## Driving it with ur5v

Preconditions:

- `$V doctor` is OK and `E=$($V new check)` exists.

- **Replay backend.** Run
  `$V ur5vla $E -- policy-check -c $E/dry.yaml -p configs/policy/replay_sine.yaml -n 2`.
  The log shows `connected: PolicyInfo(backend='replay', chunk_len=15, ...)` and two lines
  `[0]   100.2 ms  H=15 ...` and `[1] ...`, at about 100 ms each (`latency_s: 0.1`), with
  `|chunk - q| max` near 5 deg (the sine's amplitude). It ends `[exit 0]`.
- **Door backend.** Run
  `$V ur5vla $E --lerobot -- policy-check -c $E/door_dry.yaml -p $E/door_rl_dry.yaml -n 3`.
  The log shows `backend='door', chunk_len=4, action_dt=0.2` (`time_scale: 2`), the checkpoint's sha256
  and `checkpoint_iter: 26400`, and query lines of a few ms each. The synthetic cameras never show the
  handle, so the backend's start check holds the arm: each query's `|chunk - q|` is 0.00 deg.
- **`--step`.** `printf '\n\nq\n' | $V ur5vla $E --lerobot -- policy-check -c $E/door_dry.yaml -p $E/door_rl_dry.yaml --step`
  takes two observations. Under each query line it prints one `key: value` line for every key of the
  backend's `chunk.info` (`hold: True`, `held_steps`, `looks`, `checks`, `door_deg`).

## Gotchas

- `policy-check` never moves the arm, even on the cell, and needs no `-y`.
- A policy-server backend (openpi, lerobot) needs its server, which the namespace cannot reach. Those
  backends are unverifiable here: report them as skipped.
