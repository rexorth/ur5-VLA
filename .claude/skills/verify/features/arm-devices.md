# Arm, gripper and I/O

`ur5vla state`, `gripper` and `io` show the arm's state, drive the gripper and read the controller's
I/O. In a dry run they run against the simulated arm, gripper and I/O.

## Sub-features

- `state-stream` prints joints, TCP, force, safety mode, robot mode, speed and gripper, repeatedly.
- `gripper-to` moves the gripper to a position and reports it.
- `io-read` prints the I/O legend and one reading.

## How to get to it (user POV)

- `ur5vla state -c <cell>`
- `ur5vla gripper -c <cell> --to 0.5` (also `--open`, `--close`, `--activate`)
- `ur5vla io -c <cell> --once`

## Driving it with ur5v

Preconditions:

- `$V doctor` is OK and `E=$($V new devices)` exists.

- **State.** Run `$V ur5vla $E --timeout 3 -- state -c $E/dry.yaml`. Lines read
  `q_deg [  0. -90.  90. -90. -90.   0.] ... safety normal  arm running ... gripper 0.00 (simulated)`.
  It streams until the timeout, so `[exit 124]` is expected.
- **Gripper.** Run `$V ur5vla $E -- gripper -c $E/dry.yaml --to 0.5`. The log has
  `gripper 0.00 (simulated)`, then `gripper 0.50 (simulated)`, then `[exit 0]`.
- **I/O.** Run `$V ur5vla $E -- io -c $E/dry.yaml --once`. The log has the bit legend and one line
  `in  DI ........ ... out  DO ........`, then `[exit 0]`.

## Gotchas

- `state` never exits by itself. Bound it with `--timeout`, and read exit 124 as success.
- `io --set` drives an output on the cell; in a dry run it changes only the simulated I/O. Prove
  `--set` by reading back with a second `io --once`, never by trusting its echo.
