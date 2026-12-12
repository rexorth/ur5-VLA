"""Bounded exhaustive check of the control loop's execution thread (ControlLoop._exec_loop).

It runs the REAL _exec_loop, single-threaded, against stand-ins whose every answer is a choice:
the other threads' flags it reads (running, the e-stop, the stale-camera and watchdog holds), what
the chunk buffer holds, the SafetyLayer's verdicts, and the arm, gripper, F/T sensor and recorder
calls, including the exceptions they can raise. It explores EVERY sequence of those choices for up
to --ticks ticks, under each of the 9 run modes (on_violation stop|ignore|pause x shadow x compliance;
shadow with compliance is refused by the constructor), and checks six properties on each run:

  P1 refused-never-sent    servoJ only gets a target the SafetyLayer accepted this tick, or one it
                           refused that `--on-violation ignore` may drive through (soft and sendable),
                           or, on a settle tick without compliance, the command already sent.
  P2 stop-ends-in-servostop  when the thread exits, no servoJ is left active: after the last accepted
                           servoJ there is a servoStop (not in shadow).
  P3 shadow-sends-nothing  in shadow, no servoJ, servoStop or gripper command, ever.
  P4 hard-stop-is-final    an e-stop, a hard state violation (e.g. the robot stopped) or a gripper / F/T
                           fault sends nothing that tick or later, ends the thread, and ends the
                           episode as 'estop' (e-stop) or 'safety'.
  P5 gripper-gets-finite   the gripper is never commanded a NaN or inf value.
  P6 refused-target-dropped  a target the SafetyLayer refused, that the loop holds on rather than
                           ending or driving through, is dropped from the buffer (buffer.reset) that
                           tick, in any mode: left in, a NaN poisons every later chunk, and the next
                           observation would not carry `held`.

Every other thread's influence on _exec_loop is a read of one of those flags or of the buffer, so
choosing each read's value covers every interleaving of those threads with this one, at tick
granularity. Run from the repo root:

    .venv/bin/python verification/exec_loop/check.py              # the check (3 ticks)
    .venv/bin/python verification/exec_loop/check.py --ticks 4    # deeper, slower
    .venv/bin/python verification/exec_loop/check.py --mutants    # prove each property can fail
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import logging
import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))

from ur5vla import config as config_mod                     # noqa: E402
from ur5vla.control import loop as loop_mod                  # noqa: E402
from ur5vla.control.safety import Violation, non_finite_target   # noqa: E402
from ur5vla.policy.base import PolicyBackend                 # noqa: E402
from ur5vla.robot.arm import ArmError                        # noqa: E402
from ur5vla.robot.robotiq import RobotiqGripper              # noqa: E402
from ur5vla.types import PolicyInfo, RobotState              # noqa: E402

# The files and functions this check runs or stands in for (see the skill's coverage record).
COVERED = ['src/ur5vla/control/loop.py', 'src/ur5vla/robot/robotiq.py', 'src/ur5vla/control/safety.py']

HARD_STATE = 'robot_stopped'             # not in SOFT_VIOLATIONS: always ends the episode
SOFT_STATE = 'force'                     # in SOFT_VIOLATIONS
CMD_VERDICTS = [None, 'joint_limit', 'invalid_target', 'clearance']   # soft, soft+unsendable, hard
# Each verdict carries the detail its real producer gives it (control/safety.py), which the loop
# formats with safety.describe() when it stops or relaxes.
DETAILS = {
    'robot_stopped': {'safety_mode': 'normal', 'robot_mode': 'running', 'program': 'stopped'},
    'force': {'force_n': 120.0, 'limit_n': 100.0},
    'joint_limit': {'joint': 0, 'q_deg': 200.0, 'limit_deg': 180.0},
    'invalid_target': {'q': [float('nan')] * 6},
    'clearance': {'clearance_m': 0.01, 'limit_m': 0.02},
}


class Exhausted(Exception):
    pass


class Chooser:
    """Stateless DFS: replays a prefix of option indices, then takes option 0 at new choice points."""

    def __init__(self, prefix: list[int]):
        self.prefix, self.trace = prefix, []

    def pick(self, point: str, options: list):
        i = len(self.trace)
        idx = self.prefix[i] if i < len(self.prefix) else 0
        self.trace.append((point, len(options), idx, options[idx]))
        return options[idx]

    def next_prefix(self) -> list[int] | None:
        for k in range(len(self.trace) - 1, -1, -1):
            _, n, idx, _ = self.trace[k]
            if idx + 1 < n:
                return [t[2] for t in self.trace[:k]] + [idx + 1]
        return None


@dataclass
class Log:
    tick: int = 0
    calls: list = field(default_factory=list)       # (tick, what, detail)

    def add(self, what, detail=None):
        self.calls.append((self.tick, what, detail))


class Ev:
    """threading.Event stand-in whose is_set() is chosen at each read; once set it stays set
    (`sticky_true`) or once cleared it stays cleared (`sticky_false`), like the real flags."""

    def __init__(self, ch, name, initial, sticky):
        self.ch, self.name, self.value, self.sticky = ch, name, initial, sticky

    def is_set(self):
        if self.value == self.sticky:
            return self.value
        self.value = self.ch.pick(self.name, [self.value, not self.value])
        return self.value

    def set(self):
        self.value = True

    def clear(self):
        self.value = False


def build(ch: Chooser, log: Log, ticks: int, on_violation: str, shadow: bool, compliance: bool, loop_cls):
    cfg = config_mod.parse({'robot': {'dry_run': True}, 'cameras': {}, 'policy': {}})
    period = cfg.robot.period_s

    class Backend(PolicyBackend):
        def connect(self): return PolicyInfo('x', 4, 0.1, [])
        def infer(self, obs): raise AssertionError('not called')
        def reset(self): pass
        def close(self): pass

    class Arm:
        def init_period(self): return None
        def wait_period(self, token): pass
        def read_state(self):
            if ch.pick('arm.read_state', ['ok', 'raise']) == 'raise':
                raise RuntimeError('RTDE receive failed')
            return RobotState(t=0.0, q=np.zeros(6), qd=np.zeros(6), tcp_pose=np.zeros(6), wrench=None,
                              robot_mode=7, safety_mode=1, program_running=True, speed_scaling=1.0)
        def servo_j(self, q):
            r = ch.pick('arm.servo_j', ['ok', 'ArmError', 'RuntimeError'])
            log.add('servo_j_try', q)
            if r == 'ArmError':
                # RTDEArm.servo_j raises ArmError only when servoJ returns False: the controller's
                # control script is not running, so nothing is servoing any more.
                log.add('servo_lost')
                raise ArmError('servoJ refused')
            if r == 'RuntimeError':
                raise RuntimeError('ur_rtde failure')
            log.add('servo_j', q)
        def servo_stop(self):
            log.add('servo_stop')
            return True

    class Gripper:
        _read_only, _target = False, 0
        def position(self): return 0.0
        def fault(self): return ch.pick('gripper.fault', [None, 'no status'])
        def command(self, g):
            log.add('gripper_command', g)
            RobotiqGripper.command(self, g)          # the real conversion (raises on NaN)

    class FT:
        def wrench(self): return None
        def rated_range(self): return None
        def window_range(self): return None
        def fault(self): return ch.pick('ft.fault', [None, 'no data'])

    class Safety:
        def check_state(self, state):
            r = ch.pick('safety.check_state', [None, SOFT_STATE, HARD_STATE])
            v = None if r is None else Violation(r, dict(DETAILS[r]))
            log.add('check_state', r)
            return v
        def check_command(self, q, ref, actual, *, gripper=None):
            refused = non_finite_target(np.asarray(q, dtype=float), gripper) is not None
            r = ch.pick('safety.check_command', ['invalid_target'] if refused else CMD_VERDICTS)
            log.add('check_command', (q, r))
            return None if r is None else Violation(r, dict(DETAILS[r]))
        def refusal(self, state):
            return Violation('robot_stopped', dict(DETAILS['robot_stopped']))

    class Buffer:
        n = 0
        def sample(self, now):
            r = ch.pick('buffer.sample', [None, 'target', 'target_nan_gripper'])
            if r is None:
                return None
            Buffer.n += 1
            return np.full(6, 0.01 * Buffer.n), (float('nan') if r == 'target_nan_gripper' else 0.5)
        def reset(self, q, g): log.add('buffer_reset')

    class Compliance:
        def offset(self, state, period): return np.zeros(6)
        def reset(self): pass

    class Recorder:
        def log_event(self, kind, **kw): log.add('event', kind)
        def log_tick(self, *a):
            if ch.pick('recorder.log_tick', ['ok', 'raise']) == 'raise':
                raise OSError('disk full')
            log.tick += 1

    class Running(Ev):
        def is_set(self):                  # the main thread clears it at any tick; at the bound, always
            if log.tick >= ticks:
                self.value = False
            return super().is_set()

    class Loop(loop_cls):                   # same _exec_loop; the watchdog deadline becomes a choice
        @property
        def _watchdog_deadline(self):
            return ch.pick('watchdog_deadline', [None, -np.inf])
        @_watchdog_deadline.setter
        def _watchdog_deadline(self, value):
            pass

    backend = Backend()
    loop = Loop(cfg, Arm(), Gripper(), {}, backend, backend.connect(), FT(),
                compliance=Compliance() if compliance else None, on_violation=on_violation, shadow=shadow)
    loop._reset_episode_state()
    loop._stale = Ev(ch, 'stale_camera', False, True)
    loop.estop = Ev(ch, 'estop', False, True)
    loop.safety, loop.buffer, loop._recorder = Safety(), Buffer(), Recorder()
    return loop, Running(ch, 'running', True, False), period


def check_run(loop, log, mode, soft, unsendable) -> list[str]:
    on_violation, shadow, compliance = mode
    bad = []
    calls = log.calls
    # P1
    last_sent = None
    for i, (tick, what, detail) in enumerate(calls):
        if what == 'servo_j':
            checks = [d for t, w, d in calls[:i] if t == tick and w == 'check_command']
            if checks:
                q_checked, verdict = checks[-1]
                ok = q_checked is detail and (verdict is None or (
                    on_violation == 'ignore' and verdict in soft and verdict not in unsendable))
            else:
                ok = not compliance and last_sent is not None and np.array_equal(detail, last_sent)
            if not ok:
                bad.append(f'P1 refused-never-sent: tick {tick} sent a target '
                           + (f'the SafetyLayer refused ({checks[-1][1]})' if checks else 'that was never checked'))
            last_sent = detail
    # P2
    if not shadow:
        tail = [w for _, w, _ in calls if w in ('servo_j', 'servo_stop', 'servo_lost')]
        if tail and tail[-1] == 'servo_j':
            why = loop._end_detail.get('error') or loop._end_reason or 'the episode ending'
            bad.append(f'P2 stop-ends-in-servostop: the thread exited on {why} with servoJ still active '
                       f'(no servoStop after the last accepted servoJ)')
    # P3
    if shadow:
        sent = sorted({w for _, w, _ in calls if w in ('servo_j_try', 'servo_stop', 'gripper_command')})
        if sent:
            bad.append(f'P3 shadow-sends-nothing: shadow mode called {sent}')
    # P4
    hard = None
    for i, (tick, what, detail) in enumerate(calls):
        if what == 'hard':
            hard = (i, tick, detail)
            break
    if hard is not None:
        i, tick, reason = hard
        later = [w for t, w, _ in calls[i:] if w == 'servo_j_try']
        if later:
            bad.append(f'P4 hard-stop-is-final: servoJ after a {reason} at tick {tick}')
        if any(t > tick for t, _, _ in calls):
            bad.append(f'P4 hard-stop-is-final: the thread ran on past tick {tick} after a {reason}')
        want = 'estop' if reason == 'estop' else 'safety'
        if loop._end_reason != want:
            bad.append(f'P4 hard-stop-is-final: a {reason} ended the episode as {loop._end_reason!r}, not {want!r}')
    # P5
    for tick, what, g in calls:
        if what == 'gripper_command' and not np.isfinite(g):
            bad.append(f'P5 gripper-gets-finite: tick {tick} commanded the gripper {g}')
    # P6
    for i, (tick, what, detail) in enumerate(calls):
        if what != 'check_command' or detail[1] is None:
            continue
        verdict = detail[1]
        held = verdict in soft and (on_violation == 'pause' or (on_violation == 'ignore' and verdict in unsendable))
        if held and not any(t == tick and w == 'buffer_reset' for t, w, _ in calls[i:]):
            bad.append(f'P6 refused-target-dropped: tick {tick} held on a refused target ({verdict}) '
                       f'and left it in the buffer')
    return bad


def explore(loop_cls, soft, unsendable, ticks: int, modes):
    """Every run in every mode. Returns (runs, {property: (count, shortest example)})."""
    logging.disable(logging.CRITICAL)       # the loop logs every injected failure; the check reports
    runs, failures = 0, {}
    for mode in modes:
        prefix = []
        while prefix is not None:
            ch, log = Chooser(prefix), Log()
            loop, running, _ = build(ch, log, ticks, *mode, loop_cls)
            orig_pick = ch.pick

            def pick(point, options, _orig=orig_pick, _log=log):     # mark hard stops in the call log
                v = _orig(point, options)
                if (point == 'estop' and v is True) or (point == 'safety.check_state' and v == HARD_STATE) \
                        or (point in ('gripper.fault', 'ft.fault') and v is not None):
                    _log.add('hard', 'estop' if point == 'estop' else point if point != 'safety.check_state' else v)
                return v
            ch.pick = pick
            loop._exec_loop(running)
            runs += 1
            first_msg = {}
            for msg in check_run(loop, log, mode, soft, unsendable):
                first_msg.setdefault(msg.split(':')[0], msg)        # count runs, not messages
            for key, msg in first_msg.items():
                trace = [(p, v) for p, _, _, v in ch.trace]
                # The simplest example: fewest choices off the quiet default, then fewest choices.
                score = (sum(idx != 0 for _, _, idx, _ in ch.trace), len(trace))
                n, best = failures.get(key, (0, None))
                if best is None or score < best[3]:
                    best = (mode, msg, trace, score)
                failures[key] = (n + 1, best)
            prefix = ch.next_prefix()
    return runs, failures


MODES = [(ov, sh, co) for ov, sh, co in itertools.product(('stop', 'ignore', 'pause'), (False, True), (False, True))
         if not (sh and co)]


def variant(replacements: list[tuple[str, str]]):
    """ur5vla.control.loop with `replacements` applied to its source: a broken variant for --mutants."""
    path = Path(loop_mod.__file__)
    src = path.read_text()
    for old, new in replacements:
        if src.count(old) != 1:
            raise SystemExit(f'mutant anchor not found exactly once in {path}: {old!r}')
        src = src.replace(old, new)
    name = f'ur5vla.control._loop_variant_{len(_VARIANTS)}'
    mod = types.ModuleType(name)
    mod.__package__ = 'ur5vla.control'
    mod.__file__ = str(path)
    sys.modules[name] = _VARIANTS[name] = mod       # dataclasses look the module up by name
    exec(compile(src, str(path), 'exec'), mod.__dict__)
    return mod


_VARIANTS: dict[str, types.ModuleType] = {}


MUTANTS = {
    'P1 refused-never-sent': [(
        'cmd_violation = self.safety.check_command(\n                                    q_exec, ref, None if self.shadow else state.q, gripper=g_next)',
        'cmd_violation = (self.safety.check_command(\n                                    q_exec, ref, None if self.shadow else state.q, gripper=g_next), None)[1]')],
    'P2 stop-ends-in-servostop': [(
        'finally:\n            if mode == Mode.SERVO and not self.shadow:',
        'finally:\n            if False:')],
    'P3 shadow-sends-nothing': [(
        'if not self.shadow:\n                            self.arm.servo_j(q_exec)',
        'if True:\n                            self.arm.servo_j(q_exec)')],
    'P4 hard-stop-is-final': [(
        "SOFT_VIOLATIONS = frozenset({'force',",
        "SOFT_VIOLATIONS = frozenset({'estop', 'robot_stopped', 'force',")],
    'P5 gripper-gets-finite': [(
        'None if self.shadow else state.q, gripper=g_next)',
        'None if self.shadow else state.q)')],
    'P6 refused-target-dropped': [(
        'elif target is not None:',
        'elif False:')],
}


def describe(failures) -> None:
    """Each failing property: how many runs broke it, and its shortest run, one line per tick."""
    for key, (n, (mode, msg, trace, _)) in sorted(failures.items()):
        ov, sh, co = mode
        print(f'\nFAIL {key}: {n} runs. The simplest:')
        print(f'  mode: run --on-violation {ov}{" --shadow" if sh else ""}{" (compliance on)" if co else ""}')
        ticks, cur = [], []
        for point, value in trace:
            if point == 'running' and cur:
                ticks.append(cur)
                cur = []
            cur.append(f'{point}={value}')
        ticks.append(cur)
        for i, t in enumerate(ticks, 1):
            print(f'  tick {i}: ' + ', '.join(t))
        print(f'  => {msg.split(": ", 1)[1]}')


def file_hashes() -> dict[str, str]:
    return {f: hashlib.sha256((REPO / f).read_bytes()).hexdigest()[:16] for f in COVERED}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ticks', type=int, default=3)
    ap.add_argument('--mutants', action='store_true', help='run each broken variant; each must fail its property')
    a = ap.parse_args()
    print('covered files (sha256[:16]):', file_hashes())
    if a.mutants:
        # A mutant is caught when it breaks its property in MORE runs than the code as it is (a property
        # the current code already fails must still see the mutant's new failures).
        _, base = explore(loop_mod.ControlLoop, loop_mod.SOFT_VIOLATIONS, loop_mod.UNSENDABLE, a.ticks, MODES)
        all_caught = True
        for prop, repl in MUTANTS.items():
            mod = variant(repl)
            t0 = time.monotonic()
            runs, failures = explore(mod.ControlLoop, mod.SOFT_VIOLATIONS, mod.UNSENDABLE, a.ticks, MODES)
            n, n0 = failures.get(prop, (0, None))[0], base.get(prop, (0, None))[0]
            caught = n > n0
            all_caught &= caught
            print(f'mutant for {prop:28s}: {"CAUGHT" if caught else "MISSED"}: fails in {n} runs, '
                  f'against {n0} for the code as it is ({runs} runs, {time.monotonic() - t0:.0f} s)')
        return 0 if all_caught else 1
    t0 = time.monotonic()
    runs, failures = explore(loop_mod.ControlLoop, loop_mod.SOFT_VIOLATIONS, loop_mod.UNSENDABLE, a.ticks, MODES)
    print(f'{runs} runs over {len(MODES)} modes, up to {a.ticks} ticks each, in {time.monotonic() - t0:.0f} s')
    if not failures:
        print('PASS: ' + ', '.join(MUTANTS))
        return 0
    describe(failures)
    return 1


if __name__ == '__main__':
    sys.exit(main())
