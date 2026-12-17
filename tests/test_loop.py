"""The whole loop on the simulated arm: threads, holds, stops, recording and replay."""

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from ur5vla import config as config_mod
from ur5vla.cameras import build_cameras
from ur5vla.cameras.base import ThreadedCamera
from ur5vla.control import ControlLoop, Mode
from ur5vla.control.loop import SOFT_VIOLATIONS, STOPPED_QD_RAD_S, UNSENDABLE
from ur5vla.control.safety import Violation
from ur5vla.policy import build_backend
from ur5vla.policy.base import PolicyBackend, PolicyDone
from ur5vla.recording import CAMERAS, CHUNKS, EVENTS, META, TICKS, EpisodeRecorder, read_index, read_jsonl
from ur5vla.robot import NoGripper, SimArm
from ur5vla.types import ActionChunk, Frame, PolicyInfo

SINE = {'backend': 'replay', 'action_hz': 15, 'chunk_len': 15, 'latency_s': 0.05,
        'camera_map': {'base': 'base'}}


def run(tmp_path, cameras_cfg, policy, *, name='ep', seconds=1.5, cameras=None, gripper=None, arm=None,
        ft=None, compliance=None, on_violation='stop', **cfg_over):
    raw = {'robot': {'dry_run': True}, 'cameras': cameras_cfg,
           'policy': policy if isinstance(policy, dict) else {}, **cfg_over}
    cfg = config_mod.parse(raw)
    cams = cameras if cameras is not None else build_cameras(cfg.cameras)
    for c in cams.values():
        c.start()
    try:
        arm = arm or SimArm(cfg.robot)
        backend = policy if isinstance(policy, PolicyBackend) else build_backend(cfg.policy)
        comp = None
        if compliance is not None:
            from ur5vla.control.compliance import AdmittanceController
            comp = AdmittanceController(compliance, cfg.safety.tcp_offset_m)
        loop = ControlLoop(cfg, arm, gripper or NoGripper(), cams, backend, backend.connect(), ft,
                           compliance=comp, on_violation=on_violation)
        loop.warmup('test')
        rec = EpisodeRecorder(tmp_path / name, cams, cfg.logging)
        rec.start({'test': True})
        result = loop.run_episode('test', rec, seconds)
        rec.finish({'result': result.end_reason})
    finally:
        for c in cams.values():
            c.stop()
    return result, rec.dir, arm


def events(ep_dir):
    return [e['kind'] for e in read_jsonl(ep_dir / EVENTS)]


@pytest.fixture(scope='module')
def sine_episode(tmp_path_factory):
    return run(tmp_path_factory.mktemp('sine'), {'base': {'type': 'synthetic', 'fps': 30}}, SINE)


def test_sine_runs_records_and_moves(sine_episode):
    result, ep, arm = sine_episode
    assert result.end_reason == 'timeout', result
    assert result.n_chunks >= 2 and result.holds == 0 and result.n_policy_errors == 0
    ticks = np.load(ep / TICKS)
    assert (ticks['mode'] == Mode.SERVO).sum() > 100
    moved = np.rad2deg(np.ptp(ticks['q'][:, 5]))
    assert 2.0 < moved < 10.5                      # +-5 deg sine on wrist 3, nothing else
    assert np.rad2deg(np.ptp(ticks['q'][:, :5], axis=0)).max() < 1e-6
    steps = np.abs(np.diff(ticks['q_cmd'][~np.isnan(ticks['q_cmd'][:, 0])], axis=0))
    assert steps.max() < 0.02                      # what the step check enforces
    assert len(read_jsonl(ep / CHUNKS)) == result.n_chunks
    assert len(read_index(ep / CAMERAS / 'base')) >= 30


def test_replay_of_recorded_episode(sine_episode, tmp_path):
    _, src, _ = sine_episode
    result, ep, _ = run(tmp_path, {'base': {'type': 'replay', 'episode': str(src), 'loop': True}},
                        {'backend': 'replay', 'episode': str(src), 'camera_map': {'base': 'base'}},
                        seconds=10)
    assert result.end_reason == 'policy_done', result
    assert result.n_chunks == len(read_jsonl(src / CHUNKS))


class JumpBackend(PolicyBackend):
    """Returns targets 0.3 rad away on joint 0."""
    def connect(self):
        return PolicyInfo('jump', 10, 0.1, [])

    def infer(self, obs):
        q = np.tile(obs.q + [0.3, 0, 0, 0, 0, 0], (10, 1))
        return ActionChunk(q, np.zeros(10), 0.1, obs.t)

    def reset(self):
        pass

    def close(self):
        pass


def test_jump_stops_the_episode_not_clipped(tmp_path):
    result, ep, arm = run(tmp_path, {}, JumpBackend(), control={'crossfade_steps': 0})
    assert result.end_reason == 'safety' and result.detail['violation'] == 'step'
    assert arm.n_servo == 0                        # nothing was sent


class PausingCamera(ThreadedCamera):
    """30 fps, except silent between 0.5 s and 1.0 s after start."""
    def __init__(self, name):
        super().__init__(name)
        self._seq = 0

    def _open(self):
        self._t0 = time.monotonic()

    def _grab(self):
        time.sleep(1 / 30)
        if 0.5 < time.monotonic() - self._t0 < 1.0:
            return None
        self._seq += 1
        return Frame(np.zeros((48, 64, 3), np.uint8), None, time.monotonic(), self._seq)

    def _close(self):
        pass


def test_stale_camera_holds_then_resumes(tmp_path):
    result, ep, _ = run(tmp_path, {'base': {'type': 'synthetic'}}, SINE, seconds=2.0,
                        cameras={'base': PausingCamera('base')})
    kinds = events(ep)
    assert result.end_reason == 'timeout'
    assert result.holds >= 1
    assert kinds.index('stale') < kinds.index('hold') < kinds.index('fresh') < kinds.index('resume')


class SlowAfterFirst(PolicyBackend):
    """First chunk (1 s) at once; later ones (4 s, so still live on arrival) after 1.5 s. The
    next chunk is expected 0.5 s after the first, so the watchdog fires at 0.75 s."""
    n = 0

    def connect(self):
        return PolicyInfo('slow', 15, 1 / 15, [])

    def infer(self, obs):
        self.n += 1
        H = 15 if self.n == 1 else 60
        if self.n > 1:
            time.sleep(1.5)
        return ActionChunk(np.tile(obs.q, (H, 1)), np.zeros(H), 1 / 15, obs.t)

    def reset(self):
        self.n = 0

    def close(self):
        pass


def test_watchdog_holds_then_resumes(tmp_path):
    result, ep, _ = run(tmp_path, {}, SlowAfterFirst(), seconds=4.2)
    hold = [e for e in read_jsonl(ep / EVENTS) if e['kind'] == 'hold']
    assert hold and hold[0]['reason'] == 'watchdog'
    chunks = read_jsonl(ep / CHUNKS)
    assert 0.6 < hold[0]['t'] - chunks[0]['t_received'] < 0.9
    assert chunks[1]['refused'] == 'reset'
    assert chunks[2]['accepted'] and 'resume' in events(ep)
    assert result.end_reason == 'timeout'


class CountsRefusals(SlowAfterFirst):
    def reset(self):
        super().reset()
        self.refusals = 0

    def chunk_refused(self):
        self.refusals += 1


def test_the_backend_hears_of_each_chunk_the_loop_refused(tmp_path):
    backend = CountsRefusals()
    _, ep, _ = run(tmp_path, {}, backend, seconds=2.5)
    refused = [c for c in read_jsonl(ep / CHUNKS) if not c['accepted']]
    assert refused and backend.refusals == len(refused)


class BlockingCamera(ThreadedCamera):
    def __init__(self, name):
        super().__init__(name)
        self._seq, self.armed = 0, False

    def _open(self):
        pass

    def _grab(self):
        time.sleep(1 / 30)
        self._seq += 1
        return Frame(np.zeros((48, 64, 3), np.uint8), None, time.monotonic(), self._seq)

    def _close(self):
        pass

    def latest(self):
        if self.armed and threading.current_thread().name == 'infer':
            self.armed = False
            time.sleep(0.6)
        return super().latest()


class ChainBackend(PolicyBackend):
    """Shaped like the door chain: each chunk runs wrist 3 from its last target to the next and holds
    there, restarting from the arm only on a held observation. Call 8 is slow (inference or its
    camera). 0.05 rad a 0.1 s step (29 deg/s): a tick has to run ~40 ms late under CPU load to cover
    max_step_rad (0.02); at 0.15 rad one 13-18 ms tick did, and the run ended on `step` (#9). The test
    reads the refused chunk from chunks.jsonl, so it doesn't need the stale chunk to trip a limit."""
    def __init__(self, camera=None):
        self.camera = camera
        self.reset()

    def connect(self):
        return PolicyInfo('chain', 4, 0.1, [] if self.camera is None else ['base'])

    def reset(self):
        self.n, self.q = 0, None

    def infer(self, obs):
        self.n += 1
        if self.n == 8:
            if self.camera is None:
                time.sleep(0.6)
            else:
                self.camera.armed = True
        if self.q is None or obs.held:
            self.q = obs.q.copy()
        q_from = self.q.copy()
        self.q[5] += 0.05 if (self.n // 5) % 2 == 0 else -0.05
        return ActionChunk(np.stack([q_from, self.q, self.q, self.q]), np.zeros(4), 0.1, time.monotonic(),
                           {'held': obs.held})

    def close(self):
        pass


@pytest.mark.parametrize('slow', ['inference', 'observation'])
def test_a_chunk_from_before_a_hold_never_resumes_the_arm(tmp_path, slow):
    camera = BlockingCamera('base') if slow == 'observation' else None
    result, ep, _ = run(tmp_path, {'base': {'type': 'synthetic'}} if camera else {}, ChainBackend(camera),
                        seconds=2.5, cameras={'base': camera} if camera else None,
                        control={'crossfade_steps': 0})
    assert result.end_reason == 'timeout' and result.holds == 1
    chunks = read_jsonl(ep / CHUNKS)
    refused = [i for i, c in enumerate(chunks) if not c['accepted']]
    assert len(refused) == 1 and chunks[refused[0]]['refused'] == 'reset'
    assert chunks[refused[0] + 1]['info']['held']


class HangsOnThirdCall(PolicyBackend):
    """Holds still, except call 3, which hangs 3 s (past the loop's 1 s join) and then returns a
    5 s chunk, still live on arrival, that would move joint 0 by 0.2 rad. Records how many calls
    ever overlapped."""
    def __init__(self):
        self.n = self.active = self.max_active = 0
        self.lock = threading.Lock()

    def connect(self):
        return PolicyInfo('hang', 15, 1 / 15, [])

    def infer(self, obs):
        with self.lock:
            self.n += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            n = self.n
        try:
            offset, H = 0.0, 15
            if n == 3:
                time.sleep(3.0)
                offset, H = 0.2, 75
            return ActionChunk(np.tile(obs.q + [offset, 0, 0, 0, 0, 0], (H, 1)), np.zeros(H), 1 / 15, obs.t)
        finally:
            with self.lock:
                self.active -= 1

    def reset(self):
        pass

    def close(self):
        pass


def test_call_left_hanging_does_not_leak_into_next_episode(tmp_path):
    # warm-up = call 1; episode 1: call 2 at once, call 3 at ~0.43 s hangs past the episode end.
    cfg = config_mod.parse({'robot': {'dry_run': True}, 'cameras': {}, 'policy': {}})
    backend = HangsOnThirdCall()
    arm = SimArm(cfg.robot)
    loop = ControlLoop(cfg, arm, NoGripper(), {}, backend, backend.connect())
    loop.warmup('test')
    results, dirs = [], []
    for i, seconds in enumerate((1.0, 3.0)):
        rec = EpisodeRecorder(tmp_path / f'ep{i}', {}, cfg.logging)
        rec.start({})
        results.append(loop.run_episode('test', rec, seconds))
        rec.finish({})
        dirs.append(rec.dir)
    assert [r.end_reason for r in results] == ['timeout', 'timeout']
    assert backend.max_active == 1                  # never two calls on one connection
    q0 = np.load(dirs[1] / TICKS)['q'][:, 0]
    assert np.ptp(q0) < 1e-9                        # call 3's chunk was never executed
    assert results[1].n_chunks >= 1                 # and episode 2 still ran normally


LONG_CHUNKS = {**SINE, 'chunk_len': 50, 'latency_s': 0.1, 'camera_map': {}}   # 3.3 s chunks


def test_watchdog_adapts_to_long_chunks(tmp_path):
    # Chunks land every ~1.67 s: a fixed 1 s timeout would hold every cycle; this must not.
    result, ep, _ = run(tmp_path, {}, LONG_CHUNKS, seconds=4.0)
    assert result.holds == 0 and result.n_chunks >= 2
    assert 'timing_warning' not in events(ep)


def test_watchdog_hard_cap_still_applies(tmp_path):
    result, ep, _ = run(tmp_path, {}, LONG_CHUNKS, seconds=4.0, safety={'watchdog_max_s': 1.0})
    kinds = events(ep)
    assert 'timing_warning' in kinds and result.holds >= 1


class SteadyFT:
    """An F/T sensor that always reports the same wrench: a steady contact force to yield to."""
    def __init__(self, wrench):
        self._w = np.asarray(wrench, dtype=float)

    def connect(self):
        pass

    def close(self):
        pass

    def wrench(self):
        return self._w.copy()

    def fault(self):
        return None

    def rated_range(self):
        return np.array([200.0, 200.0, 200.0, 10.0, 10.0, 10.0])


class HoldBackend(PolicyBackend):
    """Commands a fixed joint target (the first pose it sees): rigidly the arm holds still, so any
    motion of the command is the compliance spring."""
    def __init__(self):
        self.q0 = None

    def connect(self):
        return PolicyInfo('hold', 10, 0.1, [])

    def infer(self, obs):
        if self.q0 is None:
            self.q0 = obs.q.copy()
        return ActionChunk(np.tile(self.q0, (10, 1)), np.zeros(10), 0.1, obs.t)

    def reset(self):
        pass

    def close(self):
        pass


def test_compliance_yields_the_command_to_a_steady_force(tmp_path):
    """With an admittance controller the policy's target is a reference the arm springs off under
    force -- the same spring teleop/demos use -- instead of tracking it rigidly."""
    from ur5vla.config import ComplianceConfig
    from ur5vla.robot.kinematics import fk
    force = [0.0, 0.0, -20.0, 0.0, 0.0, 0.0]        # 20 N on the flange, under ft_limit_n (30 N)

    def sent(ticks):
        m = ~np.isnan(ticks['q_cmd'][:, 0])
        return ticks['q_cmd'][m], ticks['q_ref'][m]

    # Rigid: the held command never moves, and the reference equals the command (no spring).
    rigid, ep_r, _ = run(tmp_path, {}, HoldBackend(), name='rigid', ft=SteadyFT(force))
    cmd_r, ref_r = sent(np.load(ep_r / TICKS))
    assert rigid.end_reason == 'timeout', rigid
    assert np.abs(cmd_r - cmd_r[0]).max() < 1e-9
    assert np.array_equal(cmd_r, ref_r)                             # q_cmd == q_ref: spring offset is zero

    # Compliant: the same force springs the command off the held pose and settles there.
    comp, ep_c, _ = run(tmp_path, {}, HoldBackend(), name='compliant', ft=SteadyFT(force),
                        compliance=ComplianceConfig(enabled=True))
    cmd_c, ref_c = sent(np.load(ep_c / TICKS))
    assert comp.end_reason == 'timeout', comp
    assert np.abs(cmd_c[-1] - cmd_c[0]).max() > 1e-3                 # the spring moved the command
    yielded = np.linalg.norm(fk(cmd_c[-1])[:3, 3] - fk(cmd_c[0])[:3, 3])
    assert 0.002 < yielded < 0.02                   # ~ |F_deadbanded| / stiffness = 15 N / 2000 N/m
    # q_ref is recorded, holds the policy's reference (never moved), and q_cmd - q_ref is the yield:
    # exactly what a future Option-2 conversion needs to recover the reference.
    assert np.abs(ref_c - ref_c[0]).max() < 1e-9                    # the reference is the held target
    assert np.abs(cmd_c[-1] - ref_c[-1]).max() > 1e-3              # offset = q_cmd - q_ref is nonzero


# --- run --on-violation: relaxing our own soft safety limits in an eval run ---

def _loop(on_violation):
    cfg = config_mod.parse({'robot': {'dry_run': True}, 'cameras': {}, 'policy': {}})
    backend = HoldBackend()
    return ControlLoop(cfg, SimArm(cfg.robot), NoGripper(), {}, backend, backend.connect(),
                       on_violation=on_violation)


def test_on_violation_rejects_an_unknown_mode():
    with pytest.raises(ValueError):
        _loop('bogus')


def test_relax_classifies_every_violation_by_mode():
    stop, pause, ignore = _loop('stop'), _loop('pause'), _loop('ignore')
    # Hard stops are never soft, so they end the episode in EVERY mode -- including 'ignore'.
    for reason in ('estop', 'robot_stopped', 'robot_link', 'robot_data', 'gripper', 'ft_sensor'):
        v = Violation(reason)
        assert reason not in SOFT_VIOLATIONS
        assert stop._relax(v) == pause._relax(v) == ignore._relax(v) == 'stop'
    # Our own sendable soft limits: 'stop' ends, 'pause' holds, 'ignore' drives on.
    for reason in ('force', 'torque', 'torque_estimate', 'joint_limit', 'step', 'tcp_speed',
                   'workspace', 'tracking'):
        v = Violation(reason)
        assert stop._relax(v) == 'stop'
        assert pause._relax(v) == 'hold'
        assert ignore._relax(v) == 'drive'
    # A NaN/inf target can never be sent: 'ignore' holds it rather than driving on it.
    nan = Violation('invalid_target')
    assert 'invalid_target' in UNSENDABLE
    assert (stop._relax(nan), pause._relax(nan), ignore._relax(nan)) == ('stop', 'hold', 'hold')


def test_jump_pause_keeps_the_episode_running(tmp_path):
    # The 0.3 rad step that ends the episode by default (test_jump_...) now only pauses the arm.
    result, ep, arm = run(tmp_path, {}, JumpBackend(), control={'crossfade_steps': 0},
                          on_violation='pause', seconds=1.0)
    assert result.end_reason == 'timeout'           # no longer 'safety'
    assert arm.n_servo == 0                          # the out-of-limit command is still never sent
    assert 'violation_relaxed' in events(ep)


def test_jump_ignore_sends_the_command_anyway(tmp_path):
    result, ep, arm = run(tmp_path, {}, JumpBackend(), control={'crossfade_steps': 0},
                          on_violation='ignore', seconds=1.0)
    assert result.end_reason == 'timeout'
    assert arm.n_servo > 0                            # driven through our step limit
    assert np.ptp(np.load(ep / TICKS)['q'][:, 0]) > 0.05      # joint 0 actually jumped
    assert 'violation_relaxed' in events(ep)


class CallLogArm(SimArm):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.calls = []

    def servo_j(self, q):
        super().servo_j(q)
        self.calls.append('servo_j')

    def servo_stop(self):
        self.calls.append('servo_stop')
        return super().servo_stop()


class FailingGripper(NoGripper):
    def command(self, g):
        raise RuntimeError('gripper command failed')


def test_gripper_failure_after_servoj_still_ends_in_servostop(tmp_path):
    arm = CallLogArm(config_mod.parse({'robot': {'dry_run': True}, 'cameras': {}, 'policy': {}}).robot)
    result, _, _ = run(tmp_path, {}, HoldBackend(), gripper=FailingGripper(), arm=arm)
    assert result.end_reason == 'error', result
    assert 'servo_j' in arm.calls and arm.calls[-1] == 'servo_stop', arm.calls


class NanGripperBackend(HoldBackend):
    def infer(self, obs):
        chunk = super().infer(obs)
        chunk.gripper[2] = np.nan
        return chunk


class LogGripper(NoGripper):
    def __init__(self):
        self.commands = []

    def command(self, g):
        self.commands.append(g)


def test_nan_gripper_target_stops_the_episode_before_reaching_the_gripper(tmp_path):
    gripper = LogGripper()
    result, _, _ = run(tmp_path, {}, NanGripperBackend(), gripper=gripper)
    assert result.end_reason == 'safety' and result.detail['violation'] == 'invalid_target', result
    assert gripper.commands and np.all(np.isfinite(gripper.commands)), gripper.commands


def test_nan_gripper_target_ignore_holds_and_keeps_running(tmp_path):
    gripper = LogGripper()
    result, ep, _ = run(tmp_path, {}, NanGripperBackend(), gripper=gripper, on_violation='ignore',
                        seconds=1.0)
    assert result.end_reason == 'timeout', result
    assert gripper.commands and np.all(np.isfinite(gripper.commands)), gripper.commands
    assert 'violation' in [e['reason'] for e in read_jsonl(ep / EVENTS) if e['kind'] == 'hold']


# --- after a hold: the arm coasts on; a target refused while not servoing ---

ROBOT = config_mod.parse({'robot': {'dry_run': True}}).robot


class CoastingArm(SimArm):
    """servoStop slows each joint at `decel` rad/s^2 instead of stopping it dead (SimArm), as a real
    arm runs on for a moment after servoStop."""
    def __init__(self, cfg, decel=10.0):
        super().__init__(cfg)
        self.decel, self.coasting = decel, False

    def _advance(self):
        if not self.coasting:
            return super()._advance()
        now = time.monotonic()
        dt, self._t = now - self._t, now
        v = np.sign(self._qd) * np.maximum(np.abs(self._qd) - self.decel * dt, 0.0)
        self._q = self._q + 0.5 * (self._qd + v) * dt
        self._qd, self._target = v, self._q.copy()
        self.coasting = bool(v.any())

    def servo_j(self, q):
        self._advance()
        self.coasting = False
        super().servo_j(q)

    def servo_stop(self):
        self._advance()
        self.coasting = True
        return self.program_running


class NeverStillArm(SimArm):
    """Reads 0.05 rad/s on every joint, moving or not: a speed that never settles."""
    def read_state(self):
        state = super().read_state()
        state.qd = state.qd + 0.05
        return state


class DoorShaped(PolicyBackend):
    """Shaped like the door chain: each chunk runs wrist 3 from the last target to the next over 0.1 s
    (0.5 rad/s) and holds there. It steps on from its own target, and restarts from the arm only on a
    held observation. Calls in `jumps` also move joint 0 by 0.3 rad: a target the step limit refuses."""
    def __init__(self, jumps=()):
        self.jumps = set(jumps)
        self.reset()

    def connect(self):
        return PolicyInfo('door-shaped', 4, 0.1, [])

    def reset(self):
        self.n, self.q, self.seen = 0, None, []

    def infer(self, obs):
        self.n += 1
        self.seen.append(obs)
        if self.q is None or obs.held:
            self.q = obs.q.copy()
        if self.n in self.jumps:
            self.q[0] += 0.3
        q_from = self.q.copy()
        self.q[5] += 0.05
        return ActionChunk(np.stack([q_from, self.q, self.q, self.q]), np.zeros(4), 0.1, time.monotonic())

    def close(self):
        pass


def q_at(ep, t):
    """The arm's joints at the first tick at or after time t."""
    ticks = np.load(ep / TICKS)
    return ticks['q'][np.searchsorted(ticks['t'], t)]


def test_the_held_observation_waits_for_the_arm_to_stop(tmp_path):
    # Call 5's jump holds the arm (pause) with wrist 3 at 0.5 rad/s; it then coasts for ~50 ms.
    backend = DoorShaped(jumps={5})
    result, ep, _ = run(tmp_path, {}, backend, seconds=1.5, arm=CoastingArm(ROBOT), on_violation='pause',
                        control={'crossfade_steps': 0})
    held = [o for o in backend.seen if o.held]
    resume = [e['t'] for e in read_jsonl(ep / EVENTS) if e['kind'] == 'resume']
    assert result.end_reason == 'timeout' and held and resume, result
    assert np.abs(held[0].qd).max() <= STOPPED_QD_RAD_S
    np.testing.assert_allclose(q_at(ep, resume[0]), held[0].q, atol=1e-3)     # restarts where the arm is


def test_the_wait_for_the_arm_to_stop_is_capped(tmp_path):
    backend = DoorShaped(jumps={5})
    result, ep, _ = run(tmp_path, {}, backend, seconds=1.5, arm=NeverStillArm(ROBOT), on_violation='pause',
                        control={'crossfade_steps': 0})
    kinds = events(ep)
    assert result.end_reason == 'timeout' and 'still_moving' in kinds and 'resume' in kinds, result


class QuietCamera(ThreadedCamera):
    """30 fps, except none while time.monotonic() < quiet_until."""
    def __init__(self, name):
        super().__init__(name)
        self._seq, self.quiet_until = 0, 0.0

    def _open(self):
        pass

    def _grab(self):
        time.sleep(1 / 30)
        if time.monotonic() < self.quiet_until:
            return None
        self._seq += 1
        return Frame(np.zeros((48, 64, 3), np.uint8), None, time.monotonic(), self._seq)

    def _close(self):
        pass


class Ramp(PolicyBackend):
    """Like a VLA: each chunk is 1 s of targets from the observed joints, wrist 3 at 0.3 rad/s,
    crossfaded into the trajectory. Call 2 of an episode silences the camera for 0.6 s, mid-motion."""
    def __init__(self, camera):
        self.camera, self.n = camera, 0

    def connect(self):
        return PolicyInfo('ramp', 15, 1 / 15, ['base'])

    def infer(self, obs):
        self.n += 1
        if self.n == 2:
            self.camera.quiet_until = time.monotonic() + 0.6
        q = obs.q + np.arange(15)[:, None] / 15 * 0.3 * np.eye(6)[5]
        return ActionChunk(q, np.zeros(15), 1 / 15, obs.t)

    def reset(self):
        self.n = 0

    def close(self):
        pass


def test_a_crossfade_after_a_hold_starts_where_the_arm_stopped(tmp_path):
    # The stale camera holds the arm at ~0.25 rad/s, and it coasts ~0.03 rad past where servoStop caught
    # it: a first resume target from there is over the step limit (0.02 rad) and stops the episode.
    camera = QuietCamera('base')
    result, ep, _ = run(tmp_path, {'base': {'type': 'synthetic'}}, Ramp(camera), seconds=2.0,
                        cameras={'base': camera}, arm=CoastingArm(ROBOT, decel=1.0))
    assert result.end_reason == 'timeout', result
    assert result.holds == 1 and 'resume' in events(ep)


def test_a_refused_resume_target_restarts_the_backend_from_the_arm(tmp_path):
    # pause: call 5's jump holds the arm. Call 6 (held) jumps too, so its resume target is refused while
    # the arm holds. Unless call 7 is `held` as well, a backend that steps on from its own targets keeps
    # asking for targets the arm never reached, and the arm never resumes.
    backend = DoorShaped(jumps={5, 6})
    result, ep, _ = run(tmp_path, {}, backend, seconds=1.5, on_violation='pause', control={'crossfade_steps': 0})
    assert result.end_reason == 'timeout', result
    assert [o.held for o in backend.seen[4:7]] == [False, True, True]
    assert 'resume' in events(ep)


class NanFirstChunk(HoldBackend):
    """Holds still; the first chunk of each episode has a NaN gripper."""
    n = 0

    def reset(self):
        self.n = 0

    def infer(self, obs):
        self.n += 1
        chunk = super().infer(obs)
        if self.n == 1:
            chunk.gripper[:] = np.nan
        return chunk


@pytest.mark.parametrize('on_violation', ['ignore', 'pause'])
def test_a_nan_chunk_does_not_block_the_chunks_after_it(tmp_path, on_violation):
    # The NaN chunk is refused while the arm is not servoing. Left in the buffer, it would blend into
    # every later chunk as NaN (0 x NaN is NaN), and nothing would be sent again.
    result, _, arm = run(tmp_path, {}, NanFirstChunk(), on_violation=on_violation, seconds=1.0)
    assert result.end_reason == 'timeout', result
    assert arm.n_servo > 0


class EndsMeasured(HoldBackend):
    """Stops at its third call with what it measured, one value of which JSON cannot write."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def infer(self, obs):
        self.calls += 1
        if self.calls == 3:
            raise PolicyDone('printer_pose_off', {'offset_m': 0.031, 'looks': [{'camera': 'wrist', 'px': 412}],
                                                  'source': Path('/cal/wrist.yaml')})
        return super().infer(obs)


def test_a_stop_saves_what_the_backend_measured(tmp_path):
    result, ep, _ = run(tmp_path, {}, EndsMeasured(), seconds=5)
    measured = {'offset_m': 0.031, 'looks': [{'camera': 'wrist', 'px': 412}], 'source': Path('/cal/wrist.yaml')}
    assert (result.end_reason, result.detail) == ('policy_done', {'detail': 'printer_pose_off', 'measured': measured})
    end = [e for e in read_jsonl(ep / EVENTS) if e['kind'] == 'end']
    assert end[-1]['measured'] == {**measured, 'source': '/cal/wrist.yaml'}


def test_the_recorder_writes_a_value_json_cannot_as_text(tmp_path):
    rec = EpisodeRecorder(tmp_path / 'ep', {}, config_mod.parse({'robot': {'dry_run': True}}).logging)
    rec.start({'calibration': Path('/cal/wrist.yaml')})
    rec.log_event('note', cameras={'wrist'}, seen=np.bool_(False))
    rec.finish({'result': 'ok'})
    assert json.loads((rec.dir / META).read_text())['calibration'] == '/cal/wrist.yaml'
    assert [e['cameras'] for e in read_jsonl(rec.dir / EVENTS) if e['kind'] == 'note'] == ["{'wrist'}"]
    assert [e['seen'] for e in read_jsonl(rec.dir / EVENTS) if e['kind'] == 'note'] == [False]


def test_an_end_the_log_cannot_write_still_ends_the_episode(tmp_path, monkeypatch):
    write = EpisodeRecorder.log_event

    def log_event(self, kind, **fields):
        if kind == 'end':
            raise OSError('disk full')
        write(self, kind, **fields)

    monkeypatch.setattr(EpisodeRecorder, 'log_event', log_event)
    out = []
    t = threading.Thread(target=lambda: out.append(run(tmp_path, {}, EndsMeasured(), seconds=5)), daemon=True)
    t.start()
    t.join(30)
    assert not t.is_alive(), 'the episode never ended'
    assert (out[0][0].end_reason, out[0][0].detail['detail']) == ('policy_done', 'printer_pose_off')
