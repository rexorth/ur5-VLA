"""Bring-up step 1 for the printer-door policy: run a RECORDED episode through the door backend, offline.

Nothing connects to the robot. The recorded joints, gripper and F/T readings, and the recorded wrist
frames, are fed to `DoorBackend.infer()` every 0.1 s exactly as the control loop would feed it, so the
whole live path runs -- the tool-weight compensation, the window peaks, the handle detection and its ray
onto the handle's circle, the 69 inputs, the policy and its action chain -- and every step is saved
for the training side to compare against its twin replaying the same joints. The actions are NOT
applied (the arm follows the recording), so the inputs that depend on them -- rows 18-20 (the target's
lead), 30 and 32-38 (the last command) -- drift from a closed-loop run; every other row is comparable.

    .venv-lerobot/bin/python scripts/door_offline.py \
        --ticks ../robosimstudio-abhay/examples/live/twins/printer_door/ref/ticks_ep008.npz \
        --frames wrist=/data/ur5VLA-data/20261106-031031_demo/ep_008/cameras/wrist/rgb \
        --frames base=/data/ur5VLA-data/20261106-031031_demo/ep_008/cameras/base/rgb \
        --checkpoint <ckpt.pt> --out door_offline_ep008.npz

The ticks file needs t, q, gripper and ft (per tick; ticks.npz from a recording works too). The
frames are timed by their order at --fps from the first tick (the 2026-11-06 recordings kept no frame
index). Getting this right matters: the handle's ray is cast from the arm's pose when the frame was
taken, and on episode 8 timing the frames at 30 fps put the shut door's handle 3 mm (median) off its
circle, against 8 mm when they were spread over the ticks' span. Recorded ticks hold per-tick F/T
means, not the binned extremes a live run sees, so the offline peaks (rows 27-29) run low.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np

from ur5vla import config as config_mod
from ur5vla.cli import _backend_context
from ur5vla.policy.base import PolicyDone
from ur5vla.policy.door import DoorBackend
from ur5vla.types import CameraIntrinsics, Frame, Observation

# The cameras' factory colour intrinsics at 640 x 480, what the live cameras report, so the offline
# rays match the live ones: the wrist D415 (serial 234422064578) and the base OAK-D (14442C10F10E3BD400).
D415_640 = CameraIntrinsics(607.3008, 607.1533, 324.5818, 233.7083, 640, 480)
OAK_BASE_640 = CameraIntrinsics(515.33, 514.68, 308.67, 239.00, 640, 480)
INTRINSICS = {'wrist': D415_640, 'base': OAK_BASE_640}


class OfflineCamera:
    """Stands in for a started camera: all the context builder asks of one is its intrinsics."""

    def __init__(self, intrinsics):
        self._intrinsics = intrinsics

    def intrinsics(self):
        return self._intrinsics


class ZeroPolicy:
    """Stands in for the network (--no-policy): every action zero, so only the inputs are exercised."""
    iter = -1

    def act(self, x):
        return np.zeros(7)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ticks', required=True)
    ap.add_argument('--frames', required=True, action='append', metavar='[CAMERA=]DIR',
                    help="a directory of a camera's rgb frames, in order; CAMERA is a policy.cameras name "
                         "(default wrist). Repeat for each camera. Cameras given no frames see nothing")
    ap.add_argument('-c', '--config', default='configs/door.yaml')
    ap.add_argument('-p', '--policy', default='configs/policy/door_rl.yaml')
    ap.add_argument('--checkpoint', help='overrides policy.checkpoint')
    ap.add_argument('--no-policy', action='store_true', help='zero actions, no checkpoint: inputs only')
    ap.add_argument('--printer', nargs=3, type=float, metavar=('X', 'Y', 'YAW_DEG'),
                    help='overrides policy.printer (base frame, m, deg)')
    ap.add_argument('--fps', type=float, default=30.0, help="the frames' rate, from the first tick")
    ap.add_argument('--frame-offset-s', type=float, default=0.0, help='shift every frame time by this')
    ap.add_argument('--stop-at-success', action='store_true')
    ap.add_argument('--out', default='door_offline.npz')
    args = ap.parse_args(argv)

    cfg = config_mod.load(args.config, args.policy)
    params = dict(cfg.policy)
    params.pop('backend')
    if args.checkpoint:
        params['checkpoint'] = args.checkpoint
    if args.printer:
        params['printer'] = {'x': args.printer[0], 'y': args.printer[1], 'yaw_deg': args.printer[2]}
    files: dict[str, list[str]] = {}
    for spec in args.frames:
        name, _, folder = spec.rpartition('=')
        name = name or 'wrist'
        if name not in params['cameras']:
            print(f'--frames {spec}: no camera {name!r} in policy.cameras ({", ".join(params["cameras"])})',
                  file=sys.stderr)
            return 2
        files[name] = sorted(glob.glob(str(Path(folder) / '*.jpg')) + glob.glob(str(Path(folder) / '*.png')))
        if not files[name]:
            print(f'no frames in {folder}', file=sys.stderr)
            return 2
    backend = DoorBackend(**params)
    cameras = {name: OfflineCamera(INTRINSICS.get(name)) for name in params['cameras']}
    backend.attach(_backend_context(cfg, cameras))
    if args.no_policy:          # connect() loads the checkpoint; stand in for it
        import ur5vla.policy.door as door_mod
        backend.cfg.checkpoint = __file__
        real_load = door_mod.load_runtime

        def load(path):
            rt = real_load(path)
            rt.Policy = lambda *a, **k: ZeroPolicy()
            return rt
        door_mod.load_runtime = load
    info = backend.connect()
    backend.reset()

    ticks = np.load(args.ticks)
    t = ticks['t'] - ticks['t'][0]
    q, grip, ft = ticks['q'], ticks['gripper'], ticks['ft']
    qd = np.gradient(q, t, axis=0)
    t_frames = {name: np.arange(len(f)) / args.fps + args.frame_offset_s for name, f in files.items()}
    print(f'{len(t)} ticks over {t[-1]:.1f} s; frames: '
          + ', '.join(f'{name} {len(f)}' for name, f in files.items())
          + f'; policy {info.metadata["checkpoint"]} (update {info.metadata["checkpoint_iter"]})')

    from PIL import Image
    cams = list(files)
    look_keys = ('found', 'accepted', 'fused', 'u', 'v', 'off_m', 'range_m', 'px', 'point')
    rows: dict[str, list] = {k: [] for k in ('t', 'x', 'a', 'door_deg', 'door_age_s', 'f_peak', 'tau_peak',
                                             'wrench', 'closure', 'handle_live', 'q_target', 'reanchored')}
    rows.update({f'look_{c}_{k}': [] for c in cams for k in look_keys})
    end = None
    i_prev = 0
    for ts in np.arange(0.1, t[-1], 0.1):
        i = int(np.searchsorted(t, ts, side='right') - 1)
        images = {}
        for name in cams:
            k = int(np.searchsorted(t_frames[name], ts, side='right') - 1)
            if k >= 0:
                rgb = np.asarray(Image.open(files[name][k]).convert('RGB'))
                images[name] = Frame(rgb, None, float(t_frames[name][k]), k)
        window = slice(i_prev + 1, i + 1)
        obs = Observation(images, q[i].copy(), float(grip[i]), None, '', float(t[i]), ft[i].copy(), qd=qd[i].copy(),
                          ft_min=ft[window].min(axis=0), ft_max=ft[window].max(axis=0))
        i_prev = i
        try:
            chunk = backend.infer(obs)
        except PolicyDone as exc:
            end = (float(ts), str(exc))
            print(f'{ts:6.1f} s  {exc}')
            if args.stop_at_success:
                break
            continue
        inf = chunk.info
        rows['t'].append(t[i])
        for key in ('x', 'a', 'door_deg', 'door_age_s', 'f_peak', 'tau_peak', 'wrench', 'closure', 'handle_live',
                    'reanchored'):
            rows[key].append(inf[key])
        for name in cams:
            look = inf['look'].get(name) or {}
            rows[f'look_{name}_found'].append(bool(look.get('found', False)))
            rows[f'look_{name}_accepted'].append(bool(look.get('accepted', False)))
            rows[f'look_{name}_fused'].append(bool(look.get('fused', False)))
            for key, src in (('u', 'u'), ('v', 'v'), ('off_m', 'off_circle_m'), ('range_m', 'range_m')):
                rows[f'look_{name}_{key}'].append(look.get(src, np.nan))
            rows[f'look_{name}_px'].append(look.get('pixels', 0))
            rows[f'look_{name}_point'].append(look.get('point', np.full(3, np.nan)))
        rows['q_target'].append(chunk.q_targets[1])

    out = {k: np.asarray(v) for k, v in rows.items()}
    np.savez_compressed(args.out, **out)
    n = len(out['t'])
    print(f'\n{n} steps -> {args.out}')
    for name in cams:
        found, acc = out[f'look_{name}_found'], out[f'look_{name}_accepted']
        off = out[f'look_{name}_off_m'][found]
        last = out['t'][acc][-1] if acc.any() else float('nan')
        print(f'{name}: handle found in {found.mean():.0%} of steps, accepted {acc.mean():.0%} (last at '
              f'{last:.1f} s); off-circle median {np.nanmedian(off) * 1000 if len(off) else float("nan"):.1f} mm'
              + ('' if backend.eyes[name].cfg.fuse else '  [logged only]'))
    for ts in (0, 10, 20, 30, 35, 40, 45, 50):
        j = int(np.searchsorted(out['t'], ts))
        if j < n:
            print(f'  t {out["t"][j]:5.1f} s  door {out["door_deg"][j]:6.1f} deg (age {out["door_age_s"][j]:4.1f} s)  '
                  f'f_peak {out["f_peak"][j]:5.1f} N  tau_peak {out["tau_peak"][j]:.2f} N·m  closure {out["closure"][j]:.2f}')
    w = out['wrench']
    print(f'contact wrench |F| median {np.median(np.linalg.norm(w[:, :3], axis=1)):.2f} N, '
          f'|T| median {np.median(np.linalg.norm(w[:, 3:], axis=1)):.3f} N·m over the episode')
    print(f'chain re-anchored {int(out["reanchored"][-1]) if n else 0} times (open loop: the arm follows the recording)')
    if end:
        print(f'ended at {end[0]:.1f} s: {end[1]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
