"""Run a Go2 policy in CPU MuJoCo. Render the resulting poses, never scripted gait."""
import argparse
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from stair_bench import rollout
from stair_preview_bench import DEFAULT, ProfilePolicy, ToeProbe
from terrain_study_native import ROOT, Trial, put

WIDTH, HEIGHT = 960, 544


def scene(trial):
    # All dynamics come from Trial. Meshes and markings are display-only.
    robot = ROOT/'go2-lab/go2_supermimic/robot'
    root = ET.parse(robot/'go2.xml').getroot()
    root.find('compiler').set('meshdir', str(robot/'assets'))
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth=str(WIDTH), offheight=str(HEIGHT), fovy='38')
    ET.SubElement(visual, 'headlight', diffuse='.65 .67 .7', ambient='.35 .35 .35')
    ET.SubElement(visual, 'quality', shadowsize='2048', offsamples='4')
    asset = root.find('asset')
    ET.SubElement(asset, 'texture', type='skybox', builtin='gradient', width='512', height='3072',
                  rgb1='.12 .19 .25', rgb2='.65 .73 .78')
    world = root.find('worldbody')

    def box(x, y, z, dx, dy, dz, color):
        g = ET.SubElement(world, 'geom', type='box', rgba=color+' 1', contype='0', conaffinity='0')
        put(g, 'pos', [x, y, z])
        put(g, 'size', [dx, dy, dz])

    for j, (a, b, h) in enumerate(trial.segments):
        color = '.32 .42 .49' if j % 2 else '.40 .50 .56'
        box((a+b)/2, 0, (h-2)/2, (b-a)/2, 3, (h+2)/2, color)
        if 1 <= j <= 4:
            up = trial.kind == 'stairs_up'
            x = a+.014 if up else a-.014
            z = h if up else trial.segments[j-1][2]
            box(x, 0, z+.001, .014, 3, .001, '.98 .66 .20')
        for side in (-1, 1):
            box((a+b)/2, side*.87, h+.001, (b-a)/2, .015, .001, '.79 .86 .89')
        for x in np.arange(np.ceil(2*a)/2, b, .5):
            if x > a+.03:
                box(x, 0, h+.001, .003, 3, .001, '.52 .62 .67')
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    assert [m.joint(i).name for i in range(m.njnt)] == [trial.m.joint(i).name for i in range(trial.m.njnt)]
    return m, mj.MjData(m)


def camera(cam, opt, trial):
    cam.azimuth = 71 if trial.kind == 'stairs_up' else 109
    cam.elevation, cam.distance = -13, 2.35
    opt.geomgroup[3] = 0
    opt.sitegroup[:] = 0


def pose(m, d, cam, q):
    d.qpos[:] = q
    mj.mj_forward(m, d)
    cam.lookat[:] = q[:3] + [.12, 0, -.04]


def playback(m, d, trial, frames):
    import mujoco.viewer
    with mujoco.viewer.launch_passive(m, d) as viewer:
        camera(viewer.cam, viewer.opt, trial)
        start = time.monotonic()
        for i, (q, *_) in enumerate(frames):
            if not viewer.is_running():
                return False
            with viewer.lock():
                pose(m, d, viewer.cam, q)
            viewer.sync()
            time.sleep(max(0., start+(i+1)*.02-time.monotonic()))
    return True


def render(m, d, trial, frames, writer, preview):
    import matplotlib.font_manager as fm
    font = ImageFont.truetype(fm.findfont('DejaVu Sans'), 17)
    bold = ImageFont.truetype(fm.findfont(fm.FontProperties(family='DejaVu Sans', weight='bold')), 20)
    cam, opt = mj.MjvCamera(), mj.MjvOption()
    camera(cam, opt, trial)
    label = 'ASCENT' if trial.kind == 'stairs_up' else 'DESCENT'
    with mj.Renderer(m, height=HEIGHT, width=WIDTH) as renderer:
        for i in range(0, len(frames), 2):
            q, speed, cleared, tilt = frames[i]
            pose(m, d, cam, q)
            renderer.update_scene(d, camera=cam, scene_option=opt)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image, 'RGBA')
            draw.rectangle((0, 0, WIDTH, 53), fill=(12, 26, 40, 240))
            draw.text((23, 13), 'GO2   /   '+label, '#ffbf59', font=bold)
            draw.text((277, 15), f'4 x {trial.height*100:.0f} cm     Tread {trial.info["tread_m"]*100:.0f} cm', 'white', font=font)
            draw.text((WIDTH-24, 15), 'MUJOCO    /    IDEAL PREVIEW' if preview else 'MUJOCO    /    PROPRIOCEPTION ONLY', '#a9d9e6', font=font, anchor='ra')
            draw.rectangle((0, HEIGHT-46, WIDTH, HEIGHT), fill=(12, 26, 40, 234))
            draw.text((23, HEIGHT-35), f'{(i+1)*.02:4.2f} s       Command {speed:.2f} m/s       Tilt {tilt:4.1f} deg', 'white', font=font)
            if cleared:
                draw.text((WIDTH-24, HEIGHT-35), 'ALL FOUR FEET CLEAR', '#72efbd', font=font, anchor='ra')
            draw.rectangle((0, HEIGHT-4, WIDTH*(i+2)/len(frames), HEIGHT), fill='#62d9d1')
            writer.append_data(np.asarray(image))


def compare(actor, args, writer):
    """Synchronized trajectories; slow motion around the first approach only."""
    import matplotlib.font_manager as fm
    font = ImageFont.truetype(fm.findfont('DejaVu Sans'), 21)
    bold = ImageFont.truetype(fm.findfont(fm.FontProperties(family='DejaVu Sans', weight='bold')), 24)
    shots = []
    for preview in (None, ProfilePolicy(args.weights)):
        trial = Trial('stairs_up', args.seed, False,
                      staircase=(args.height/100, args.tread/100, 1.1, args.speed))
        probe = ToeProbe(trial)
        frames = []

        def capture(g, tick):
            frames.append((g.d.qpos.copy(), int(probe.edge_ticks[0])*5, g.cleared,
                           probe.margin[:2, 0].copy()))

        result = rollout(actor, [trial], capture=capture, preview=preview, substep=probe.observe)[0]
        print('preview' if preview else 'blind', 'cleared', result['clear_and_survive'],
              'first approach (FR, FL) m', probe.margin[:2, 0], flush=True)
        shots.append(frames)
    m, d = scene(trial)
    cam, opt = mj.MjvCamera(), mj.MjvOption()
    camera(cam, opt, trial)
    cam.azimuth, cam.elevation, cam.distance = 81, -10, 2.05
    colors = ('#ffbf59', '#72efbd')
    with mj.Renderer(m, height=HEIGHT, width=WIDTH) as renderer:
        i = 0
        while i < min(map(len, shots)):
            t = (i+1)*.02
            slow = 1.4 <= t < 2.8
            image = Image.new('RGB', (1536, 672), '#0c1a28')
            draw = ImageDraw.Draw(image)
            draw.text((28, 16), f'GO2     /     4 x {args.height:g} cm ascent     /     {args.tread:g} cm tread     /     {args.speed:.2f} m/s',
                      'white', font=bold)
            rate = '0.25x' if slow else '1.00x'
            draw.text((1508, 18), f'MuJoCo     /     {t:4.2f} s     /     {rate}', '#a9d9e6', font=font, anchor='ra')
            for j, frames in enumerate(shots):
                q, edge_ms, cleared, margin = frames[i]
                pose(m, d, cam, q)
                renderer.update_scene(d, camera=cam, scene_option=opt)
                panel = Image.fromarray(renderer.render()).crop((99, 22, 861, 522))
                left = j*768
                image.paste(panel, (left+3, 110))
                draw.text((left+28, 65), ['A    /    Proprioception', 'B    /    Ideal terrain preview'][j],
                          colors[j], font=bold)
                if cleared:
                    draw.text((left+740, 68), 'FLIGHT CLEAR', colors[j], font=font, anchor='ra')
                meters = '  /  '.join(f'{v*100:+.1f}' if np.isfinite(v) else '...' for v in margin)
                draw.text((left+28, 625), f'First lip  FR / FL   {meters} cm', 'white', font=font)
                draw.text((left+740, 625), f'Side contact   {edge_ms} ms', colors[j], font=font, anchor='ra')
            draw.rectangle((0, 667, int(1536*t/8), 671), fill='#62d9d1')
            for _ in range(2 if slow else 1):
                writer.append_data(np.asarray(image))
            i += 1 if slow else 2


def main():
    import imageio.v2 as imageio
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--actor', type=Path, default=ROOT/'go2-lab/weights/stairs.ts')
    p.add_argument('--height', type=float, default=17, help='riser in cm')
    p.add_argument('--tread', type=float, default=32, help='tread in cm')
    p.add_argument('--speed', type=float, default=.62)
    p.add_argument('--seed', type=int, default=77001)
    p.add_argument('--direction', choices=['up','down','both'], default='both')
    p.add_argument('--preview', action='store_true', help='Use ideal local terrain preview')
    p.add_argument('--weights', type=Path, default=DEFAULT, help='Preview residual JSON')
    p.add_argument('--compare', action='store_true', help='Encode synchronized blind and preview ascent')
    p.add_argument('--view', action='store_true', help='replay in a MuJoCo window instead of encoding video')
    p.add_argument('--out', type=Path, default=ROOT/'outputs/stairs/demo.mp4')
    args = p.parse_args()
    if not 0 < args.height <= 28 or not 20 <= args.tread <= 50 or not .1 <= args.speed <= 1.5:
        p.error('expected height (0,28] cm, tread [20,50] cm and speed [0.1,1.5] m/s')
    torch.set_num_threads(1)
    actor = torch.jit.load(str(args.actor), map_location='cpu').eval()
    if args.compare and (args.view or args.direction == 'down'):
        p.error('--compare produces an ascent video; use --preview --view for a live window')
    writer = None
    if not args.view:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(args.out), fps=25, codec='libx264', quality=8, pixelformat='yuv420p')
    try:
        if args.compare:
            compare(actor, args, writer)
            return
        for direction in (('up', 'down') if args.direction == 'both' else (args.direction,)):
            trial = Trial('stairs_'+direction, args.seed, False,
                          staircase=(args.height/100, args.tread/100, 1.1, args.speed))
            frames = []
            def capture(g, tick):
                tilt = np.degrees(np.arccos(np.clip(g.d.xmat[1, 8], -1, 1)))
                frames.append((g.d.qpos.copy(), g.cmd[0], g.cleared, tilt))
            preview = ProfilePolicy(args.weights) if args.preview else None
            result = rollout(actor, [trial], capture=capture, preview=preview)[0]
            print(direction, {k: result[k] for k in ('clear_and_survive','falls','dx','max_tilt')}, flush=True)
            m, d = scene(trial)
            if args.view:
                if not playback(m, d, trial, frames):
                    break
            else:
                render(m, d, trial, frames, writer, preview)
    finally:
        if writer is not None:
            writer.close()


if __name__ == '__main__':
    main()
