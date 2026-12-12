"""Synchronized CPU replay of the same Go2 ascent with and without delay prediction."""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import matplotlib.font_manager as fm
import mujoco as mj
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from stair_delay import LEARNED, LONG_GAIN, load_strength, load_timing
from stair_delay_bench import ROOT, Trial, WEIGHTS, DOMAINS, TIMING, load, run
from stair_demo import WIDTH, HEIGHT, scene, pose, camera


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path)
    p.add_argument('--variant', choices=['ewma', 'learned', 'strength'], default='learned')
    p.add_argument('--stress', action='store_true', help='Add unseen physical dynamics, noise and a push')
    p.add_argument('--delay', choices=DOMAINS, default='switch')
    p.add_argument('--seed', type=int, default=77001)
    p.add_argument('--height', type=int, default=17)
    p.add_argument('--out', type=Path, default=ROOT/'outputs/stairs/delay.mp4')
    a = p.parse_args()
    torch.set_num_threads(1)
    actor = torch.jit.load(str(ROOT/'go2-lab/weights/stairs.ts'), map_location='cpu').eval()
    learned = a.variant != 'ewma'
    model = load(a.weights or (WEIGHTS.with_name('stair-delay-wide.pt') if learned else WEIGHTS))
    timing = load_timing(TIMING) if learned else None
    head = load_strength(WEIGHTS.with_name('stair-strength.json')) if a.variant == 'strength' else None
    stress = a.stress or a.delay.startswith('stress')
    label = {'ewma': 'Adaptive prediction', 'learned': 'Learned timing', 'strength': 'Learned timing + gain'}
    shots = []
    for mode in (0, LEARNED if learned else -1):
        trial = Trial('stairs_up', a.seed, stress, lag_override='neither', staircase=(a.height/100, .32, 1.1, .62))
        frames = []

        def capture(g, tick, delay, estimate):
            frames.append((g.d.qpos.copy(), delay*20, estimate*20, g.fell, g.cleared))

        row = run(actor, model, [(a.delay, trial)], mode, capture, timing=timing,
                  long_gain=1. if learned else LONG_GAIN, strength_weights=head)[0]
        print(mode, 'clear', row['clear_and_survive'], 'falls', row['falls'], 'x', round(row['dx'], 2))
        shots.append(frames)
    m, d = scene(trial)
    cam, opt = mj.MjvCamera(), mj.MjvOption()
    camera(cam, opt, trial)
    cam.azimuth, cam.elevation, cam.distance = 79, -11, 2.22
    colors = ('#ffbf59', '#72efbd')
    font = ImageFont.truetype(fm.findfont('DejaVu Sans'), 21)
    bold = ImageFont.truetype(fm.findfont(fm.FontProperties(family='DejaVu Sans', weight='bold')), 24)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    caption = 'MuJoCo + stress' if stress else 'MuJoCo'
    with mj.Renderer(m, height=HEIGHT, width=WIDTH) as renderer, imageio.get_writer(
            str(a.out), fps=25, codec='libx264', quality=8, pixelformat='yuv420p') as writer:
        for i in range(0, max(map(len, shots)), 2):
            image = Image.new('RGB', (1536, 672), '#0c1a28')
            draw = ImageDraw.Draw(image)
            delay = max(shots, key=len)[i][1]
            draw.text((28, 16), f'GO2    /    4 x {a.height} cm ascent    /    0.62 m/s    /    {caption}', 'white', font=bold)
            draw.text((1508, 18), f'{(i+1)*.02:.2f} s      |      Injected latency    {delay} ms', '#a9d9e6', font=font, anchor='ra')
            for j, frames in enumerate(shots):
                q, _, estimate, fell, cleared = frames[min(i, len(frames)-1)]
                pose(m, d, cam, q)
                renderer.update_scene(d, camera=cam, scene_option=opt)
                panel = Image.fromarray(renderer.render()).crop((99, 22, 861, 522))
                left = j*768
                image.paste(panel, (left+3, 110))
                draw.text((left+28, 65), ['A    /    No compensation', 'B    /    '+label[a.variant]][j],
                          colors[j], font=bold)
                status = 'FALL  /  frozen' if fell else ('FLIGHT CLEAR' if cleared else '')
                draw.text((left+740, 68), status, '#ff967e' if fell else colors[j], font=font, anchor='ra')
                draw.text((left+28, 625), f'Lookahead    {estimate if j else 0} ms', colors[j], font=font)
                draw.text((left+740, 625), f'Position    {q[0]:.2f} m', 'white', font=font, anchor='ra')
            draw.rectangle((0, 667, int(1536*(i+2)/400), 671), fill='#62d9d1')
            writer.append_data(np.asarray(image))


if __name__ == '__main__':
    main()
