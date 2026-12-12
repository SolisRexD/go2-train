"""Smoke the shipped CPU actor against the real collision model, without an external prior."""
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def test_shipped_actor_handles_partial_histories_and_climbs(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    from stair_bench import rollout
    from terrain_study_native import Trial
    from terrain_study_trainenv_gate import exit_x
    # A long platform beyond the final nonzero segment is not an extra obstacle.
    assert exit_x([(0., 2., 0., 0.), (2., 4.5, .1, .1), (4.5, 9., 0., 0.)]) == 3.5
    actor = torch.jit.load(str(ROOT/'go2-lab/weights/stairs.ts'), map_location='cpu').eval()
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        up = Trial('stairs_up', 77001, False, staircase=(.17, .32, 1.1, .62))
        up.observation(0.)
        x = torch.tensor(up.hist)[None].repeat(2, 1, 1)
        x[0, :-1] = 5.
        with torch.inference_mode():
            y = actor(x, torch.tensor(up.mask)[None].repeat(2, 1))
        torch.testing.assert_close(y[0], y[1])
        group = [Trial('stairs_'+d, 77001, False, staircase=(.17, .32, 1.1, .62)) for d in ('up','down')]
        for r in rollout(actor, group):
            assert r['clear_and_survive'] and r['steps'] == 400
    finally:
        torch.set_num_threads(original)
