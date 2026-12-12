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


def test_preview_is_local_and_symmetric(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    from stair_preview import correction, SIZE
    # SDK and teacher swap the two legs in each pair. The correction must follow
    # the nearby foot under that permutation and a translated world frame.
    target = torch.tensor([[0., .9, -1.8]*4])
    feet = torch.zeros(1, 4, 3)
    feet[0, 0, 0] = .42
    weights = torch.full((1, SIZE), .2)

    def apply(feet, vx=.6, rise=.17, offset=0.):
        return correction(target, target, torch.tensor([vx]), feet+offset,
                          torch.tensor([[.55+offset]]), torch.tensor([[rise+offset]]),
                          torch.tensor([[rise]]), weights, target-1., target+1.)

    for v, h in ((0., .17), (-.25, .17), (.6, 0.), (.6, -.17), (1.2, .17)):
        assert torch.equal(apply(feet, v, h), target)
    result = apply(feet)
    assert result[0, 2] < target[0, 2]
    assert torch.equal(result[:, 3:], target[:, 3:])
    other = apply(feet[:, [1, 0, 3, 2]], offset=5.)
    torch.testing.assert_close(other[:, 3:6], result[:, :3])


def test_preview_clears_first_lip_before_contact(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    from stair_preview_bench import DEFAULT, ProfilePolicy, Trial, evaluate
    actor = torch.jit.load(str(ROOT/'go2-lab/weights/stairs.ts'), map_location='cpu').eval()
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        group = [Trial('stairs_up', 77001, False, staircase=(h, .32, 1.1, .62)) for h in (.17, 0.)]
        up, flat = evaluate(actor, group, ProfilePolicy(DEFAULT))
        assert flat['onset'] is None
        assert up['clear_and_survive'] and up['onset']['distance_m'] > .15
        assert up['onset']['time_s'] < up['first_contact_s']
        assert min(up['approach_s'][i][0] for i in (0, 1)) < up['first_contact_s']
        assert up['first'] == 1.
    finally:
        torch.set_num_threads(original)
