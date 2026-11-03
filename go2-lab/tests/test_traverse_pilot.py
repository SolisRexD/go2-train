"""Behavioral checks for the new pilot reward and fixed target."""

import torch

from go2_supermimic.env.traverse_pilot import (
    DEPTH, HEIGHT, SPAWN_X, THRESHOLD_X, foot_side_risk, reward_density,
)
from go2_supermimic.target.generator import BallTarget, BallTargetCfg, advance


def test_side_risk_clears_with_height_and_translation():
    center = torch.zeros(1, 2)
    feet = torch.tensor([[[THRESHOLD_X - SPAWN_X, 0., .022]]]).repeat(1, 4, 1)
    low = foot_side_risk(feet, center)
    raised = feet.clone()
    raised[..., 2] = HEIGHT + .06
    far = feet.clone()
    far[..., 0] += 1
    assert low.item() > .9
    assert foot_side_risk(raised, center).item() < .02
    assert foot_side_risk(far, center).item() < .001
    shift = torch.tensor([3., -2., 0.])
    torch.testing.assert_close(low, foot_side_risk(feet + shift, center + shift[:2]))


def test_tracking_and_gradients():
    s = torch.zeros(2, 70)
    s[:, 0] = .3
    s[:, 3] = -1
    s[1, 4] = .2
    s.requires_grad_()
    pose = torch.zeros(2, 3, requires_grad=True)
    a = torch.zeros(2, 12, requires_grad=True)
    reward, terms = reward_density(s, pose, torch.zeros(2, 2), a, a.detach())
    assert abs(terms["velocity"][0].item()) < 1e-6
    assert terms["velocity"][1].item() > 1.2
    reward.sum().backward()
    for value in (s, pose, a):
        assert torch.isfinite(value.grad).all()


def test_goal_stays_fixed_in_real_and_imagined_steps():
    target = BallTarget(BallTargetCfg(traverse_pilot=True), 2, "cpu")
    xy, yaw = torch.zeros(2, 2), torch.zeros(2)
    target.spawn(torch.arange(2), xy, yaw, xy, torch.ones(2, dtype=torch.bool),
                 torch.zeros(2, dtype=torch.bool))
    before = target.chase_pos.clone()
    imagined = advance(target.state(), torch.ones(2), xy, xy, yaw, target.cfg)
    target.step(torch.ones(2), xy, xy, yaw)
    torch.testing.assert_close(before, target.chase_pos)
    torch.testing.assert_close(before, imagined["chase_pos"])
    assert not target.has_dodge.any()
