import numpy as np
import pytest
import torch

from go2_supermimic.env.sandbox import ProceduralField, TILE, RES, GRID, advance_navigation
from go2_supermimic.env.sandbox_world import (
    PLOT, MAX_RELIEF, MAX_GRADE, HF_MIN, HF_SPAN, SITE_JITTER,
    PREFAB_HALF, PAD_HALF, PAD_BLEND, BUILDING_SLOTS_PER_ENV,
)


def test_seeded_tiles_and_continuous_nonflat_seams():
    field = ProceduralField(42)
    for xy in ((0,0), (2,-3), (-17,24)):
        a = field.tile(*xy)
        np.testing.assert_array_equal(a, field.tile(*xy))
        assert a.shape == (GRID,GRID)
        assert HF_MIN < a.min() < a.max() < HF_MIN+HF_SPAN
        np.testing.assert_array_equal(a[:, -1], field.tile(xy[0]+1, xy[1])[:, 0])
        np.testing.assert_array_equal(a[-1, :], field.tile(xy[0], xy[1]+1)[0, :])
        assert np.ptp(a[:, -1]) > .01  # No forced flat corridors at chunk edges.
    assert not np.array_equal(field.tile(0,0), ProceduralField(43).tile(0,0))


def test_building_selection_respects_sites_and_spacing():
    field = ProceduralField(42)
    cells = torch.tensor([(x,y) for x in range(-6,7) for y in range(-6,7)])
    layout = field.layout(cells)
    accepted = layout[:,5] > 0
    assert 0 < accepted.sum() < len(cells)
    sites = layout[accepted]
    assert set(sites[:,3].long().tolist()) == {0,1,2}
    assert (sites[:,6] <= MAX_RELIEF).all()
    assert (sites[:,7] <= MAX_GRADE).all()
    assert (field.biome(sites[:,:2]) == 2).any()  # Avoid entire regions with no buildings.
    # Jitter never allows adjacent building footprints/foundation blends to touch.
    distance = (sites[:,None,:2]-sites[None,:,:2]).abs().amax(-1)
    distance.fill_diagonal_(torch.inf)
    assert distance.min() >= PLOT-2*SITE_JITTER-1e-5
    assert distance.min() > 2*(PAD_HALF+PAD_BLEND)
    assert distance.min()-2*PREFAB_HALF >= 3.-1e-5  # Clear passage between buildings.
    torch.testing.assert_close(field.ground_vertices(layout[~accepted,:2]),
                               field.natural_height(layout[~accepted,:2]))
    torch.testing.assert_close(field.layout(cells.flip(0)).flip(0), layout)


@pytest.mark.parametrize("seed", [42,43,44])
def test_training_neighborhoods_have_dense_buildings_with_bounded_pool(seed):
    field = ProceduralField(seed)
    cells = torch.tensor([(x,y) for x in range(-12,13) for y in range(-12,13)])
    layout = field.layout(cells)
    centers = torch.tensor([(x*TILE,y*TILE) for x in range(-4,5) for y in range(-4,5)])
    inside = (layout[None,:,:2]-centers[:,None,:]).abs().amax(-1) <= 1.5*TILE+PREFAB_HALF
    counts = (inside & (layout[None,:,5] > 0)).sum(-1)
    # Functional density targets over 81 reproducible windows per seed.
    assert counts.min() >= 6
    assert counts.float().mean() >= 9
    assert counts.max() <= BUILDING_SLOTS_PER_ENV


def test_spawns_stay_in_requested_chunk_near_building_seams():
    from go2_supermimic.env.sandbox import spawn_pose
    for seed in (42,43):
        for gx, gy in ((-2,0), (-1,0), (0,0), (1,-2), (2,-2), (2,0), (3,3)):
            for reverse in (False,True):
                xy, yaw = spawn_pose(gx, gy, seed, reverse)
                assert tuple(np.floor((xy+TILE/2)/TILE).astype(int)) == (gx,gy)
                assert np.isfinite(yaw)


def test_sampler_matches_grid_vertices_and_has_finite_gradients():
    field = ProceduralField(42)
    xy = torch.tensor([[.04,.08], [6.12,-5.76], [-101.2, 47.44]], requires_grad=True)
    sampled = field.sample(xy)
    torch.testing.assert_close(sampled, field.vertex_height(xy.detach()), atol=2e-5, rtol=2e-4)
    sampled.sum().backward()
    assert torch.isfinite(xy.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is optional for CPU previews")
def test_cpu_cuda_world_and_gradients_agree():
    field = ProceduralField(42)
    cells = torch.tensor([(x,y) for x in range(-4,5) for y in range(-4,5)])
    torch.testing.assert_close(field.layout(cells), field.layout(cells.cuda()).cpu(), atol=2e-5, rtol=2e-5)
    xy = (cells.float()*PLOT + torch.tensor([.37,-.59])).requires_grad_()
    device_xy = xy.detach().cuda().requires_grad_()
    cpu_height, device_height = field.sample(xy), field.sample(device_xy)
    torch.testing.assert_close(cpu_height, device_height.cpu(), atol=2e-5, rtol=2e-5)
    cpu_height.sum().backward()
    device_height.sum().backward()
    assert torch.isfinite(device_xy.grad).all()
    torch.testing.assert_close(xy.grad, device_xy.grad.cpu(), atol=1e-4, rtol=1e-4)


def test_navigation_does_not_move_on_zero_dt():
    field = ProceduralField(42)
    xy = torch.tensor([[2.35,0.]])
    state = {"holder_pos": xy.clone(), "holder_vel": torch.tensor([[1.,0.]]),
             "chase_pos": torch.tensor([[2.35,0.,.15]])}
    still = advance_navigation(state, torch.zeros(1), xy, field)
    for key in state:
        torch.testing.assert_close(still[key],state[key])
    moved = advance_navigation(state, torch.ones(1), xy, field)
    assert (moved['holder_pos']-xy).norm() > TILE/2


def test_base_collision_partition_preserves_outer_bounds_and_mass():
    from go2_supermimic.robot.go2 import get_spec
    from go2_supermimic.env.sandbox import split_base_collision
    original = get_spec().compile()
    model = split_base_collision(get_spec)().compile()
    original_id = original.geom('base_collision').id
    ids = [i for i in range(model.ngeom) if (model.geom(i).name or '').startswith('base_collision')]
    np.testing.assert_allclose((model.geom_pos[ids]-model.geom_size[ids]).min(0), original.geom_pos[original_id]-original.geom_size[original_id])
    np.testing.assert_allclose((model.geom_pos[ids]+model.geom_size[ids]).max(0), original.geom_pos[original_id]+original.geom_size[original_id])
    np.testing.assert_allclose(model.body_mass, original.body_mass)
    np.testing.assert_allclose(model.body_inertia, original.body_inertia)


def test_reward_direction_and_gradients():
    from go2_supermimic.env.sandbox import reward_density
    # Velocity tracking remains separate from the noise/building risk terms.
    s = torch.zeros(2,70)
    s[:,0], s[:,3], s[1,5] = .3, -1., .2
    s.requires_grad_()
    pose = torch.tensor([[-6.,0.,0.],[-6.,0.,0.]], requires_grad=True)
    gst = {'holder_pos': torch.tensor([[-6.,2.],[-6.,2.]])}
    action = torch.zeros(2,12,requires_grad=True)
    reward, terms = reward_density(s, pose, gst, action, action.detach(), ProceduralField(42))
    assert abs(terms['velocity'][0]) < 1e-6
    assert terms['velocity'][1] > 1.2
    reward.sum().backward()
    for item in (s,pose,action):
        assert torch.isfinite(item.grad).all()
