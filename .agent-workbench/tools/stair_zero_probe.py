"""Compare four copies of a zero-delay controller under nominal Warp contacts."""
import json
from pathlib import Path
from stair_delay_fit import Channel, Preview, atlas, frozen_policy, make_env, simulate, torch


class Check(Channel):
    def dispatch(self, frames, teacher, alive, k):
        if k in (0, 1, 2, 5, 20, 50, 80, 120, 240, 399):
            f = frames[:, -1].view(4, -1, 45)
            t = teacher.view(4, -1, 12)
            diagnostics[k] = dict(max_state_difference=float((f-f[:1]).abs().max()),
                                  max_target_difference=float((t-t[:1]).abs().max()),
                                  states_over_1e_5=int(((f-f[:1]).abs().amax(2)>1e-5).sum()))
        return super().dispatch(frames, teacher, alive, k)


if __name__ == '__main__':
    lanes = atlas(192541)
    seed = 702135
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    domains = ['clean']*7
    env = make_env(lanes, 4*len(lanes)*len(domains), seed)
    diagnostics = {}
    try:
        actor, preview, gains = frozen_policy(env, 'cuda:0', 4)
        stats = simulate(env, actor, lanes, preview, len(domains), seed, preview=Preview(gains=gains),
                         channel=Check(domains, [0]*4, None, wide=True))
        result = dict(seed=seed, atlas=192541, identical_controllers=4, traces=diagnostics,
                      summary={key:stats[key].mean((1,2)).tolist() for key in ('clear','falls','rmse')})
        print(result)
        Path('outputs/repeatability.json').write_text(json.dumps(result, indent=2))
    finally:
        env.close()
