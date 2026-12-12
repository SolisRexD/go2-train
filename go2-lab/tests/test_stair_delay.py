"""A delay compensator may use past acknowledgements, never the current latency draw."""
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def test_stream_never_rolls_back_and_tracks_changes(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    from stair_delay import Stream
    stream = Stream(torch.full((1, 12), -1.), torch.tensor([-1]))
    schedule = [3, 0, 3, 3, 3, 1, 0] + [3]*25 + [1]*20
    for t, lag in enumerate(schedule):
        expected = max([i for i in range(t+1) if i+schedule[i] <= t], default=-1)
        applied = stream.deliver(torch.full((1, 12), float(t)), torch.tensor([lag]), t)
        assert int(applied[0, 0]) == expected
        if t == 0:
            assert stream.mean.item() == 0  # the first 60 ms packet has not arrived
        if t == 30:
            assert stream.mean.round().item() == 3
    assert stream.mean.round().item() == 1


def test_lookahead_uses_only_pending_packets_and_bypasses_zero(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    from stair_delay import STATE, Stream, pack
    neutral = torch.zeros(2, 12)
    feat = torch.randn(2, STATE)
    modes = torch.tensor([-1, -1])
    sent = []

    def predict(data):
        sent.append(data)
        return torch.ones_like(neutral)*.25

    stream = Stream(neutral, modes, predict)
    for tick in range(5):
        issued = stream.predict(feat, neutral, -1., 1.)
        assert torch.equal(issued[0], neutral[0])
        if tick < 3:
            assert torch.equal(issued[1], neutral[1])
        else:
            assert torch.all(issued[1] == .25)
        stream.deliver(issued, torch.tensor([0, 2]), tick)
    assert sent[-1][1, -3:].tolist() == [1, 1, 0]
    pending = torch.randn(2, 3, 12)
    a = pack(feat, feat, neutral, pending, torch.tensor([1, 2]))
    pending[:, 2] = 1e6
    assert torch.equal(a, pack(feat, feat, neutral, pending, torch.tensor([1, 2])))


def test_timing_receipts_match_training_and_hide_pending_schedule(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    from stair_delay import HISTORY, LEARNED, STATE, Stream, load_timing
    from stair_timing_fit import encode, samples
    timing = load_timing(ROOT/'go2-lab/weights/stair-timing.pt')
    length, batch = 48, 24
    codes, delays = samples(batch, length, 775, holdout=True)
    expected = encode(codes).reshape(batch, length, HISTORY, 5)
    neutral = torch.zeros(batch, 12)
    stream = Stream(neutral, torch.full((batch,), LEARNED), lambda x: neutral, timing=timing)
    with torch.inference_mode():
        for t in range(length):
            torch.testing.assert_close(stream.history, expected[:, t])
            stream.predict(torch.zeros(batch, STATE), neutral, -1., 1.)
            if t > 7:
                assert torch.equal(stream.horizon[::4], delays.view(batch, length)[::4, t])
            stream.deliver(neutral, delays.view(batch, length)[:, t], t)
        # Both sent packets are still in flight, with different scheduled dates.
        # With identical past feedback neither the horizon nor the action may differ.
        stream = Stream(neutral[:2], torch.full((2,), LEARNED), lambda x: x[:, -12:], timing=timing)
        stream.deliver(neutral[:2]+.5, torch.tensor([1, 3]), 0)
        out = stream.predict(torch.zeros(2, STATE), neutral[:2], -1., 1.)
        assert stream.horizon[0] == stream.horizon[1]
        torch.testing.assert_close(out[0], out[1])


def test_shipped_learned_stream_handles_switch_and_respects_zero_delay(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    from stair_delay import LEARNED, load_timing
    from stair_delay_bench import Trial, run, load, TIMING
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        weights = ROOT/'go2-lab/weights'
        model = load(weights/'stair-delay-wide.pt')
        actor = torch.jit.load(str(weights/'stairs.ts'), map_location='cpu').eval()
        cases = [(name, Trial('stairs_up', 77001, False, lag_override='neither',
                              staircase=(.17, .32, 1.1, .62))) for name in ('clean', 'switch')]
        ideal, switched = run(actor, model, cases, LEARNED, timing=load_timing(TIMING), long_gain=1.)
        assert ideal['estimate_ticks'] == [0]*400 and ideal['clear_and_survive']
        assert switched['clear_and_survive'] and switched['steps'] == 400
        for start, end, expected in [(10, 112, 1), (120, 256, 3), (264, 400, 2)]:
            assert set(switched['estimate_ticks'][start:end]) == {expected}
    finally:
        torch.set_num_threads(original)
