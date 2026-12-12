# State

Updated 2026-12-13 (Asia/Hong_Kong).

- Server `/root/supermimic/stairs-20261213/`: single GPU 6 guarded runs finished; 15.36M and 25.6M physics control transitions. No jobs pending.
- `docs/experiments/stairs-20261213/README.md` is the current report. `go2-lab/weights/stairs.ts` is stage 1 plus stage 2 speed/descent taper (combo.json), not the final mixed weights. Run `scripts/stair_demo.py --view` in the Windows runtime.
- Paired Warp stair grid 757/768 vs 711/768; 11 out of bounds, zero falls. CPU 192/192, but foot edge contact did not improve. Broader atlas 165/168, native ordinary 53/56 (gap 5/8). No stress progression, deployment blocked. Address heading drift, gap entrapment and foot-edge contacts next.
- Windows targeted pytest tests/test_stairs.py, test_velocity_v2.py and test_velocity.py: 20 passed. Actor parity 2.38e-7 rad, 17 cm ascent/descent rendered with 50 Hz CPU simulation.

## Historical 2026-12-11

- Server campaign `/root/supermimic/v5-20261210/outputs/study/campaign.json` completed.
- Selected horizon: H6. Selected large model: stage 2, seed 961, map seed 211, difficulty 0.55.
- Corrected independent test split: ordinary large2 = 0/96 falls and 54/56 obstacle crossings; stress large2 = 43/96 falls and 11/56 crossings.
- Current sim2real gate status is blocked: ordinary held-out data fails the strict all-obstacle gate because gap is 6/8; stress data fails by a wide margin.
- The missing Warp evaluation was completed on December 13.
- No hardware connection or motion test was performed. Export contract remains `hardware_ready: false`.
- Local verification already completed before this protocol update: 60 pytest tests passed; shadow replay 300 frames, target parity 0, CPU p95 0.467 ms.
