# State

Updated 2026-12-13 (Asia/Hong_Kong).

- Current: `docs/experiments/adaptive-20261213/README.md`. Default `scripts/stair_delay_demo.py` uses learned receipt timing and wide forecaster, no manual gain. Optional strength head was better on matched pushes but worse on independent native stairs. Stage checkpoints and hashes in `go2-lab/weights/stair-delay-wide.contract.json`.
- `/root/supermimic/delay-20261213/` guarded GPU 4 runs completed. 11.3664M original + 36.864M mixed + 19.968M strength-search control steps. Warp stairs 2135/2184, 18 falls. CPU stairs 720/768, 26 falls; mixed 586/630, 25 falls. Zero-delay copies diverge after the first physics step (`repeatability.json`). Seven focused tests passed. No hardware; need actual execution feedback and terrain sensing. Do not deploy.

## Earlier 2026-12-13 (preview)

- Current: `docs/experiments/preview-20261213/README.md`; use `scripts/stair_demo.py --preview --view` or `--compare`. Frozen `stairs.ts` + `stair-preview.json` (stage 2, heading gain 2.5). Ideal local geometry, no device input.
- `/root/supermimic/preview-20261213/` GPU 4 guarded serial jobs completed: 17.28M + 25.6M steps, leg ablations and heading sweep. Final Warp seed 948531 1536/1536, CPU seed 665911 192/192; no falls. CPU foot-side contact 4.18% to 0.85%; ordinary CPU seed 85471 56/56 but gap contact worse. 15/17 cm and gap tracking over 0.15. No hardware or stress progression.
- Targeted Windows `go2-lab/tests/test_stairs.py`: 3 passed. Paired native simulation and MP4 verified. Raw results and trial seeds described in report.

## Earlier 2026-12-13 (blind baseline)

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
