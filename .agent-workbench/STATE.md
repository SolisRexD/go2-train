# State

Updated 2026-12-11 (Asia/Hong_Kong).

- Server campaign `/root/supermimic/v5-20261210/outputs/study/campaign.json` completed.
- Selected horizon: H6. Selected large model: stage 2, seed 961, map seed 211, difficulty 0.55.
- Corrected independent test split: ordinary large2 = 0/96 falls and 54/56 obstacle crossings; stress large2 = 43/96 falls and 11/56 crossings.
- Current sim2real gate status is blocked: ordinary held-out data fails the strict all-obstacle gate because gap is 6/8; stress data fails by a wide margin.
- The exact training MuJoCo Warp closed-loop evaluation is still required before retraining or any sim2real claim.
- No hardware connection or motion test was performed. Export contract remains `hardware_ready: false`.
- Local verification already completed before this protocol update: 60 pytest tests passed; shadow replay 300 frames, target parity 0, CPU p95 0.467 ms.
