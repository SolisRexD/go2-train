# Project map

- `go2-lab/go2_supermimic/env/`: velocity command task, terrain profiles, dynamic contact reward and registration.
- `go2-lab/go2_supermimic/supermimic/`: replay buffer, world model, temporal actor/critic, residual prior and training loop.
- `scripts/terrain_study_train.py`: one experiment stage.
- `scripts/terrain_study_campaign.py`: serial ablation and large-scale campaign.
- `scripts/terrain_study_native.py`: independent CPU MuJoCo evaluation.
- `scripts/terrain_study_gate.py`: separates ordinary/stress results and applies sim2real readiness gates.
- `scripts/terrain_study_trainenv_gate.py`: evaluates a checkpoint in the exact training MuJoCo Warp task.
- `scripts/terrain_study_export.py`: SDK-order TorchScript export.
- `scripts/go2_shadow_replay.py`: offline telemetry replay; never publishes commands.
- `docs/SIM2REAL_GATES.md`: evaluation domains and hard thresholds.
- `docs/BLIND_RESIDUAL_STUDY.md`: design and limitations.
- `docs/experiments/terrain-study-20261211.md`: result interpretation.
- `scripts/stair_fit.py` and `go2-lab/go2_supermimic/supermimic/stair.py`: Warp flight population search and blind gait corrections.
- `scripts/stair_bench.py` and `scripts/stair_demo.py`: independent four-riser CPU tests, trajectory viewer and video.
- `docs/experiments/stairs-20261213/`: current results, paired evidence, training logs and selected correction.

- `scripts/stair_preview.py`: shared per-leg local riser correction and IMU heading hold; `stair_preview_fit.py` plugs it into `stair_fit.py` for Warp training and ablation.
- `scripts/stair_preview_bench.py`: native profiles and 200 Hz contact and clearance measurements. `docs/experiments/preview-20261213/`: chosen settings, video and paired data.
