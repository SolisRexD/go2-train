# Project map

- `go2-lab/go2_supermimic/env/`: velocity command task, terrain profiles, dynamic contact reward and registration.
- `go2-lab/go2_supermimic/supermimic/`: replay buffer, world model, temporal actor/critic, residual prior and training loop.
- `scripts/terrain_study_train.py`: one experiment stage.
- `scripts/terrain_study_campaign.py`: serial ablation and large-scale campaign.
- `scripts/terrain_study_native.py`: independent CPU MuJoCo evaluation.
- `scripts/terrain_study_export.py`: SDK-order TorchScript export.
- `scripts/go2_shadow_replay.py`: offline telemetry replay; never publishes commands.
- `docs/BLIND_RESIDUAL_STUDY.md`: design and limitations.
- `docs/experiments/terrain-study-20261211.md`: result interpretation.
